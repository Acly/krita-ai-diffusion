import asyncio
import functools
import inspect
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import aiohttp
import psutil
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtWidgets import QApplication

sys.path.append(str(Path(__file__).parent.parent))
from ai_diffusion import eventloop, util
from ai_diffusion.backend import network
from ai_diffusion.document import KritaDocument

from .config import result_dir

# Create the Qt application instance at module level, before any test module is
# imported (collected).  Several modules create QTimers at import time
# (e.g. PoseLayers in document.py), and Qt requires QCoreApplication to exist
# before any timer can be started.
_qt_app = QApplication.instance() or QApplication([])
eventloop.setup()

root_dir = Path(__file__).parent.parent


def pytest_addoption(parser):
    parser.addoption("--test-install", action="store_true")
    parser.addoption("--cloud", action="store_true")
    parser.addoption("--ci", action="store_true")
    parser.addoption("--benchmark", action="store_true")
    parser.addoption("--upscale-manifest", default="scripts/upscale_benchmark.json")
    parser.addoption("--upscale-resume", help="Continue an interrupted upscale benchmark folder")


def pytest_collection_modifyitems(session, config, items: list[pytest.Item]):
    def order(item: pytest.Item):
        if not item.parent or "test_workflow" not in item.parent.name:
            return 0
        if "cloud" in item.name and "sdxl" in item.name:
            return 11
        elif "cloud" in item.name:
            return 10
        elif "flux2" in item.name:
            return 4
        elif "flux" in item.name:
            return 3
        elif "sdxl" in item.name:
            return 2
        else:
            return 1

    items.sort(key=order)


class QtTestApp:
    def run(self, coro):
        task = eventloop.run(coro)
        while not task.done():
            _qt_app.processEvents()
        return task.result()

    def __call__(self, func):
        """Use as a decorator on async test functions to run them in the Qt event loop.

        Example::

            @qtapp
            async def test_foo():
                result = await bar()
                assert result == expected
        """
        if not inspect.iscoroutinefunction(func):
            raise TypeError(f"@qtapp can only decorate async functions, got: {func.__name__!r}")

        @functools.wraps(func)
        def wrapper(**kwargs):
            self.run(func(**kwargs))

        return wrapper


# Module-level singleton — import this in test files to use as a decorator:
qtapp = QtTestApp()


# Can also use qtapp as Pytest fixture and explicitly call qtapp.run()
@pytest.fixture(scope="session", name="qtapp")
def _qtapp_fixture():
    return qtapp


@pytest.fixture(autouse=True)
def reset_krita_state():
    from krita import Krita

    Krita._instance = None  # ty: ignore[missing-attribute]  mock singleton
    KritaDocument._instances.clear()


@pytest.fixture(scope="session", autouse=True)
def clear_appdata():
    user_dir = util.user_data_dir
    assert user_dir.name == ".appdata", "expected local test appdata dir"

    data_dir = user_dir / "data"
    if data_dir.exists():
        shutil.rmtree(data_dir)


@pytest.fixture(scope="session", autouse=True)
def clear_results():
    if result_dir.exists():
        for file in result_dir.iterdir():
            if file.is_dir():
                shutil.rmtree(file)
            else:
                file.unlink()
    result_dir.mkdir(exist_ok=True)


@pytest.fixture()
def local_download_server():
    script = root_dir / "scripts" / "file_server.py"
    port = 51222

    with subprocess.Popen([sys.executable, str(script), str(port)]) as proc:
        assert proc.poll() is None
        network.HOSTMAP = network.HOSTMAP_LOCAL
        yield f"http://localhost:{port}"
        network.HOSTMAP = {}

        proc.terminate()
        proc.wait()


has_local_cloud = (root_dir / "service").exists()


class CloudService:
    def __init__(self, loop: QtTestApp, enabled=True):
        self.loop = loop
        self.dir = root_dir / "service"
        self.workspace = Path(os.environ.get("INTERSTICE_WORKSPACE", self.dir / "pod" / "_var"))
        self.log_dir = result_dir / "logs"
        self.log_dir.mkdir(exist_ok=True)
        self.url = os.environ.get("TEST_SERVICE_URL", "http://localhost:8787")
        self.coord_proc: asyncio.subprocess.Process | None = None
        self.coord_log = None
        self.worker_proc: asyncio.subprocess.Process | None = None
        self.worker_task: asyncio.Task | None = None
        self.worker_log = None
        self.worker_url = ""
        self.enabled = has_local_cloud and enabled
        self._worker_config_default = self.read_worker_config()
        self._worker_secret = ""

    async def serve(self, process: asyncio.subprocess.Process, log_file):
        try:
            async for line in util.ensure(process.stdout):
                print(line.decode("utf-8"), end="", file=log_file, flush=True)
        except asyncio.CancelledError:
            pass

    async def check(self, url: str, token: str | None = None) -> bool:
        try:
            timeout = aiohttp.ClientTimeout(total=1.0)
            headers = {}
            if token:
                headers["Authorization"] = f"Bearer {token}"
            async with (
                aiohttp.ClientSession(timeout=timeout, headers=headers) as session,
                session.get(url) as response,
            ):
                return response.status == 200
        except (TimeoutError, aiohttp.ClientError):
            return False

    async def launch_coordinator(self):
        assert self.coord_proc is None, "Coordinator already running"
        self.coord_log = open(self.log_dir / "api.log", "w", encoding="utf-8")  # noqa
        if await self.check(f"{self.url}/health"):
            print(f"Coordinator running in external process at {self.url}", file=self.coord_log)
            return

        npm = shutil.which("npm")
        assert npm is not None, "npm not found in PATH"
        args = [npm, "run", "dev"]
        self.coord_proc = await asyncio.create_subprocess_exec(
            *args,
            cwd=self.dir / "api",
            stdout=self.coord_log,
            stderr=asyncio.subprocess.STDOUT,
        )
        for _ in range(120):
            if await self.check(f"{self.url}/health"):
                return
            if self.coord_proc.returncode is not None:
                raise RuntimeError("Coordinator exited during startup")
            await asyncio.sleep(0.25)
        raise TimeoutError("Coordinator did not become ready")

    def read_worker_config(self) -> dict[str, Any]:
        if self.enabled:
            config = self.workspace / "worker.json"
            assert config.exists(), "Worker config not found"
            return json.loads(config.read_text(encoding="utf-8"))
        return {}

    async def launch_worker(self, update_config=None):
        if self.worker_proc and self.worker_proc.returncode is None:
            return

        config_file = self.workspace / "worker.json"
        config = self.read_worker_config()
        if update_config is not None:
            config.update(update_config)
            config_file.write_text(json.dumps(config), encoding="utf-8")

        self.worker_url = config["public_url"]
        if self.worker_log is None:
            self.worker_log = open(self.log_dir / "worker.log", "w", encoding="utf-8")  # noqa

        if await self.check(f"{self.worker_url}/health", token=self.worker_secret()):
            print(f"Worker running in external process at {self.worker_url}", file=self.worker_log)
            return

        workerpy = str(self.dir / "pod" / "worker.py")
        args = ["-u", "-Xutf8", workerpy, str(config_file)]
        self.worker_proc = await asyncio.create_subprocess_exec(
            sys.executable,
            *args,
            cwd=self.dir / "pod",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        assert self.worker_proc.stdout is not None
        async for line in self.worker_proc.stdout:
            text = line.decode("utf-8")
            print(text[:80], end="", file=self.worker_log, flush=True)
            if "Uvicorn running" in text:
                break

        self.worker_task = asyncio.create_task(self.serve(self.worker_proc, self.worker_log))

    async def start(self):
        if not self.enabled or not has_local_cloud:
            return
        try:
            await self.launch_coordinator()
            await self.launch_worker()
        except Exception:
            await self.stop()
            raise

    async def stop(self):
        if self.worker_task:
            self.worker_task.cancel()
            await self.worker_task
        if self.worker_proc and self.worker_proc.returncode is None:
            self.worker_proc.terminate()
            await self.worker_proc.wait()
        if self.coord_proc and self.coord_proc.pid:
            children = psutil.Process(self.coord_proc.pid).children(recursive=True)
            for child in children:
                child.terminate()
            self.coord_proc.terminate()
            await self.coord_proc.wait()

    async def create_user(self, username: str) -> dict[str, Any]:
        assert self.enabled, "Cloud service is not enabled"
        async with (
            aiohttp.ClientSession() as session,
            session.post(
                f"{self.url}/admin/user/create",
                json={"name": username},
            ) as response,
        ):
            response.raise_for_status()
            result = await response.json()
            if "error" in result:
                raise RuntimeError(result["error"])
            return result

    async def update_worker_config(self, config: dict[str, Any] | None = None):
        config = config or self._worker_config_default
        if self.worker_proc is not None:
            self.worker_proc.terminate()
            await self.worker_proc.wait()
            await self.launch_worker(update_config=config)
        else:  # running in external process which will restart itself automatically
            headers = {
                "Authorization": f"Bearer {self.worker_secret}",
                "Content-Type": "application/json",
            }
            async with (
                aiohttp.ClientSession(headers=headers) as session,
                session.post(f"{self.worker_url}/configure", json=config) as response,
            ):
                response.raise_for_status()

    def worker_secret(self):
        if not self._worker_secret:
            from service.pod.lib.environment import Config

            self._worker_secret = Config.from_env().secrets.interstice_worker_secret
            assert self._worker_secret, "Worker secret not set"
        return self._worker_secret

    def __enter__(self):
        self.loop.run(self.start())
        return self

    def __exit__(self, exc_type, exc, tb):
        self.loop.run(self.stop())


@pytest.fixture(scope="session")
def cloud_service(qtapp, pytestconfig):
    with CloudService(qtapp, pytestconfig.getoption("--cloud")) as service:
        yield service
