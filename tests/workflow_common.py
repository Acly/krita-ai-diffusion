import os
from pathlib import Path

import pytest

from ai_diffusion.backend import workflow
from ai_diffusion.backend.api import ConditioningInput, WorkflowInput, WorkflowKind
from ai_diffusion.backend.client import Client, ClientEvent
from ai_diffusion.backend.cloud_client import CloudClient
from ai_diffusion.backend.comfy_client import ComfyClient
from ai_diffusion.files import File, FileCollection, FileLibrary, FileSource
from ai_diffusion.image import Image, ImageCollection, Mask
from ai_diffusion.settings import PerformanceSettings
from ai_diffusion.style import Arch, Style

from .config import default_checkpoint, result_dir, root_dir
from .conftest import CloudService

service_available = (root_dir / "service" / "web" / ".env.local").exists()
client_params = ["local", "cloud"] if service_available else ["local"]
files = FileLibrary(FileCollection(), FileCollection())


async def connect_local():
    client = ComfyClient(os.environ.get("COMFY_URL", ComfyClient.default_url))
    await client.connect()
    async for _ in client.discover_models(refresh=False):
        pass
    return client


async def connect_cloud(service: CloudService):
    user = await service.create_user("workflow-tester")
    client = CloudClient(service.url, user["token"])
    await client.connect()
    async for _ in client.discover_models(refresh=False):
        pass
    return client


@pytest.fixture(params=client_params)
def client(pytestconfig, request, qtapp, cloud_service: CloudService):
    if pytestconfig.getoption("--ci"):
        pytest.skip("Diffusion is disabled on CI")

    if request.param == "local":
        client = qtapp.run(connect_local())
    else:
        if not cloud_service.enabled:
            pytest.skip("Cloud service not running")
        client = qtapp.run(connect_cloud(cloud_service))
    files.loras.update([File.remote(m) for m in client.models.loras], FileSource.remote)

    yield client

    qtapp.run(client.disconnect())


@pytest.fixture()
def local_client(pytestconfig, qtapp):
    if pytestconfig.getoption("--ci"):
        pytest.skip("Diffusion is disabled on CI")

    yield qtapp.run(connect_local())


default_seed = 1234
default_perf = PerformanceSettings(batch_size=1)


def default_style(client: Client, arch=Arch.sd15):
    version_checkpoints = [
        name for name, cp in client.models.checkpoints.items() if cp.arch is arch
    ]
    checkpoint = default_checkpoint[arch]

    style = Style(Path("default.json"))
    style.checkpoints = [checkpoint] + version_checkpoints
    if not arch.is_sdxl_like:
        style.style_prompt = ""
    if arch.is_flux_like:
        style.sampler = "Flux - Euler simple"
        style.cfg_scale = 3.5
    if arch is Arch.zimage:
        style.sampler = "Flux - Euler simple"
        style.cfg_scale = 1.0
        style.sampler_steps = 8
    if arch.is_flux2:
        style.sampler = "Flux 2 - Euler"
        style.cfg_scale = 1.0
        style.sampler_steps = 5
    if arch is Arch.anima:
        style.sampler = "Flux - Euler simple"
        style.cfg_scale = 3.5
        style.sampler_steps = 20
    if arch is Arch.krea2:
        style.sampler = "Flux - Euler simple"
        style.cfg_scale = 1.0
        style.sampler_steps = 8
    return style


def create(kind: WorkflowKind, client: Client, **kwargs):
    kwargs.setdefault("cond", ConditioningInput(""))
    kwargs.setdefault("style", default_style(client))
    kwargs.setdefault("seed", default_seed)
    kwargs.setdefault("perf", default_perf)
    kwargs.setdefault("files", files)

    prompt = workflow.prepare_prompts(
        kwargs["cond"], kwargs["style"], kwargs["seed"], Arch.sd15, kwargs["files"]
    )
    kwargs["cond"] = prompt.conditioning
    return workflow.prepare(kind, models=client.models, loras=prompt.loras, **kwargs)


counter = 0


async def receive_images(client: Client, work: WorkflowInput):
    global counter

    counter += 1

    job_id = None
    messages = client.listen()
    async for msg in messages:
        if not job_id:
            job_id = await client.enqueue(work)
        if msg.event is ClientEvent.finished and msg.job_id == job_id:
            assert msg.images is not None
            return msg.images
        if msg.event is ClientEvent.error and msg.job_id == job_id:
            raise RuntimeError(msg.error)
    assert False, "Connection closed without receiving images"


def run_and_save(
    qtapp,
    client: Client,
    work: WorkflowInput,
    filename: str,
    composition_image: Image | None = None,
    composition_mask: Mask | None = None,
    output_dir: Path = result_dir,
):
    dump_workflow(work, filename, client)

    async def runner():
        return await receive_images(client, work)

    results: ImageCollection = qtapp.run(runner())
    assert len(results) == 1
    client_name = "local" if isinstance(client, ComfyClient) else "cloud"
    if composition_image and composition_mask:
        composition_image.draw_image(results[0], composition_mask.bounds.offset)
        composition_image.save(output_dir / f"{filename}_{client_name}.png")
    else:
        results[0].save(output_dir / f"{filename}_{client_name}.png")
    return results[0]


def dump_workflow(work: WorkflowInput, filename: str, client: Client):
    flow = workflow.create(work, client.models)
    flow.embed_images().dump((result_dir / "workflows" / filename).with_suffix(".json"))
