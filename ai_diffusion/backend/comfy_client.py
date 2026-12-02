from __future__ import annotations

import asyncio
import json
import struct
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from itertools import product
from pathlib import PurePosixPath
from time import time
from typing import Any

from .. import platform_tools, util
from ..files import FileFormat, FileLibrary
from ..image import Image, ImageCollection, Point
from ..localization import translate as _
from ..settings import PerformanceSettings, settings
from ..style import Styles
from ..text import pattern_lora
from ..util import client_logger as log
from ..util import parse_enum
from ..websockets.src import websockets
from . import resources
from .api import WorkflowInput
from .client import (
    CheckpointInfo,
    Client,
    ClientEvent,
    ClientFeatures,
    ClientJobQueue,
    ClientMessage,
    ClientModels,
    DeviceInfo,
    JobInfoOutput,
    MissingResources,
    OutputBatchMode,
    ServerError,
    SharedWorkflow,
    TextOutput,
    TranslationPackage,
    filter_supported_styles,
    loras_to_upload,
)
from .comfy_workflow import ComfyObjectInfo
from .lora_manager import load_cached_loras
from .network import NetworkError, RequestManager
from .resources import (
    Arch,
    ControlMode,
    CustomNode,
    ResourceId,
    ResourceKind,
    UpscalerName,
    resource_id,
)
from .workflow import create as create_workflow
from .workflow import dlss5_node

if platform_tools.is_macos:
    import os

    if "SSL_CERT_FILE" not in os.environ:
        os.environ["SSL_CERT_FILE"] = "/etc/ssl/cert.pem"


@dataclass
class JobInfo:
    id: str
    work: WorkflowInput
    node_count: int = 0
    sample_count: int = 0
    node_types: dict[str, str] = field(default_factory=dict)  # node id -> class_type

    def __str__(self):
        return f"Job[id={self.id}]"

    @staticmethod
    def create(work: WorkflowInput):
        return JobInfo(str(uuid.uuid4()), work)


class QueuedJob:
    """A slot for a single job that has been sent to the server but hasn't been started."""

    def __init__(self):
        self._job: JobInfo | None = None
        self._event = asyncio.Event()

    async def wait(self):
        if self._job is not None:
            await self._event.wait()

    def set(self, job: JobInfo):
        assert self._job is None
        self._job = job
        self._event.clear()

    def clear(self):
        self._job = None
        self._event.set()

    def peek(self):
        return self._job

    def get(self):
        job = self._job
        self._job = None
        self._event.set()
        return job

    def __len__(self):
        return 1 if self._job is not None else 0


class Progress:
    _nodes = 0
    _samples = 0
    _info: JobInfo
    _node_type = ""
    _dlss5_done = 0
    status = ""

    def __init__(self, job_info: JobInfo):
        self._info = job_info
        types = job_info.node_types.values()
        self._dlss5_total = sum(1 for t in types if t == dlss5_node)

    def handle(self, msg: dict):
        id = msg["data"].get("prompt_id", None)
        if id is not None and id != self._info.id:
            return
        if msg["type"] == "executing":
            self._nodes += 1
            self._node_type = self._info.node_types.get(str(msg["data"].get("node")), "")
            self.status = self._node_status()
        elif msg["type"] == "execution_cached":
            self._nodes += len(msg["data"]["nodes"])
        elif msg["type"] == "progress":
            self._samples += 1
            data = msg["data"]
            if self._node_type != dlss5_node and "value" in data and "max" in data:
                self.status = _("Step") + f" {data['value']}/{data['max']}"

    def _node_status(self):
        if self._node_type == dlss5_node:
            self._dlss5_done += 1
            if self._dlss5_total > 1:
                return _("DLSS5 Enhance: pass {current} of {total}").format(
                    current=self._dlss5_done, total=self._dlss5_total
                )
            return _("DLSS5 Enhance")
        if "Loader" in self._node_type:
            return _("Loading models")
        if self._node_type in ("VAEDecode", "VAEDecodeTiled"):
            return _("Decoding image")
        return self.status  # keep the last meaningful status for small helper nodes

    @property
    def value(self):
        if self._dlss5_total > 0:
            # No sampler steps; the DLSS5 passes take nearly all the time. Count the
            # running pass as half done. (Its own progress messages are not sampler steps,
            # counting them would jump the bar to 80% on the first one.)
            return max(0.0, self._dlss5_done - 0.5) / self._dlss5_total
        # Add +1 to node count so progress doesn't go to 100% until images are received.
        node_part = self._nodes / (self._info.node_count + 1)
        sample_part = self._samples / max(self._info.sample_count, 1)
        return 0.2 * node_part + 0.8 * sample_part


class ComfyClient(Client):
    """HTTP/WebSocket client which sends requests to and listens to messages from a ComfyUI server."""

    default_url = "http://127.0.0.1:8188"

    def __init__(self, url: str, access_token: str = ""):
        self.url = url
        self.models = ClientModels()
        self._token = access_token
        self._requests = RequestManager()
        self._id = str(uuid.uuid4())
        self._active_job: JobInfo | None = None
        self._waiting_job = QueuedJob()
        self._features: ClientFeatures = ClientFeatures()
        self._supported_archs: dict[Arch, list[ResourceId]] = {}
        self._messages: asyncio.Queue[ClientMessage] = asyncio.Queue()
        self._queue: ClientJobQueue[JobInfo] = ClientJobQueue()
        self._is_connected = False
        self._resumed = asyncio.Event()  # cleared while the queue is paused
        self._resumed.set()
        self._user_paused = False
        self._video_paused = False
        self._video_pause_token: object | None = None
        self._releasing_gpu_for_video = False
        self._posting_job: JobInfo | None = None
        self._held_job: JobInfo | None = None  # taken off the queue, waiting for resume
        self._last_preview = 0.0

        self._requests.add_header("ngrok-skip-browser-warning", "69420")
        self._requests.add_header("skip_zrok_interstitial", "69420")
        if settings.server_authorization:
            self._requests.set_auth(settings.server_authorization)

    async def connect(self):
        self.url = parse_url(self.url)
        log.info(f"Connecting to {self.url}")

        # Retrieve system info
        self.device_info = DeviceInfo.parse(await self._get("system_stats"))

        # Try to establish websockets connection
        wsurl = websocket_url(self.url)
        wsargs = websocket_args(self._token)
        try:
            async with websockets.connect(f"{wsurl}/ws?clientId={self._id}", **wsargs):
                pass
        except Exception as e:
            msg = _("Could not establish websocket connection at") + f" {wsurl}: {e!s}"
            raise ServerError(msg)

        # Check custom nodes
        log.info("Checking for required custom nodes...")
        nodes = ComfyObjectInfo(await self._get("object_info"))
        missing = _check_for_missing_nodes(nodes)
        if len(missing) > 0 and settings.check_server_resources:
            raise MissingResources(missing)

        languages = await self._quickmt_languages() if "KritaQuickMTTranslate" in nodes else []
        self._features = ClientFeatures(
            ip_adapter=True,
            translation=bool(languages),
            languages=languages,
            gguf="UnetLoaderGGUF" in nodes,
        )

        # Check for required and optional model resources
        models = self.models
        models.node_inputs = nodes
        available_resources = self.models.resources = {}

        clip_models = nodes.options("DualCLIPLoader", "clip_name1")
        clip_models += nodes.options("DualCLIPLoaderGGUF", "clip_name1")
        clip_models += nodes.options("CLIPLoader", "clip_name")
        available_resources.update(_find_text_encoder_models(clip_models))

        vae_models = nodes.options("VAELoader", "vae_name")
        available_resources.update(_find_vae_models(vae_models))

        control_models = nodes.options("ControlNetLoader", "control_net_name")
        available_resources.update(_find_control_models(control_models))

        clip_vision_models = nodes.options("CLIPVisionLoader", "clip_name")
        available_resources.update(_find_clip_vision_model(clip_vision_models))

        ip_adapter_models = nodes.options("IPAdapterModelLoader", "ipadapter_file")
        available_resources.update(_find_ip_adapters(ip_adapter_models))

        model_patches = nodes.options("ModelPatchLoader", "name")
        available_resources.update(_find_model_patches(model_patches))

        style_models = nodes.options("StyleModelLoader", "style_model_name")
        available_resources.update(_find_style_models(style_models))

        models.upscalers = nodes.options("UpscaleModelLoader", "model_name")
        available_resources.update(_find_upscalers(models.upscalers))

        inpaint_models = nodes.options("INPAINT_LoadInpaintModel", "model_name")
        available_resources.update(_find_inpaint_models(inpaint_models))

        loras = nodes.options("LoraLoader", "lora_name")
        available_resources.update(_find_loras(loras))

        # Workarounds for DirectML
        if self.device_info.type == "privateuseone":
            # OmniSR causes a crash
            for n in [2, 3, 4]:
                id = resource_id(ResourceKind.upscaler, Arch.all, UpscalerName.fast_x(n))
                available_resources[id] = models.default_upscaler

    def _model_cache_path(self):
        import hashlib

        url_hash = hashlib.md5(self.url.encode()).hexdigest()[:8]
        return util.user_data_dir / f"model_cache_{url_hash}.json"

    def _load_model_cache(self):
        path = self._model_cache_path()
        try:
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                return data.get("checkpoints", {}), data.get("diffusion_models", {})
        except Exception as e:
            log.warning(f"Could not load model cache: {e}")
        return None, None

    def _save_model_cache(self, checkpoints: dict, diffusion_models: dict):
        path = self._model_cache_path()
        try:
            path.write_text(
                json.dumps({"checkpoints": checkpoints, "diffusion_models": diffusion_models}),
                encoding="utf-8",
            )
        except Exception as e:
            log.warning(f"Could not save model cache: {e}")

    async def discover_models(self, refresh: bool):
        if refresh:
            nodes = ComfyObjectInfo(await self._get("object_info"))
        else:
            nodes = self.models.node_inputs

        cached_checkpoints, cached_diffusion = (
            self._load_model_cache() if not refresh else (None, None)
        )

        if cached_checkpoints is not None and not refresh:
            log.info("Loading models from cache (use Refresh to update)")
            self._refresh_models(nodes, cached_checkpoints, cached_diffusion)
        else:
            checkpoints: dict[str, dict] = {}
            diffusion_models: dict[str, dict] = {}
            async for status, result in self.try_inspect("checkpoints"):
                yield status
                checkpoints.update(result)
            async for status, result in self.try_inspect("diffusion_models"):
                yield status
                diffusion_models.update(result)
            async for status, result in self.try_inspect("unet_gguf"):
                yield status
                diffusion_models.update(result)
            self._save_model_cache(checkpoints, diffusion_models)
            self._refresh_models(nodes, checkpoints, diffusion_models)

        # Check supported base models and make sure there is at least one
        self._supported_archs = {ver: self._check_workload(ver) for ver in Arch.list()}
        supported_workloads = [
            arch for arch, miss in self._supported_archs.items() if len(miss) == 0
        ]
        log.info("Supported workloads: " + ", ".join(arch.value for arch in supported_workloads))
        if not refresh and len(supported_workloads) == 0 and settings.check_server_resources:
            raise MissingResources(self._supported_archs)

        _ensure_supported_style(self)

    async def refresh(self):
        async for __ in self.discover_models(refresh=True):
            pass

    async def refresh_file_lists(self):
        # Fast rescan for the LoRA and checkpoint browsers: ComfyUI's current file
        # lists, but the base models already inspected are reused from the model cache
        # instead of reading every file again, and other resources are not rechecked.
        # New checkpoints stay uninspected - the checkpoint browser registers them
        # with the architecture Lora Manager reports.
        nodes = ComfyObjectInfo(await self._get("object_info"))
        self.models.node_inputs = nodes
        cached_checkpoints, cached_diffusion = self._load_model_cache()
        self._refresh_models(nodes, cached_checkpoints, cached_diffusion)

    async def _get(self, op: str, timeout: float | None = 60):
        return await self._requests.get(f"{self.url}/{op}", timeout=timeout)

    async def _post(self, op: str, data: dict):
        return await self._requests.post(f"{self.url}/{op}", data)

    async def _put(self, op: str, data: bytes):
        return await self._requests.put(f"{self.url}/{op}", data)

    async def enqueue(self, work: WorkflowInput, front: bool = False):
        job = JobInfo.create(work)
        self._queue.put(job, front=front)
        return job.id

    async def _report(self, event: ClientEvent, job_id: str, value: float = 0, **kwargs):
        await self._messages.put(ClientMessage(event, job_id, value, **kwargs))

    async def _run(self):
        assert self._is_connected
        try:
            while self._is_connected:
                await self._waiting_job.wait()  # first wait for slot on server
                await self._resumed.wait()  # paused: let the running job finish, start nothing new
                job = await self._queue.get()  # then get highest priority job from queue
                if not self._resumed.is_set():  # paused while waiting for a job to arrive
                    self._held_job = job
                    await self._resumed.wait()
                    if self._held_job is None:  # cancelled in the meantime
                        continue
                    self._held_job = None
                try:
                    self._posting_job = job
                    await self._run_job(job)
                except Exception as e:
                    log.exception(f"Unhandled exception while processing {job}")
                    await self._report(ClientEvent.error, job.id, error=str(e))
                finally:
                    self._posting_job = None
        except asyncio.CancelledError:
            pass

    async def _run_job(self, job: JobInfo):
        work = job.work
        if (conditioning := work.conditioning) and conditioning.language:
            names = {lora.name for region in conditioning.regions for lora in region.loras}
            if work.models:
                names.update(lora.name for lora in work.models.loras)
            names.update(match[1] for match in pattern_lora.finditer(conditioning.negative))
            if triggers := self._lora_triggers(names):
                work = replace(
                    work, conditioning=replace(conditioning, protected_lora_triggers=triggers)
                )
        workflow = create_workflow(work, self.models)
        if settings.debug_dump_workflow:
            log.info("Automatic workflow/image dumps disabled by media retention policy")

        await self.upload_images(workflow.image_data)
        await self.upload_loras(job.work, job.id)

        job.node_count = workflow.node_count
        job.sample_count = workflow.sample_count
        job.node_types = {id: node["class_type"] for id, node in workflow.root.items()}
        data = {
            "prompt": workflow.root,
            "client_id": self._id,
            "prompt_id": job.id,
        }
        fast_preview = job.work.images is not None and job.work.images.extent.fast_preview
        if settings.show_generation_preview and not fast_preview:
            # per-prompt override, so ComfyUI needs no --preview-method launch argument
            data["extra_data"] = {"preview_method": "auto"}
        self._waiting_job.set(job)
        try:
            result = await self._post("prompt", data)
            if result["prompt_id"] != job.id:
                log.error(f"Prompt ID mismatch: {result['prompt_id']} != {job.id}")
                raise ValueError("Prompt ID mismatch - Please update ComfyUI to 0.3.45 or later!")
        except Exception:
            self._waiting_job.clear()
            raise

    async def _listen(self):
        url = websocket_url(self.url)
        args = websocket_args(settings.server_authorization)
        async for websocket in websockets.connect(f"{url}/ws?clientId={self._id}", **args):
            try:
                await self._subscribe_workflows()
                await self._listen_websocket(websocket)
            except websockets.exceptions.ConnectionClosedError as e:
                log.warning(f"Websocket connection closed: {e!s}")
            except OSError as e:
                msg = _("Could not connect to websocket server at") + f"{url}: {e!s}"
                await self._report(ClientEvent.error, "", error=msg)
            except asyncio.CancelledError:
                await websocket.close()
                self._active_job = None
                self._waiting_job.clear()
                break
            except Exception as e:
                log.exception("Unhandled exception in websocket listener")
                await self._report(ClientEvent.error, "", error=str(e))
            finally:
                await self._report(ClientEvent.disconnected, "")

    async def _listen_websocket(self, websocket: websockets.ClientConnection):
        progress: Progress | None = None
        images = ImageCollection()
        last_images = ImageCollection()
        result = None

        async for msg in websocket:
            if isinstance(msg, bytes):
                image = _extract_message_png_image(memoryview(msg))
                if image is not None:
                    images.append(image)
                elif self._active_job is not None and settings.show_generation_preview:
                    await self._report_preview(memoryview(msg))

            elif isinstance(msg, str):
                msg = json.loads(msg)

                if msg["type"] == "status":
                    await self._report(ClientEvent.connected, "")

                if msg["type"] == "execution_start":
                    id = msg["data"]["prompt_id"]
                    self._active_job = await self._start_job(id)
                    if self._active_job is not None:
                        progress = Progress(self._active_job)
                        images = ImageCollection()
                        result = None

                if msg["type"] == "execution_interrupted":
                    if job := await self._get_active_job(msg["data"]["prompt_id"]):
                        self._clear_job(job.id)
                        await self._report(ClientEvent.interrupted, job.id)

                if msg["type"] == "executing" and msg["data"]["node"] is None:
                    job_id = msg["data"]["prompt_id"]
                    if self._clear_job(job_id):
                        if len(images) == 0:
                            # It may happen if the entire execution is cached and no images are sent.
                            # A copy: discarding an image of one job must not remove it from the other.
                            images = ImageCollection(last_images)
                        if len(images) == 0:
                            # Still no images. Potential scenario: execution cached, but previous
                            # generation happened before the client was connected.
                            err = "No new images were generated because the inputs did not change."
                            await self._report(ClientEvent.error, job_id, error=err)
                        else:
                            last_images = ImageCollection(images)
                            await self._report(
                                ClientEvent.finished, job_id, 1, images=images, result=result
                            )

                elif msg["type"] in ("execution_cached", "executing", "progress"):
                    if self._active_job is not None and progress is not None:
                        progress.handle(msg)
                        await self._report(
                            ClientEvent.progress,
                            self._active_job.id,
                            progress.value,
                            status=progress.status,
                        )
                    else:
                        log.warning(f"Received message {msg} but there is no active job")

                if msg["type"] == "executed":
                    if job := await self._get_active_job(msg["data"]["prompt_id"]):
                        images.append(await self._transfer_result_images(msg))
                        text_output = _extract_text_output(job.id, msg)
                        if text_output is not None:
                            await self._messages.put(text_output)
                        job_info = _extract_job_info_output(job.id, msg)
                        if job_info is not None:
                            await self._messages.put(job_info)
                        pose_json = _extract_pose_json(msg)
                        if pose_json is not None:
                            result = pose_json

                if msg["type"] == "execution_error":
                    if job := await self._get_active_job(msg["data"]["prompt_id"]):
                        error = msg["data"].get("exception_message", "execution_error")
                        traceback = msg["data"].get("traceback", "no traceback")
                        log.error(f"Job {job} failed: {error}\n{traceback}")
                        self._clear_job(job.id)
                        await self._report(ClientEvent.error, job.id, error=error)

                if msg["type"] == "etn_workflow_published":
                    name = f"{msg['data']['publisher']['name']} ({msg['data']['publisher']['id']})"
                    workflow = SharedWorkflow(name, msg["data"]["workflow"])
                    await self._report(ClientEvent.published, "", result=workflow)

    async def listen(self):
        self._is_connected = True
        self._job_runner = asyncio.create_task(self._run())
        self._websocket_listener = asyncio.create_task(self._listen())

        try:
            while self._is_connected:
                yield await self._messages.get()
        except asyncio.CancelledError:
            pass

    async def _report_preview(self, data: memoryview):
        now = time()
        if (
            now - self._last_preview < settings.generation_preview_interval
            or self._active_job is None
        ):
            return  # sampler emits one preview per step, no need to repaint that often
        image = _extract_message_preview(data)
        if image is not None:
            self._last_preview = now
            await self._report(
                ClientEvent.preview, self._active_job.id, images=ImageCollection([image])
            )

    def set_paused(self, paused: bool):
        self._user_paused = paused
        self._update_pause()
        return True

    def pause_for_video(self, paused: bool):
        self._video_paused = paused
        self._video_pause_token = object() if paused else None
        self._update_pause()

    @property
    def video_pause_token(self):
        return self._video_pause_token

    def resume_during_video(self):
        self._video_paused = False
        self._video_pause_token = None
        self._update_pause()

    def _update_pause(self):
        if self._user_paused or self._video_paused or self._releasing_gpu_for_video:
            self._resumed.clear()
        else:
            self._resumed.set()

    async def release_gpu_for_video(self):
        async def drain():
            while True:
                await self.take_back_waiting_job()
                queue = await self._get("queue", timeout=10)
                if not (self._posting_job or queue["queue_running"] or queue["queue_pending"]):
                    return
                await asyncio.sleep(0.5)

        async def release():
            attempts = 0
            while True:
                if attempts % 10 == 0:
                    await self.free_memory()
                    await asyncio.sleep(0.5)
                devices = (await self._get("system_stats", timeout=10))["devices"]
                if devices and all(
                    device["type"] == "cpu"
                    or (
                        device["type"] != "mps"
                        and (reserved := device.get("torch_vram_total")) is not None
                        and reserved - device.get("torch_vram_free", 0) <= 256 * 1024**2
                    )
                    for device in devices
                ):
                    return
                attempts += 1
                await asyncio.sleep(0.5)

        self._releasing_gpu_for_video = True
        self._update_pause()
        try:
            try:
                await asyncio.wait_for(drain(), timeout=30)
            except asyncio.TimeoutError as e:
                raise RuntimeError(
                    _("ComfyUI still has running or queued jobs. Retry after they finish.")
                ) from e
            try:
                await asyncio.wait_for(release(), timeout=20)
            except asyncio.TimeoutError as e:
                raise RuntimeError(_("Timed out waiting for ComfyUI to release GPU memory.")) from e
        finally:
            self._releasing_gpu_for_video = False
            self._update_pause()

    async def take_back_waiting_job(self):
        # The next job is posted as soon as the previous one starts, so without this a pause
        # would still run one more image after the current one.
        job = self._waiting_job.peek()
        if job is None or self._resumed.is_set():
            return
        await self._post("queue", {"delete": [job.id]})
        queue = await self._get("queue")
        running = {item[1] for item in queue.get("queue_running", [])}
        if job.id in running or self._waiting_job.peek() is not job:
            return  # it started before the delete reached the server
        self._waiting_job.clear()
        self._queue.put(job, front=True)

    async def interrupt(self):
        await self._post("interrupt", {})

    async def cancel_preview(self, job_id: str):
        if any(job.id == job_id for job in self._queue) or (
            self._held_job is not None and self._held_job.id == job_id
        ):
            await self.cancel([job_id])
            return
        while self._posting_job is not None and self._posting_job.id == job_id:
            await asyncio.sleep(0.05)
        waiting = self._waiting_job.peek()
        if not any(job is not None and job.id == job_id for job in (waiting, self._active_job)):
            return
        try:
            result = await self._post(f"api/jobs/{job_id}/cancel", {})
        except NetworkError as error:
            if error.status not in (404, 405):
                raise
            return  # Older servers finish the stale preview before a replacement is queued.
        if result.get("cancelled") and waiting is not None and waiting.id == job_id:
            if self._waiting_job.peek() is waiting:
                self._waiting_job.clear()
                await self._report(ClientEvent.interrupted, job_id)

    async def free_memory(self):
        # ComfyUI frees after the running prompt finishes, queued jobs reload what they need
        await self._post("free", {"unload_models": True, "free_memory": True})
        return True

    async def vram_usage(self):
        # vram_free is what the driver reports, so it includes other apps using the GPU
        device = (await self._get("system_stats", timeout=10))["devices"][0]
        total = device.get("vram_total", 0)
        if not total or device.get("type") == "cpu":
            return None
        return total - device.get("vram_free", 0), total

    async def cancel(self, job_ids: Iterable[str]):
        # Make sure changes to all queues are processed before suspending this
        # function, otherwise it may interfere with subsequent calls to enqueue.
        tasks = [self._post("queue", {"delete": list(job_ids)})]
        if (job := self._waiting_job.peek()) and job.id in job_ids:
            self._waiting_job.clear()
        if self._held_job is not None and self._held_job.id in job_ids:
            self._held_job = None
        self._queue.remove_if(lambda j: j.id in job_ids)
        tasks.extend(self._report(ClientEvent.interrupted, id) for id in job_ids)
        await asyncio.gather(*tasks)

    async def disconnect(self):
        if self._is_connected:
            self._is_connected = False
            self._job_runner.cancel()
            self._websocket_listener.cancel()
            await asyncio.gather(
                self._job_runner,
                self._websocket_listener,
                self._unsubscribe_workflows(),
            )

    async def try_inspect(self, folder_name: str):
        if "gguf" in folder_name and not self.features.gguf:
            return
        try:
            log.info(f"Inspecting models at {self.url}/api/etn/model_info/{folder_name}")
            start, timeout = time(), 600
            offset, total = 0, 100
            while offset < total and (time() - start) < timeout:
                r = await self._get(f"api/etn/model_info/{folder_name}?offset={offset}&limit=8")
                if "_meta" not in r:  # server doesn't support pagination
                    yield (Client.DiscoverStatus(folder_name, len(r), len(r)), r)
                    return
                total = r["_meta"]["total"]
                del r["_meta"]
                yield (Client.DiscoverStatus(folder_name, offset + len(r), total), r)
                offset += 8
            if offset < total:
                log.warning(f"Timeout while inspecting models, received {offset}/{total} entries")
        except NetworkError as e:
            log.error(f"Error while inspecting models in {folder_name}: {e!s}")

    @property
    def queued_count(self):
        return len(self._waiting_job) + len(self._queue)

    @property
    def is_executing(self):
        return self._active_job is not None

    def _refresh_models(
        self, nodes: ComfyObjectInfo, checkpoints: dict | None, diffusion_models: dict | None
    ):
        models = self.models

        def parse_model_info(models: dict, model_format: FileFormat):
            parsed = (
                (
                    filename,
                    Arch.from_string(info["base_model"], info.get("type", "eps"), filename),
                    info.get("is_inpaint", False),
                    info.get("is_refiner", False),
                )
                for filename, info in models.items()
            )
            return {
                filename: CheckpointInfo(filename, arch, model_format)
                for filename, arch, is_inpaint, is_refiner in parsed
                if not (arch is None or (is_inpaint and arch is not Arch.flux) or is_refiner)
            }

        if checkpoints:
            models.checkpoints = parse_model_info(checkpoints, FileFormat.checkpoint)
        else:
            models.checkpoints = {
                filename: CheckpointInfo.deduce_from_filename(filename)
                for filename in nodes.options("CheckpointLoaderSimple", "ckpt_name")
            }
        if diffusion_models:
            models.checkpoints.update(parse_model_info(diffusion_models, FileFormat.diffusion))

        models.vae = nodes.options("VAELoader", "vae_name")
        models.loras = nodes.options("LoraLoader", "lora_name")

        if "UnetLoaderGGUF" in nodes:
            for name in nodes.options("UnetLoaderGGUF", "unet_name"):
                if name not in models.checkpoints:
                    models.checkpoints[name] = CheckpointInfo(name, Arch.flux, FileFormat.diffusion)
        else:
            log.info("GGUF support: node is not installed.")

        # Left out above: models the server could not classify (base model "unknown")
        # and ones added after the model cache was written. A style that names one of
        # them with an explicit architecture - e.g. created from the Lora Manager
        # checkpoint browser, which knows the base model - still has to resolve.
        on_server = {
            name: format
            for node, input, format in (
                ("CheckpointLoaderSimple", "ckpt_name", FileFormat.checkpoint),
                ("UNETLoader", "unet_name", FileFormat.diffusion),
            )
            if node in nodes
            for name in nodes.options(node, input)
        }
        if "MiniMaxH3ImageConditioning" in nodes:
            for name, fmt in on_server.items():
                if (
                    fmt is FileFormat.diffusion
                    and Arch.from_string("unknown", filename=name) is Arch.minimax_h3_image
                ):
                    models.checkpoints.setdefault(
                        name, CheckpointInfo(name, Arch.minimax_h3_image, fmt)
                    )
        for style in Styles.list():
            if style.architecture is Arch.auto:
                continue
            for name in style.checkpoints:
                if name not in models.checkpoints and name in on_server:
                    models.checkpoints[name] = CheckpointInfo(
                        name, style.architecture, on_server[name]
                    )

    async def _transfer_result_image(self, id: str):
        try:
            data = await self._requests.download(f"{self.url}/api/etn/image/{id}", timeout=300)
            return Image.from_bytes(data)
        except Exception as e:
            log.error(f"Error transferring result image {self.url}/api/etn/image/{id}: {e!s}")
            raise

    async def upload_images(self, image_data: dict[str, bytes]):
        for id, data in image_data.items():
            try:
                await self._put(f"api/etn/image/{id}", data)
            except Exception as e:
                log.error(f"Error uploading image {id}: {e!s}")
                raise RuntimeError(f"Error uploading input image to ComfyUI: {e!s}") from e

    async def _transfer_result_images(self, msg: dict) -> list[Image]:
        output = msg["data"]["output"]
        if output is not None and "images" in output:
            transfers = []
            for img in output["images"]:
                source = img.get("source")
                id = img.get("id")
                if source == "http" and id is not None:
                    transfers.append(self._transfer_result_image(id))
            return await asyncio.gather(*transfers)
        return []

    async def _quickmt_languages(self):
        try:
            return TranslationPackage.from_list(await self._get("api/krita/quickmt/languages"))
        except NetworkError as error:
            if error.status == 404:
                return [TranslationPackage("ru", "Russian")]
            log.warning("Could not load QuickMT languages: %s", error)
            return []

    def _lora_triggers(self, names: set[str]):
        if not names:
            return []

        def path(name: str):
            return PurePosixPath(name.replace("\\", "/").casefold())

        names = {path(name).as_posix() for name in names}
        cache_names = set(names)
        phrases: set[str] = set()
        for file in FileLibrary.instance().loras:
            file_path = path(file.id)
            aliases = {file_path.as_posix(), file_path.stem, file.name.casefold()}
            if names & aliases:
                cache_names.update(aliases)
                if trigger := file.meta("lora_triggers", ""):
                    phrases.add(trigger.strip())
        for lora in load_cached_loras(self.url) or []:
            lora_path = path(lora.name)
            if {lora_path.as_posix(), lora_path.name} & cache_names:
                phrases.update(word.strip() for word in lora.trigger_words)

        return sorted(
            {tag.strip() for phrase in phrases for tag in [phrase, *phrase.split(",")]} - {""}
        )

    async def translate(self, text: str, lang: str):
        if not any(language.code == lang for language in self.features.languages):
            return text
        try:
            data: dict[str, Any] = {"text": text, "language": lang}
            if triggers := self._lora_triggers({match[1] for match in pattern_lora.finditer(text)}):
                data["protected"] = triggers
            return await self._post("api/krita/quickmt/translate", data)
        except NetworkError as e:
            log.error("QuickMT request failed (network code %s, HTTP status %s)", e.code, e.status)
            return text

    async def _subscribe_workflows(self):
        try:
            await self._post("api/etn/workflow/subscribe", {"client_id": self._id})
        except Exception as e:
            log.error(f"Couldn't subscribe to shared workflows: {e!s}")

    async def _unsubscribe_workflows(self):
        try:
            await self._post("api/etn/workflow/unsubscribe", {"client_id": self._id})
        except Exception as e:
            log.error(f"Couldn't unsubscribe from shared workflows: {e!s}")

    @property
    def missing_resources(self):
        return MissingResources(self._supported_archs)

    @property
    def features(self):
        return self._features

    @property
    def performance_settings(self):
        return PerformanceSettings(
            batch_size=settings.batch_size,
            resolution_multiplier=settings.resolution_multiplier,
            max_pixel_count=settings.max_pixel_count,
            tiled_vae=settings.tiled_vae,
            dynamic_caching=settings.dynamic_caching,
            krea2_live_resolution=settings.krea2_live_resolution,
            h3_live_resolution=settings.h3_live_resolution,
        )

    async def upload_loras(self, work: WorkflowInput, local_job_id: str):
        for file in loras_to_upload(work, self.models):
            try:
                assert file.path is not None
                url = f"{self.url}/api/etn/upload/loras/{file.id}"
                log.info(f"Uploading lora model {file.id} to {url}")
                data = file.path.read_bytes()
                async for sent, total in self._requests.upload(url, data):
                    progress = sent / max(sent, total)
                    await self._report(ClientEvent.upload, local_job_id, progress)

                await self.refresh()
            except Exception as e:
                raise ServerError(_("Error during upload of LoRA model") + f" {file.path}: {e!s}")

    async def _get_active_job(self, job_id: str):
        if self._active_job and self._active_job.id == job_id:
            return self._active_job

        # We might have dropped some messages, see if the message matches the next job
        log.warning(f"Received message for job {job_id}, but active job is {self._active_job}")
        if next_job := await self._start_job(job_id):
            return next_job
        return None

    async def _start_job(self, job_id: str):
        next_job = self._waiting_job.peek()
        if next_job is None:
            log.warning(f"Received unknown job {job_id}, there are no jobs waiting")
            return None
        if next_job.id != job_id:
            log.warning(f"Received unknown job {job_id}, next job is {next_job.id}")
            return None

        next_job = self._waiting_job.get()
        if self._active_job is not None:
            log.warning(f"Started job {job_id}, but {self._active_job} was never finished")
            await self._report(ClientEvent.interrupted, self._active_job.id)
        self._active_job = next_job
        return next_job

    def _clear_job(self, job_id: str):
        if self._active_job is not None and self._active_job.id == job_id:
            self._active_job = None
            return True
        return False

    def _check_workload(self, sdver: Arch) -> list[ResourceId]:
        models = self.models
        missing: list[ResourceId] = []
        for id in resources.required_resource_ids:
            if id.arch is not Arch.all and id.arch is not sdver:
                continue
            if models.find(id) is None:
                if sdver is Arch.minimax_h3_image and id.identifier == "h3_qwen3vl":
                    if models.for_arch(sdver).text_encoder.find("h3_heretic"):
                        continue
                missing.append(id)
        has_checkpoint = any(cp.arch is sdver for cp in models.checkpoints.values())
        if not has_checkpoint and sdver is Arch.illu:  # Illu checkpoints are detected as SDXL
            has_checkpoint = any(cp.arch is Arch.sdxl for cp in models.checkpoints.values())
        if not has_checkpoint:
            missing.append(ResourceId(ResourceKind.checkpoint, sdver, "model"))
        if (
            sdver is Arch.minimax_h3_image
            and "MiniMaxH3ImageConditioning" not in models.node_inputs
        ):
            missing.append(ResourceId(ResourceKind.node, sdver, "MiniMaxH3ImageConditioning"))
        if len(missing) > 0:
            log.info(f"{sdver.value}: missing {len(missing)} models")
        return missing


def parse_url(url: str):
    url = url.strip("/")
    url = url.replace("0.0.0.0", "127.0.0.1")
    if not url.startswith("http"):
        url = f"http://{url}"
    return url


def websocket_url(url_http: str):
    return url_http.replace("http", "ws", 1)


def websocket_args(auth_token: str):
    args: dict[str, Any] = {"max_size": 2**30, "ping_timeout": 60}
    if auth_token:
        args["additional_headers"] = {"Authorization": f"Bearer {auth_token}"}
    return args


def _check_for_missing_nodes(nodes: ComfyObjectInfo):
    def missing(node: str, package: CustomNode):
        if node not in nodes:
            log.error(f"Missing required node {node} from package {package.name} ({package.url})")
            return True
        return False

    return [
        package
        for package in resources.required_custom_nodes
        if any(missing(node, package) for node in package.nodes)
    ]


def _find_model(
    model_list: Sequence[str],
    kind: ResourceKind,
    sdver: Arch,
    identifier: ControlMode | UpscalerName | str,
):
    search_paths = resources.search_path(kind, sdver, identifier)
    if search_paths is None:
        return None

    def sanitize(p):
        return p.replace("\\", "/").lower()

    matches: list[tuple[str, int]] = []
    for i, pattern in enumerate(search_paths):
        for filename in model_list:
            name = sanitize(filename)
            pattern = pattern.lower()
            if all(p in name for p in pattern.split("*")):
                # prioritize names with "krita" in the path, then earlier matches
                prio = 0 if "krita" in name else i * 100 + len(name)
                matches.append((filename, prio))

    matches = sorted(matches, key=lambda m: m[1])
    found, _ = next(iter(matches), (None, -1))
    model_id = identifier.name if isinstance(identifier, Enum) else identifier
    model_name = f"{kind.value} {model_id}"

    if found is None and resources.is_required(kind, sdver, identifier):
        log.warning(f"Missing {model_name} for {sdver.value}")
        log.info(f"-> No model matches search paths: {', '.join(p.lower() for p in search_paths)}")
        log.info(f"-> Available models: {', '.join(sanitize(m) for m in model_list)}")
    elif found is None:
        log.info(
            f"Optional {model_name} for {sdver.value} not found (search path:"
            f" {', '.join(search_paths)})"
        )
    else:
        log.info(f"Found {model_name} for {sdver.value}: {found}")
    return found


def find_model(model_list: Sequence[str], id: ResourceId):
    return _find_model(model_list, id.kind, id.arch, id.identifier)


def _find_text_encoder_models(model_list: Sequence[str]):
    kind = ResourceKind.text_encoder
    tes = [
        "clip_l",
        "clip_g",
        "t5",
        "qwen",
        "qwen_3_06b",
        "qwen_3_4b",
        "qwen_3_8b",
        "qwen_3vl_4b",
        "qwen_3.5_9b",
        "ministral",
        "h3_qwen3vl",
        "h3_heretic",
    ]
    return {
        resource_id(kind, Arch.all, te): _find_model(model_list, kind, Arch.all, te) for te in tes
    }


def _find_control_models(model_list: Sequence[str]):
    kind = ResourceKind.controlnet
    return {
        resource_id(kind, ver, mode): _find_model(model_list, kind, ver, mode)
        for mode, ver in product(ControlMode, Arch.list())
        if mode.is_control_net
    }


def _find_ip_adapters(model_list: Sequence[str]):
    kind = ResourceKind.ip_adapter
    return {
        resource_id(kind, ver, mode): _find_model(model_list, kind, ver, mode)
        for mode, ver in product(ControlMode, Arch.list())
        if mode.is_ip_adapter
    }


def _find_clip_vision_model(model_list: Sequence[str]):
    clip_vision_sd15 = ResourceId(ResourceKind.clip_vision, Arch.sd15, "ip_adapter")
    clip_vision_sdxl = ResourceId(ResourceKind.clip_vision, Arch.sdxl, "ip_adapter")
    clip_vision_flux = ResourceId(ResourceKind.clip_vision, Arch.flux, "redux")
    clip_vision_illu = ResourceId(ResourceKind.clip_vision, Arch.illu, "ip_adapter")
    return {
        clip_vision_sd15.string: find_model(model_list, clip_vision_sd15),
        clip_vision_sdxl.string: find_model(model_list, clip_vision_sdxl),
        clip_vision_flux.string: find_model(model_list, clip_vision_flux),
        clip_vision_illu.string: find_model(model_list, clip_vision_illu),
    }


def _find_model_patches(model_list: Sequence[str]):
    res = [
        ResourceId(ResourceKind.model_patch, Arch.zimage, ControlMode.universal),
        ResourceId(ResourceKind.model_patch, Arch.zimage, ControlMode.blur),
    ]
    return {r.string: _find_model(model_list, r.kind, r.arch, r.identifier) for r in res}


def _find_style_models(model_list: Sequence[str]):
    redux_flux = ResourceId(ResourceKind.ip_adapter, Arch.flux, ControlMode.reference)
    return {redux_flux.string: find_model(model_list, redux_flux)}


def _find_upscalers(model_list: Sequence[str]):
    kind = ResourceKind.upscaler
    models = {
        resource_id(kind, Arch.all, name): _find_model(model_list, kind, Arch.all, name)
        for name in UpscalerName
    }
    default_id = resource_id(kind, Arch.all, UpscalerName.default)
    if models[default_id] is None and len(model_list) > 0:
        models[default_id] = models[resource_id(kind, Arch.all, UpscalerName.fast_4x)]
    return models


def _find_loras(model_list: Sequence[str]):
    loras = (ResourceId.parse(r) for r in resources.search_paths if r.startswith("lora"))
    return {id.string: _find_model(model_list, id.kind, id.arch, id.identifier) for id in loras}


def _find_vae_models(model_list: Sequence[str]):
    kind = ResourceKind.vae
    return {
        resource_id(kind, ver, "default"): _find_model(model_list, kind, ver, "default")
        for ver in Arch.list()
    }


def _find_inpaint_models(model_list: Sequence[str]):
    kind = ResourceKind.inpaint
    ids: list[tuple[Arch, str]] = [
        (Arch.all, "default"),
        (Arch.sdxl, "fooocus_head"),
        (Arch.sdxl, "fooocus_patch"),
    ]
    return {
        resource_id(kind, ver, name): _find_model(model_list, kind, ver, name) for ver, name in ids
    }


def _ensure_supported_style(client: Client):
    styles = filter_supported_styles(Styles.list(), client)
    if len(styles) == 0:
        supported_checkpoints = (
            cp.filename
            for cp in client.models.checkpoints.values()
            if client.supports_arch(cp.arch)
        )
        checkpoint = next(iter(supported_checkpoints), None)
        if checkpoint is None:
            log.warning("No checkpoints found for any of the supported workloads!")
            if len(client.models.checkpoints) == 0:
                raise RuntimeError(_("No diffusion model checkpoints found"))
            return
        log.info(f"No supported styles found, creating default style with checkpoint {checkpoint}")
        default = next((s for s in Styles.list() if s.filename == "default.json"), None)
        if default:
            default.checkpoints = [checkpoint]
            default.save()
        else:
            Styles.list().create("default", checkpoint)


def _extract_message_png_image(data: memoryview):
    s = struct.calcsize(">II")
    if len(data) > s:
        event, format = struct.unpack_from(">II", data)
        # ComfyUI server.py: BinaryEventTypes.PREVIEW_IMAGE=1
        if event == 1 and format == 2:  # format: JPEG=1, PNG=2
            return Image.from_bytes(data[s:])
    return None


def _extract_message_preview(data: memoryview):
    s = struct.calcsize(">II")
    if len(data) > s:
        event, format = struct.unpack_from(">II", data)
        # intermediate sampler previews: PREVIEW_IMAGE=1 with format JPEG=1
        if event == 1 and format == 1:
            return Image.from_bytes(data[s:])
    return None


def _extract_pose_json(msg: dict):
    try:
        output = msg["data"]["output"]
        if output is not None and "openpose_json" in output:
            return json.loads(output["openpose_json"][0])
    except Exception as e:
        log.warning(f"Error processing message, error={e!s}, msg={msg}")
    return None


def _extract_text_output(job_id: str, msg: dict):
    try:
        output = msg["data"]["output"]
        if output is not None and "text" in output:
            key = msg["data"].get("node")
            payload = output["text"]
            name, text, mime = (None, None, "text/plain")
            if isinstance(payload, list) and len(payload) >= 1:
                payload = payload[0]
            if isinstance(payload, dict):
                text = payload.get("text")
                name = payload.get("name")
                mime = payload.get("content-type", mime)
            elif isinstance(payload, str):
                text = payload
                name = f"Node {key}"
            if text is not None and name is not None:
                result = TextOutput(key, name, text, mime)
                return ClientMessage(ClientEvent.output, job_id, result=result)
    except Exception as e:
        log.warning(f"Error processing message, error={e!s}, msg={msg}")
    return None


def _extract_job_info_output(job_id: str, msg: dict):
    try:
        output = msg["data"]["output"]
        if output is not None:
            info = output.get("info")
            if isinstance(info, list):
                info = info[0]
            if isinstance(info, dict):
                result = JobInfoOutput(
                    name=info.get("name", ""),
                    offset=Point(info.get("offset_x", 0), info.get("offset_y", 0)),
                    batch_mode=parse_enum(OutputBatchMode, info.get("batch_mode", "default")),
                    resize_canvas=info.get("resize_canvas", False),
                )
                return ClientMessage(ClientEvent.output, job_id, result=result)
    except Exception as e:
        log.warning(f"Error processing Krita resize output: {e}, msg={msg}")
    return None
