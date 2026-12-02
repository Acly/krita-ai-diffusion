import asyncio
import json
import math
import os
import re
import stat
from collections.abc import Callable
from dataclasses import dataclass
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from uuid import uuid4

from ..localization import translate as _
from ..util import client_logger as log
from .comfy_client import ComfyClient
from .network import NetworkError, RequestManager

_workspace_contexts: dict[str, str] = {}
_missing_workspace_errors = ("This workspace no longer exists.", "Unknown agent_context.")


class WanGPClient:
    def __init__(self, url: str):
        self.url = url.strip()
        endpoint = urlsplit(self.url)
        if endpoint.scheme not in ("http", "https") or not endpoint.hostname:
            raise ValueError(_("Enter a valid WanGP MCP URL in Settings → Integrations."))
        if endpoint.scheme == "http" and endpoint.hostname != "localhost":
            try:
                loopback = ip_address(endpoint.hostname).is_loopback
            except ValueError:
                loopback = False
            if not loopback:
                raise ValueError(_("Use HTTPS for WanGP outside this computer."))
        self._requests = RequestManager()
        self._headers: list[tuple[str, str]] = []
        self._id = 0
        self._agent_context: str | None = None
        self.workspace_folders: dict[str, str] = {}

    async def connect(self, timeout: float = 30):
        self._headers = [("Accept", "application/json, text/event-stream")]
        result, headers = await self._rpc(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "Krita AI Diffusion", "version": "1"},
            },
            timeout=timeout,
        )
        self._headers.append(("MCP-Protocol-Version", result["protocolVersion"]))
        if session := headers.get("mcp-session-id"):
            self._headers.append(("Mcp-Session-Id", session))
        await self._rpc("notifications/initialized", {}, notification=True, timeout=timeout)

    async def _rpc(
        self, method: str, params: dict, notification: bool = False, timeout: float = 30
    ):
        message = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notification:
            self._id += 1
            message["id"] = self._id
        response, headers = await self._requests.http(
            "POST",
            self.url,
            message,
            timeout=timeout,
            headers=self._headers,
            response_headers=True,
            follow_redirects=False,
        )
        if notification:
            return {}, headers
        if isinstance(response, bytes):
            events = response.decode().replace("\r\n", "\n").split("\n\n")
            for event in events:
                data = "\n".join(
                    line[5:].lstrip() for line in event.splitlines() if line.startswith("data:")
                )
                if data and (message := json.loads(data)).get("id") == self._id:
                    response = message
                    break
        if not isinstance(response, dict) or response.get("id") != self._id:
            raise RuntimeError(_("WanGP returned an invalid MCP response."))
        if error := response.get("error"):
            raise RuntimeError(error.get("message", str(error)))
        return response["result"], headers

    async def call(self, tool: str, **arguments):
        if self._agent_context and tool != "wangp_workspace":
            arguments["agent_context"] = self._agent_context
        result, _ = await self._rpc("tools/call", {"name": tool, "arguments": arguments})
        if result.get("isError"):
            raise RuntimeError(" ".join(i.get("text", "") for i in result.get("content", [])))
        if "structuredContent" in result:
            return result["structuredContent"]
        return json.loads(result["content"][0]["text"])

    async def resolve_workspace(self):
        previous = _workspace_contexts.get(self.url)
        try:
            result = await self.call(
                "wangp_workspace", **({"agent_context": previous} if previous else {})
            )
        except RuntimeError as e:
            if not any(reason in str(e) for reason in _missing_workspace_errors):
                raise
            _workspace_contexts.pop(self.url, None)
            result = {}
        if not result.get("agent_context"):
            listing = await self.call("wangp_workspace", action="list", limit=200)
            manual = [w for w in listing["workspaces"] if w.get("owner_kind") == "manual"]
            if manual:
                # Prefer the default workspace after a deleted shared assignment.
                workspace = next((w for w in manual if w["name"] == "Default"), manual[0])
                result = await self.call(
                    "wangp_workspace", action="attach", workspace_id=workspace["id"]
                )
            else:
                result = await self.call(
                    "wangp_workspace", action="create", name="Krita", storage_mode="shared"
                )
        context: str = result["agent_context"]
        self._agent_context = context
        gallery = await self.call("wangp_list_gallery", media_type="video", selected_only=True)
        viewed = (gallery.get("selection_workspace") or {}).get("workspace_id")
        if viewed and viewed != result.get("workspace_id"):
            result = await self.call(
                "wangp_workspace",
                action="attach",
                workspace_id=viewed,
                agent_context=self._agent_context,
            )
            context = result["agent_context"]
            self._agent_context = context
        _workspace_contexts[self.url] = context
        self.workspace_folders = result.get("folders") or {}

    async def upload_frame(self, png: bytes):
        filename = f"krita-{uuid4().hex}.png"
        grant = await self.call(
            "wangp_session",
            action="create_file_upload",
            arguments={"filename": filename, "size_bytes": len(png)},
        )
        url = urljoin(self.url, grant["upload_url"])
        if urlsplit(url)[:2] != urlsplit(self.url)[:2]:
            raise RuntimeError(_("WanGP returned an upload URL on a different server."))
        try:
            result = await self._requests.http("PUT", url, png, timeout=120, follow_redirects=False)
        except NetworkError:
            # Recover the path if WanGP finalized the upload before the response was lost.
            result = await self.call(
                "wangp_session", action="get_upload", arguments={"token": grant["token"]}
            )
        path = result.get("path", "")
        if not re.fullmatch(r"@documents\d*/uploads/[0-9a-f]{32}/" + re.escape(filename), path):
            raise RuntimeError(_("WanGP did not return an isolated temporary frame path."))
        return path

    async def delete_frame(self, path: str):
        for item in (path, path.rsplit("/", 1)[0]):
            result = await self.call(
                "wangp_io", action="delete", arguments={"path": item, "recursive": False}
            )
            if result.get("deleted") is not True:
                raise RuntimeError(_("WanGP did not confirm temporary frame cleanup."))

    async def wait_for_video(self, job_id: str, status: Callable[[str], None]):
        loop = asyncio.get_running_loop()
        reconnect_deadline: float | None = None
        while True:
            try:
                if reconnect_deadline is not None:
                    await self.connect(timeout=4)
                result = await self.call(
                    "wangp_session", action="get_job", arguments={"job_id": job_id}
                )
            except NetworkError as e:
                if e.status in (400, 401, 403, 405):
                    raise
                if reconnect_deadline is None:
                    reconnect_deadline = loop.time() + 45
                if loop.time() >= reconnect_deadline:
                    raise RuntimeError(
                        _(
                            "Lost contact with WanGP. Check its queue for job {job_id}.",
                            job_id=job_id,
                        )
                    ) from e
                status(_("Reconnecting to WanGP to check video status") + f" ({job_id})")
                await asyncio.sleep(5)
                continue
            reconnect_deadline = None
            state = result.get("status")
            if state in (
                "done",
                "error",
                "interrupted",
                "cancelled",
                "unknown_after_restart",
            ):
                return result
            # WanGP's running snapshots may only contain done=false and progress.
            if result.get("done") is True:
                details = result.get("result") or {}
                if details.get("success"):
                    state = "done"
                elif details.get("cancelled"):
                    state = "interrupted"
                else:
                    state = "error"
                return {**result, "status": state}
            if state == "running" or result.get("progress"):
                status(_("Generating video in WanGP") + f" ({job_id})")
            else:
                status(_("Video queued in WanGP") + f" ({job_id})")
            await asyncio.sleep(2)


_video_submit_lock = asyncio.Lock()
_video_gpu_users: dict[ComfyClient, int] = {}


# Only forward generation controls understood by this integration. Media inputs,
# filesystem destinations, overrides and plugin parameters are supplied separately or omitted.
_video_number_fields = [
    "video_length",
    "duration_seconds",
    "pause_seconds",
    "batch_size",
    "seed",
    "num_inference_steps",
    "num_inference_steps2",
    "guidance_scale",
    "guidance2_scale",
    "guidance3_scale",
    "switch_threshold",
    "switch_threshold2",
    "guidance_phases",
    "model_switch_phase",
    "alt_guidance_scale",
    "alt_scale",
    "audio_guidance_scale",
    "audio_scale",
    "flow_shift",
    "embedded_guidance_scale",
    "repeat_generation",
    "multi_images_gen_type",
    "skip_steps_multiplier",
    "skip_steps_start_step_perc",
    "denoising_strength",
    "motion_amplitude",
    "sliding_window_size",
    "sliding_window_overlap",
    "sub_parallel_window_size",
    "sub_parallel_window_overlap",
    "sliding_window_color_correction_strength",
    "sliding_window_overlap_noise",
    "sliding_window_discard_last_frames",
    "sliding_window_trim_first_frames",
    "film_grain_intensity",
    "film_grain_saturation",
    "RIFLEx_setting",
    "NAG_scale",
    "NAG_tau",
    "NAG_alpha",
    "perturbation_switch",
    "perturbation_start_perc",
    "perturbation_end_perc",
    "apg_switch",
    "cfg_star_switch",
    "cfg_zero_step",
    "attention_sparsity",
    "temperature",
    "top_p",
    "top_k",
    "min_frames_if_references",
]
_video_text_fields = {
    "resolution": r"[0-9]{1,5}x[0-9]{1,5}",
    "force_fps": r"[0-9.]*",
    "custom_sigmas": r"[0-9., eE+-]*",
    "loras_multipliers": r"[0-9., |:; eE+-]*",
    "sample_solver": r"[a-zA-Z0-9_+ -]*",
    "multi_prompts_gen_type": r"[A-Z]*",
    "skip_steps_cache_type": r"[a-zA-Z0-9_ -]*",
    "speakers_locations": r"[0-9 :.,%-]*",
}
_max_profile_bytes = 128 * 1024
_profile_filename = re.compile(r"([a-zA-Z0-9][a-zA-Z0-9_-]{0,127})_settings\.json")


@dataclass
class VideoProfile:
    relative_path: str
    type_label: str
    settings: dict


def _is_link(path: Path):
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def read_video_settings(path: Path):
    match = _profile_filename.fullmatch(path.name)
    if match is None or _is_link(path) or not path.is_file():
        raise ValueError("Invalid WanGP profile filename")
    with path.open("rb") as file:
        data = file.read(_max_profile_bytes + 1)
    if len(data) > _max_profile_bytes:
        raise ValueError("WanGP profile is too large")
    saved = json.loads(data.decode("utf-8-sig"))
    if (
        not isinstance(saved, dict)
        or type(saved.get("image_mode")) is not int
        or saved["image_mode"] != 0
    ):
        raise ValueError("Expected a WanGP video profile")
    for key in ("video_length", "num_inference_steps"):
        if type(saved.get(key)) is not int or saved[key] <= 0:
            raise ValueError(f"Invalid WanGP profile field: {key}")
    model_type = saved.get("model_type", match[1])
    if not isinstance(model_type, str) or not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}", model_type
    ):
        raise ValueError("Invalid WanGP model type")
    result = {
        "model_type": model_type,
        "image_mode": 0,
        "image_prompt_type": "S",
        "prompt_enhancer": "",
    }
    for key in _video_number_fields:
        if key in saved:
            value = saved[key]
            if type(value) not in (int, float) or abs(value) > 2**63 or not math.isfinite(value):
                raise ValueError(f"Invalid WanGP profile field: {key}")
            result[key] = value
    for key, pattern in _video_text_fields.items():
        if key in saved:
            value = saved[key]
            if key == "force_fps" and type(value) in (int, float):
                value = str(value)
            if not isinstance(value, str) or len(value) > 4096 or not re.fullmatch(pattern, value):
                raise ValueError(f"Invalid WanGP profile field: {key}")
            result[key] = saved[key]
    if isinstance(negative := saved.get("negative_prompt"), str) and len(negative) <= 16384:
        result["negative_prompt"] = negative
    if "activated_loras" in saved:
        loras = saved["activated_loras"]
        basename = r"[a-zA-Z0-9][a-zA-Z0-9_.+ -]{0,199}"
        upstream = r"https://huggingface\.co/DeepBeepMeep/[a-zA-Z0-9_-]+/resolve/main/loras/"
        if (
            not isinstance(loras, list)
            or len(loras) > 64
            or any(
                not isinstance(item, str)
                or not re.fullmatch(rf"(?:{basename}|{upstream}{basename}\.safetensors)", item)
                or ".." in item
                for item in loras
            )
        ):
            raise ValueError("Invalid WanGP LoRA reference")
        result["activated_loras"] = loras
    if isinstance(layers := saved.get("perturbation_layers"), list) and all(
        type(layer) is int and 0 <= layer <= 1024 for layer in layers
    ):
        result["perturbation_layers"] = layers
    if isinstance(custom := saved.get("custom_settings"), dict):
        result["custom_settings"] = {
            key: custom[key]
            for key in ("h3_mask_mode", "audio_refinement")
            if isinstance(custom.get(key), str)
            and re.fullmatch(r"[a-zA-Z0-9_ -]{1,64}", custom[key])
        }
    label = saved.get("type")
    if not isinstance(label, str):
        label = ""
    label = "".join(c for c in label[:160] if c.isprintable()).strip()
    return label or model_type, result


def list_video_profiles(folder: str):
    if not folder.strip():
        return []
    try:
        configured = Path(folder.strip())
        if not configured.is_absolute():
            return []
        root = configured.resolve(strict=True)
    except (OSError, ValueError, RuntimeError):
        return []
    profiles: list[VideoProfile] = []
    for directory, subdirs, files in os.walk(root):
        parent = Path(directory)
        subdirs[:] = [
            name
            for name in sorted(subdirs, key=str.casefold)
            if _is_safe_profile_path(parent / name, root)
        ]
        for filename in files:
            path = parent / filename
            if not _profile_filename.fullmatch(filename) or not _is_safe_profile_path(path, root):
                continue
            try:
                label, values = read_video_settings(path)
            except (OSError, ValueError, RecursionError):
                continue
            profiles.append(VideoProfile(path.relative_to(root).as_posix(), label, values))
    return sorted(profiles, key=lambda profile: profile.relative_path.casefold())


def _is_safe_profile_path(path: Path, root: Path):
    try:
        return not _is_link(path) and path.resolve(strict=True).is_relative_to(root)
    except (OSError, ValueError, RuntimeError):
        return False


async def generate_video(
    client: WanGPClient,
    video_settings: dict,
    prompt: str,
    png: bytes | None,
    comfy: ComfyClient | None,
    status: Callable[[str], None],
    *,
    on_submit: Callable[[], None] | None = None,
    on_queued: Callable[[], None] | None = None,
    keep_workspace: bool = False,
    video_source: str | None = None,
):
    if _video_submit_lock.locked():
        raise RuntimeError(_("A WanGP video request is already in progress."))
    image_start = None
    can_delete = True
    paused = False
    cleanup_failed = False
    try:
        async with _video_submit_lock:
            if not keep_workspace:
                await client.resolve_workspace()
            settings = {**video_settings, "prompt": prompt, "prompt_enhancer": ""}
            if video_source:
                settings.pop("image_start", None)
                settings.update(
                    image_prompt_type="V", video_source=video_source, keep_frames_video_source=""
                )
            elif png is not None:
                upload = asyncio.create_task(client.upload_frame(png))
                try:
                    image_start = await asyncio.shield(upload)
                except asyncio.CancelledError:
                    # Let an in-flight upload return its path so the finally block can remove it.
                    try:
                        image_start = await upload
                    except Exception:
                        log.warning("WanGP temporary upload outcome could not be confirmed")
                    raise
                settings["image_start"] = image_start
            else:
                raise ValueError("A start frame or source video is required")
            del png
            validation = await client.call("wangp_validate", settings=settings)
            if not validation.get("valid"):
                raise RuntimeError(
                    _("WanGP could not validate the saved video settings.")
                    + " "
                    + str(validation.get("diagnostics", ""))
                )
            if comfy is not None:
                users = _video_gpu_users.get(comfy, 0)
                if users == 0:
                    comfy.pause_for_video(True)
                _video_gpu_users[comfy] = users + 1
                paused = True
                if users == 0:
                    status(_("Waiting for ComfyUI to release GPU memory…"))
                    await comfy.release_gpu_for_video()
            request_id = uuid4().hex
            # A request without an acknowledgment can still be queued on the server.
            if on_submit:
                on_submit()
            can_delete = False
            try:
                result = await client.call(
                    "wangp_generate", settings=settings, wait=False, request_id=request_id
                )
            except NetworkError as e:
                if e.status is not None and e.status < 500:
                    can_delete = True
                    raise
                # WanGP deduplicates the same request if its acknowledgment was lost.
                await client.connect()
                result = await client.call(
                    "wangp_generate", settings=settings, wait=False, request_id=request_id
                )
            job_id = result["job_id"]

        status(_("Video queued in WanGP") + f" ({job_id})")
        if on_queued:
            on_queued()
        try:
            result = await client.wait_for_video(job_id, status)
        except RuntimeError as e:
            if not any(reason in str(e) for reason in _missing_workspace_errors):
                raise
            raise RuntimeError(
                _(
                    "WanGP accepted the video, but its workspace is no longer available. "
                    "Check the WanGP queue for job"
                )
                + f" {job_id}"
            ) from e
        can_delete = result["status"] != "unknown_after_restart"
        if result["status"] != "done":
            raise RuntimeError(_("WanGP video ended with status") + f" {result['status']}")
    finally:
        if comfy is not None and paused:
            users = _video_gpu_users[comfy] - 1
            if users:
                _video_gpu_users[comfy] = users
            else:
                del _video_gpu_users[comfy]
                comfy.pause_for_video(False)
        if can_delete and image_start is not None:
            try:
                await asyncio.wait_for(client.delete_frame(image_start), timeout=10)
            except Exception:
                cleanup_failed = True
                log.warning("WanGP temporary frame cleanup was not confirmed")
    status(
        _("Video ready in WanGP. Temporary frame cleanup could not be confirmed.")
        if cleanup_failed
        else _("Video ready in WanGP")
    )
    return result
