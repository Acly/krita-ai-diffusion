import asyncio
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from PyQt5.QtCore import QProcess

from ..image import Image
from ..localization import translate as _
from .wangp import WanGPClient

video_extensions = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


@dataclass(frozen=True)
class MovieClip:
    path: Path
    media_id: str
    prompt: str
    continued_from: str | None = None


def local_video(
    client: WanGPClient,
    result: dict,
    installation: str,
    prompt: str = "",
    *,
    continued_from: str | None = None,
):
    if urlsplit(client.url).hostname not in ("localhost", "127.0.0.1", "::1"):
        raise RuntimeError(_("Video preview requires WanGP on this computer."))
    gallery = [
        item for item in result.get("gallery_items", []) if item.get("media_type") == "video"
    ]
    if not gallery:
        raise RuntimeError(_("WanGP did not return a video for this job."))
    item = gallery[-1]
    root = Path(installation) if installation else None
    reported = item.get("path") or item.get("filename") or ""
    name = Path(reported).name
    paths = [
        artifact["path"]
        for artifact in result.get("artifacts", [])
        if artifact.get("media_type") == "video"
        and artifact.get("path")
        and Path(artifact["path"]).name == name
    ]
    paths = [reported, result.get("output_file"), *paths]
    for candidate in filter(None, paths):
        path = Path(candidate)
        if not path.is_absolute():
            if not path.parts:
                continue
            alias = path.parts[0]
            if folder := client.workspace_folders.get(alias):
                mount = Path(folder).resolve()
                path = mount.joinpath(*path.parts[1:]).resolve()
                if not path.is_relative_to(mount):
                    continue
            elif root is None:
                continue
            elif alias == "@outputs" or len(path.parts) == 1:
                config_path = root / "wgp_config.json"
                if not config_path.is_file():
                    continue
                config = json.loads(config_path.read_text(encoding="utf-8-sig"))
                output = (root / (config.get("save_path") or "outputs")).resolve()
                path = output.joinpath(
                    *(path.parts[1:] if alias == "@outputs" else path.parts)
                ).resolve()
                if not path.is_relative_to(output):
                    continue
            elif candidate.startswith("@"):
                continue
            else:
                path = root / path
        if path.suffix.lower() in video_extensions and path.is_file():
            return MovieClip(path.resolve(), item["media_id"], prompt, continued_from)
    raise RuntimeError(
        _("WanGP's video file is unavailable locally. Check the WanGP installation path.")
    )


def latest_video_per_sequence(clips: list[MovieClip]):
    roots: dict[str, str] = {}
    latest: dict[str, MovieClip] = {}
    for clip in clips:
        sequence = roots.get(clip.continued_from or "", clip.media_id)
        roots[clip.media_id] = sequence
        latest[sequence] = clip
    return list(latest.values())


async def merge_clips(client: WanGPClient, clips: list[MovieClip], installation: str):
    await client.connect()
    result = await client.call(
        "wangp_toolbox",
        action="merge_videos",
        arguments={"media_ids": [clip.media_id for clip in clips]},
        wait=False,
    )
    if job_id := result.get("job_id"):
        result = await client.wait_for_video(job_id, lambda _message: None)
    details = result.get("result") or result
    if result.get("status") != "done" or details.get("status") not in (None, "done"):
        raise RuntimeError(details.get("error") or _("WanGP could not merge the clips."))
    return local_video(client, result.get("result") or result, installation)


def ffmpeg_executable(installation: str):
    bundled = Path(installation) / "ffmpeg_bins" / "ffmpeg.exe" if installation else None
    return str(bundled) if bundled and bundled.is_file() else shutil.which("ffmpeg")


async def final_frame(path: Path, installation: str):
    ffmpeg = ffmpeg_executable(installation)
    if not ffmpeg:
        raise RuntimeError(_("FFmpeg is required to read the last frame."))

    async def decode(seek: list[str]):
        process = QProcess()
        process.setStandardInputFile(QProcess.nullDevice())
        process.setStandardErrorFile(QProcess.nullDevice())
        process.start(
            ffmpeg,
            [
                "-nostdin",
                "-v",
                "error",
                *seek,
                "-i",
                str(path),
                "-map",
                "0:V:0",
                "-vf",
                "reverse",
                "-frames:v",
                "1",
                "-threads",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "pipe:1",
            ],
        )
        try:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 60
            while process.state() != QProcess.ProcessState.NotRunning:
                if loop.time() >= deadline:
                    raise RuntimeError(_("Reading the last frame timed out."))
                await asyncio.sleep(0.05)
            if process.exitCode() == 0:
                return bytes(process.readAllStandardOutput())
            return b""
        finally:
            if process.state() != QProcess.ProcessState.NotRunning:
                process.kill()
                process.waitForFinished(1000)

    png = await decode(["-sseof", "-1"]) or await decode([])
    if not png:
        raise RuntimeError(_("Could not decode the last frame of the WanGP video."))
    return Image.from_bytes(png)
