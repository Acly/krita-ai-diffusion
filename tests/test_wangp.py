import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp import web

from ai_diffusion.backend import wangp
from ai_diffusion.backend.comfy_client import ComfyClient
from ai_diffusion.backend.wangp import WanGPClient, generate_video, list_video_profiles
from ai_diffusion.backend.wangp_movie import (
    MovieClip,
    latest_video_per_sequence,
    local_video,
    merge_clips,
)

from .conftest import qtapp


@qtapp
async def test_cancel_during_upload_cleans_only_the_returned_frame():
    started = asyncio.Event()
    complete = asyncio.Event()
    path = "@documents/uploads/" + "a" * 32 + "/krita.png"
    client = Mock(resolve_workspace=AsyncMock(), delete_frame=AsyncMock(), call=AsyncMock())

    async def upload(_png):
        started.set()
        await complete.wait()
        return path

    client.upload_frame = upload
    task = asyncio.create_task(generate_video(client, {}, "Prompt", b"frame", None, Mock()))
    await started.wait()
    task.cancel()
    complete.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    client.delete_frame.assert_awaited_once_with(path)
    client.call.assert_not_called()


def test_movie_merge_keeps_only_the_latest_full_video_per_sequence(tmp_path):
    first = MovieClip(tmp_path / "first.mp4", "visual:1", "")
    separate = MovieClip(tmp_path / "separate.mp4", "visual:2", "")
    continued = MovieClip(tmp_path / "continued.mp4", "visual:3", "", first.media_id)
    newest = MovieClip(tmp_path / "newest.mp4", "visual:4", "", continued.media_id)
    retake = MovieClip(tmp_path / "retake.mp4", "visual:5", "", continued.media_id)

    assert latest_video_per_sequence([first, separate, continued, newest, retake]) == [
        retake,
        separate,
    ]


def test_movie_preview_resolves_the_original_workspace_file(tmp_path):
    client = WanGPClient("http://127.0.0.1:8000/mcp")
    client.workspace_folders = {"@outputs": str(tmp_path)}
    original = tmp_path / "source.mp4"
    original.touch()
    result = {
        "gallery_items": [
            {"media_type": "audio", "media_id": "audio:1", "path": "@outputs/source.wav"},
            {"media_type": "video", "media_id": "visual:1", "path": "@outputs/source.mp4"},
        ]
    }

    assert local_video(client, result, "", "Prompt") == MovieClip(original, "visual:1", "Prompt")
    assert list(tmp_path.iterdir()) == [original]


@qtapp
async def test_movie_merge_submits_clips_in_project_order(tmp_path):
    client = WanGPClient("http://127.0.0.1:8000/mcp")
    client.workspace_folders = {"@outputs": str(tmp_path)}
    merged = tmp_path / "merged.mp4"
    merged.touch()
    client.connect = AsyncMock()
    client.call = AsyncMock(return_value={"job_id": "merge-job"})
    client.wait_for_video = AsyncMock(
        return_value={
            "status": "done",
            "result": {
                "status": "done",
                "gallery_items": [
                    {"media_type": "video", "media_id": "visual:3", "path": "@outputs/merged.mp4"}
                ],
            },
        }
    )
    clips = [
        MovieClip(tmp_path / "second-name.mp4", "visual:2", ""),
        MovieClip(tmp_path / "first-name.mp4", "visual:1", ""),
    ]

    assert await merge_clips(client, clips, "") == MovieClip(merged, "visual:3", "")
    client.call.assert_awaited_once_with(
        "wangp_toolbox",
        action="merge_videos",
        arguments={"media_ids": ["visual:2", "visual:1"]},
        wait=False,
    )


@pytest.mark.parametrize(
    "outcome",
    ["done", "cancelled", "invalid", "stale_workspace", "switched_workspace", "continuation"],
)
@qtapp
async def test_wangp_submission(outcome):
    events = []
    directory = "@documents/uploads/" + "a" * 32
    video_settings = {"model_type": "minimax_h3_fl2va_pruned_pdd", "num_inference_steps": 2}
    settings = {**video_settings, "prompt": "Orbit the subject", "prompt_enhancer": ""}
    if outcome == "continuation":
        video_settings.update(image_prompt_type="S", image_start="unused")
        settings.update(
            image_prompt_type="V", video_source="visual:source", keep_frames_video_source=""
        )
    frame = b"start frame PNG"
    comfy = Mock()
    comfy.pause_for_video.side_effect = lambda value: events.append(("pause", value))
    comfy.release_gpu_for_video = AsyncMock(side_effect=lambda: events.append("released"))

    async def upload(request):
        assert await request.read() == frame
        events.append("uploaded")
        return web.json_response({"path": settings["image_start"]})

    async def mcp(request):
        message = await request.json()
        if message["method"] == "initialize":
            result = {"protocolVersion": "2025-03-26"}
        else:
            assert request.headers["Mcp-Session-Id"] == "test-session"
            if message["method"] == "notifications/initialized":
                return web.Response(status=202)
            tool = message["params"]["name"]
            args = message["params"]["arguments"]
            if tool == "wangp_workspace":
                action = args.get("action", "current")
                if outcome == "stale_workspace" and action == "current":
                    result = {
                        "isError": True,
                        "content": [{"text": "This workspace no longer exists."}],
                    }
                elif action == "list":
                    result = {
                        "structuredContent": {
                            "workspaces": [
                                {"id": "other", "name": "Other", "owner_kind": "manual"},
                                {"id": "default", "name": "Default", "owner_kind": "manual"},
                            ]
                        }
                    }
                elif action == "attach" and outcome == "switched_workspace":
                    assert args["workspace_id"] == "viewed"
                    assert args["agent_context"] == "test-context"
                    result = {
                        "structuredContent": {
                            "agent_context": "viewed-context",
                            "workspace_id": "viewed",
                        }
                    }
                else:
                    if outcome == "stale_workspace":
                        assert action == "attach" and args["workspace_id"] == "default"
                    result = {
                        "structuredContent": {
                            "agent_context": "test-context",
                            "workspace_id": "default",
                        }
                    }
                return web.json_response({"jsonrpc": "2.0", "id": message["id"], "result": result})
            context = args.pop("agent_context")
            if tool == "wangp_list_gallery":
                assert context == "test-context"
                assert args["selected_only"] is True
                viewed = "viewed" if outcome == "switched_workspace" else "default"
                result = {"structuredContent": {"selection_workspace": {"workspace_id": viewed}}}
                return web.json_response({"jsonrpc": "2.0", "id": message["id"], "result": result})
            assert context == (
                "viewed-context" if outcome == "switched_workspace" else "test-context"
            )
            if tool == "wangp_session" and args["action"] == "create_file_upload":
                filename = args["arguments"]["filename"]
                assert filename.endswith(".png")
                assert args["arguments"]["size_bytes"] == len(frame)
                settings["image_start"] = f"{directory}/{filename}"
                output = {"upload_url": "/upload"}
            elif tool == "wangp_validate":
                assert args["settings"] == settings
                events.append("validated")
                output = {"valid": outcome != "invalid"}
            elif tool == "wangp_generate":
                assert args["settings"] == settings
                assert args["wait"] is False
                assert args["request_id"]
                events.append("submitted")
                output = {"job_id": "job-1"}
            elif tool == "wangp_io":
                assert args["action"] == "delete"
                item = args["arguments"]["path"]
                assert args["arguments"]["recursive"] is False
                assert item in (settings["image_start"], directory)
                events.append("removed directory" if item == directory else "removed frame")
                output = {"deleted": True}
            else:
                assert tool == "wangp_session" and args["action"] == "get_job"
                assert args["arguments"]["job_id"] == "job-1"
                events.append("finished")
                output = {"status": outcome if outcome == "cancelled" else "done"}
            result = {"structuredContent": output}
        return web.json_response(
            {"jsonrpc": "2.0", "id": message["id"], "result": result},
            headers={"Mcp-Session-Id": "test-session"},
        )

    app = web.Application()
    app.router.add_post("/mcp", mcp)
    app.router.add_put("/upload", upload)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        url = f"http://127.0.0.1:{runner.addresses[0][1]}/mcp"
        client = WanGPClient(url)
        await client.connect()
        if outcome != "invalid":
            if outcome != "cancelled":
                await generate_video(
                    client,
                    video_settings,
                    settings["prompt"],
                    None if outcome == "continuation" else frame,
                    comfy,
                    Mock(),
                    video_source="visual:source" if outcome == "continuation" else None,
                )
            else:
                with pytest.raises(RuntimeError, match="cancelled"):
                    await generate_video(
                        client, video_settings, settings["prompt"], frame, comfy, Mock()
                    )
            assert events == [
                *([] if outcome == "continuation" else ["uploaded"]),
                "validated",
                ("pause", True),
                "released",
                "submitted",
                "finished",
                ("pause", False),
                *([] if outcome == "continuation" else ["removed frame", "removed directory"]),
            ]
        else:
            with pytest.raises(RuntimeError, match="could not validate"):
                await generate_video(
                    client, video_settings, settings["prompt"], frame, comfy, Mock()
                )
            assert events == ["uploaded", "validated", "removed frame", "removed directory"]
    finally:
        await runner.cleanup()


def test_wangp_reads_latest_saved_settings_without_reusing_media(tmp_path):
    nested = tmp_path / "presets"
    nested.mkdir()
    source = nested / "minimax_h3_fl2va_pruned_pdd_settings.json"
    saved = {
        "type": "MiniMax H3 FL2VA",
        "image_mode": 0,
        "video_length": 107,
        "num_inference_steps": 8,
        "image_prompt_type": "",
        "prompt": "Previous prompt",
        "image_start": "old.png",
        "output_filename": "../outside.mp4",
        "overrides": {"url": "https://example.test/payload"},
    }
    source.write_text(json.dumps(saved), encoding="utf-8")
    (nested / "unrelated.json").write_text(json.dumps(saved), encoding="utf-8")
    (nested / "image_settings.json").write_text(
        json.dumps({**saved, "image_mode": 1}), encoding="utf-8"
    )
    (nested / "invalid_settings.json").write_text("{", encoding="utf-8")
    (nested / "unsafe_settings.json").write_text(
        json.dumps({**saved, "activated_loras": ["../outside.safetensors"]}),
        encoding="utf-8",
    )
    (profile,) = list_video_profiles(str(tmp_path))
    assert profile.relative_path == "presets/" + source.name
    assert profile.type_label == "MiniMax H3 FL2VA"
    assert profile.settings["num_inference_steps"] == 8

    loras = ["minimax_h3_pi_2step_lora_bf16", "Motion+Detail H3.safetensors"]
    saved.update(num_inference_steps=2, activated_loras=loras)
    source.write_text(json.dumps(saved), encoding="utf-8")
    (profile,) = list_video_profiles(str(tmp_path))
    assert profile.settings == {
        "model_type": "minimax_h3_fl2va_pruned_pdd",
        "image_mode": 0,
        "video_length": 107,
        "num_inference_steps": 2,
        "image_prompt_type": "S",
        "activated_loras": loras,
        "prompt_enhancer": "",
    }


def test_wangp_rejects_cleartext_remote_frames():
    with pytest.raises(ValueError, match="HTTPS"):
        WanGPClient("http://192.0.2.1:8000/mcp")


@qtapp
async def test_wangp_status_without_status_key(monkeypatch):
    client = WanGPClient("http://localhost:8000/mcp")
    call = AsyncMock(
        side_effect=[
            {"job_id": "job-1", "done": False},
            {"job_id": "job-1", "done": False, "progress": {"status": "Denoising"}},
            {"job_id": "job-1", "done": True, "status": "done", "result": {"success": True}},
        ]
    )
    monkeypatch.setattr(client, "call", call)
    monkeypatch.setattr(wangp.asyncio, "sleep", AsyncMock())
    status = Mock()
    result = await client.wait_for_video("job-1", status)
    assert result["status"] == "done"
    assert call.await_count == 3
    assert "queued" in status.call_args_list[0].args[0]
    assert "Generating" in status.call_args_list[1].args[0]


@qtapp
async def test_comfy_drains_queue_and_observes_gpu_release():
    client = Mock()
    client._posting_job = False
    client._get = AsyncMock(
        side_effect=[
            {"queue_running": [[0, "job"]], "queue_pending": []},
            {"queue_running": [], "queue_pending": []},
            {"devices": [{"type": "cuda", "torch_vram_total": 1024**3}]},
            {
                "devices": [
                    {
                        "type": "cuda",
                        "torch_vram_total": 1024**3,
                        "torch_vram_free": 1024**3,
                    }
                ]
            },
        ]
    )
    client.free_memory = AsyncMock()
    client.take_back_waiting_job = AsyncMock()
    await ComfyClient.release_gpu_for_video(client)
    assert [call[0] for call in client.mock_calls] == [
        "_update_pause",
        "take_back_waiting_job",
        "_get",
        "take_back_waiting_job",
        "_get",
        "free_memory",
        "_get",
        "_get",
        "_update_pause",
    ]


@qtapp
async def test_cancel_during_gpu_handoff_cleans_frame_and_releases_request_lock():
    client = Mock(
        resolve_workspace=AsyncMock(),
        upload_frame=AsyncMock(return_value="@documents/uploads/frame/input.png"),
        delete_frame=AsyncMock(),
        call=AsyncMock(return_value={"valid": True}),
    )
    handoff_started = asyncio.Event()

    async def release():
        handoff_started.set()
        await asyncio.Future()

    comfy = Mock(release_gpu_for_video=AsyncMock(side_effect=release))
    task = asyncio.create_task(generate_video(client, {}, "prompt", b"png", comfy, Mock()))
    await asyncio.wait_for(handoff_started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [call.args for call in comfy.pause_for_video.call_args_list] == [(True,), (False,)]
    client.delete_frame.assert_awaited_once_with("@documents/uploads/frame/input.png")
    comfy.release_gpu_for_video.side_effect = RuntimeError("handoff unavailable")
    with pytest.raises(RuntimeError, match="handoff unavailable"):
        await generate_video(client, {}, "prompt", b"png", comfy, Mock())


@qtapp
async def test_wangp_queues_another_prompt_while_video_is_running():
    first_queued = asyncio.Event()
    second_queued = asyncio.Event()
    first_done = asyncio.Future()
    second_done = asyncio.Future()

    async def submit(tool, **kwargs):
        if tool == "wangp_validate":
            return {"valid": True}
        assert tool == "wangp_generate"
        assert kwargs["wait"] is False
        return {"job_id": kwargs["settings"]["prompt"]}

    async def wait_first(job_id, status):
        return await first_done

    async def wait_second(job_id, status):
        return await second_done

    first_client = Mock(
        resolve_workspace=AsyncMock(),
        upload_frame=AsyncMock(return_value="first.png"),
        delete_frame=AsyncMock(),
        call=AsyncMock(side_effect=submit),
        wait_for_video=AsyncMock(side_effect=wait_first),
    )
    second_client = Mock(
        resolve_workspace=AsyncMock(),
        upload_frame=AsyncMock(return_value="second.png"),
        delete_frame=AsyncMock(),
        call=AsyncMock(side_effect=submit),
        wait_for_video=AsyncMock(side_effect=wait_second),
    )
    comfy = Mock(release_gpu_for_video=AsyncMock())
    first = asyncio.create_task(
        generate_video(
            first_client, {}, "First prompt", b"png", comfy, Mock(), on_queued=first_queued.set
        )
    )
    tasks = [first]
    try:
        await asyncio.wait_for(first_queued.wait(), timeout=2)
        second = asyncio.create_task(
            generate_video(
                second_client,
                {},
                "Edited prompt",
                b"png",
                comfy,
                Mock(),
                on_queued=second_queued.set,
            )
        )
        tasks.append(second)
        await asyncio.wait_for(second_queued.wait(), timeout=2)
        assert not first.done()
        first_client.wait_for_video.assert_awaited_once()
        assert second_client.wait_for_video.await_args.args[0] == "Edited prompt"
        first_client.delete_frame.assert_not_called()
        second_client.delete_frame.assert_not_called()
        comfy.release_gpu_for_video.assert_awaited_once()

        first_done.set_result({"status": "done"})
        await first
        first_client.delete_frame.assert_awaited_once_with("first.png")
        assert [call.args for call in comfy.pause_for_video.call_args_list] == [(True,)]

        second_done.set_result({"status": "done"})
        await second
        second_client.delete_frame.assert_awaited_once_with("second.png")
        assert [call.args for call in comfy.pause_for_video.call_args_list] == [(True,), (False,)]
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
