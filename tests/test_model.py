"""Tests for ai_diffusion.model.DocumentModel - the document view model that collects UI parameters
and document data and forwards them as WorkflowInput to image generation clients."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import pytest
from krita import Document as MockKritaDocument
from krita import Krita, Selection
from PyQt5.QtCore import QByteArray, Qt
from PyQt5.QtWidgets import QApplication

from ai_diffusion.backend import pov, workflow
from ai_diffusion.backend.api import ConditioningInput, WorkflowInput, WorkflowKind
from ai_diffusion.backend.client import CheckpointInfo, ClientEvent, ClientMessage
from ai_diffusion.backend.comfy_client import ComfyClient
from ai_diffusion.backend.comfy_workflow import ComfyObjectInfo
from ai_diffusion.backend.resources import Arch, ControlMode
from ai_diffusion.document import KritaDocument
from ai_diffusion.files import File, FileCollection, FileLibrary
from ai_diffusion.image import BlendMode, Bounds, Extent, Image, ImageCollection
from ai_diffusion.layer import Layer, LayerType
from ai_diffusion.model.connection import Connection, ConnectionState
from ai_diffusion.model.custom_workflow import WorkflowCollection
from ai_diffusion.model.jobs import Job, JobKind, JobParams, JobRegion, JobState
from ai_diffusion.model.model import DocumentModel, ErrorKind, ProgressKind, no_error
from ai_diffusion.model.root import root
from ai_diffusion.pose_studio import PoseScene
from ai_diffusion.settings import (
    ApplyBehavior,
    ApplyRegionBehavior,
    GenerationFinishedAction,
    ServerBackend,
    ServerMode,
    settings,
)
from ai_diffusion.style import Style, Styles
from ai_diffusion.ui.widget import QueueButton

from .conftest import qtapp
from .mock.client import MockClient

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _wait_for_state(conn: Connection, *exclude: ConnectionState, timeout: int = 100):
    for _ in range(timeout):
        await asyncio.sleep(0)
        if conn.state not in exclude:
            return
    raise TimeoutError(f"Connection stuck at {conn.state!r} after {timeout} iterations")


def _make_style(checkpoint: str = "test_sd15.safetensors") -> Style:
    style = Style(Path("test.json"))
    style.checkpoints = [checkpoint]
    return style


@asynccontextmanager
async def _model_env(
    krita_doc: MockKritaDocument, workflows_folder: Path
) -> AsyncGenerator[tuple[DocumentModel, MockClient]]:
    """Async context manager that sets up a fully wired DocumentModel/MockClient pair and tears down
    the Connection cleanly on exit to avoid pending-task warnings."""
    from ai_diffusion.model.root import root as plugin_root

    client = MockClient()

    Krita.instance().setActiveDocument(krita_doc)
    doc = KritaDocument.active()
    assert doc is not None, "KritaDocument.active() returned None"

    conn = Connection()
    conn.connect(client)
    await _wait_for_state(conn, ConnectionState.connecting, ConnectionState.disconnected)
    assert conn.state is ConnectionState.connected

    wf_coll = WorkflowCollection(conn, folder=workflows_folder)
    model = DocumentModel(doc, conn, wf_coll)
    model.style = _make_style()
    conn.message_received.connect(model.handle_message)
    previous_connection = getattr(plugin_root, "_connection", None)
    plugin_root._connection = conn
    try:
        yield model, client
    finally:
        await conn.disconnect()
        if previous_connection is None:
            del plugin_root._connection
        else:
            plugin_root._connection = previous_connection


async def _wait_for_enqueue(
    client: MockClient, count: int = 1, timeout: int = 200
) -> list[WorkflowInput]:
    """Yield to the event loop until *count* WorkflowInputs have been enqueued."""
    for _ in range(timeout):
        await asyncio.sleep(0)
        if len(client.enqueued) >= count:
            return client.enqueued[:count]
    raise TimeoutError(f"Only {len(client.enqueued)}/{count} jobs enqueued within the timeout")


async def _run_generate(model: DocumentModel, client: MockClient) -> Job:
    """Call model.generate() and wait for the new job to appear in the queue with its ID set."""
    n = len(client.enqueued)
    model.generate()
    for _ in range(200):
        await asyncio.sleep(0)
        if len(client.enqueued) > n:
            if job := model.jobs.find(f"mock-job-{n}"):
                return job
    raise TimeoutError("Job was not enqueued in model.jobs")


async def _wait_for_job_state(job: Job, state: JobState, timeout: int = 100):
    """Yield to the event loop until the job reaches the expected state."""
    for _ in range(timeout):
        await asyncio.sleep(0)
        if job.state is state:
            return
    raise TimeoutError(f"Job stuck at {job.state!r}, expected {state!r}")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def workflows_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "workflows"
    folder.mkdir()
    return folder


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_generate_can_resume_comfy_during_wangp():
    client = ComfyClient(ComfyClient.default_url)
    model = Mock(spec=DocumentModel)
    model._connection = Mock(client_if_connected=client)
    model.error = no_error

    client.pause_for_video(True)
    DocumentModel.generate(model)
    assert model.error.kind is ErrorKind.warning
    assert not client._resumed.is_set()
    model._generate.assert_not_called()

    client.set_paused(True)
    DocumentModel.generate(model)
    model._generate.assert_called_once_with(model.queue_mode, allow_resolution_retry=True)
    assert not client._resumed.is_set()
    client.set_paused(False)
    assert client._resumed.is_set()

    client.pause_for_video(False)
    client.pause_for_video(True)
    DocumentModel.generate(model)
    assert not client._resumed.is_set()
    assert model._generate.call_count == 1


@qtapp
async def test_generate_simple(workflows_dir: Path):
    """With no selection and strength=1.0 the forwarded workflow should be WorkflowKind.generate."""
    krita_doc = Krita.instance().openDocument("test")
    async with _model_env(krita_doc, workflows_dir) as (model, client):
        model.strength = 1.0
        model.regions.positive = "a red cat"
        model.generate()

        result = await _wait_for_enqueue(client)
        assert result[0].kind is WorkflowKind.generate
        # Pure generation: no input image is passed to the workflow
        assert result[0].images is not None
        assert result[0].images.initial_image is None


@qtapp
async def test_live_generation_discards_stale_result_and_renders_full_quality(
    workflows_dir: Path, monkeypatch
):
    monkeypatch.setattr("ai_diffusion.model.model.ComfyClient", MockClient)
    monkeypatch.setattr(workflow, "generate_seed", lambda: 123)
    krita_doc = Krita.instance().openDocument("test")
    async with _model_env(krita_doc, workflows_dir) as (model, client):
        checkpoint = "krea2_turbo_fp8_scaled.safetensors"
        client.models.checkpoints[checkpoint] = CheckpointInfo(checkpoint, Arch.krea2)
        style = _make_style(checkpoint)
        style.sampler = "Flux - Euler simple"
        style.cfg_scale = 1.0
        style.sampler_steps = 8
        model.style = style
        model.regions.positive = "A cat"
        model.seed = 777
        assert not model.live_generation.available
        client.models.loras = [workflow.krea_live_lora]
        assert model.live_generation.available

        cancelled = []
        previews = []
        images = ImageCollection([Image.create(Extent(64, 64), fill=Qt.GlobalColor.blue)])
        write_preview = model._write_preview_layer

        def record_preview(*args, **kwargs):
            previews.append(args)
            write_preview(*args, **kwargs)

        monkeypatch.setattr(model, "_write_preview_layer", record_preview)

        async def finish_stale_preview(job_id):
            cancelled.append(job_id)
            client.push(ClientMessage(ClientEvent.finished, job_id, images=images))

        monkeypatch.setattr(client, "cancel_preview", finish_stale_preview, raising=False)

        async def wait_until(predicate):
            async with asyncio.timeout(3):
                while not predicate():
                    await asyncio.sleep(0.02)

        model.live_generation.is_active = True
        try:
            assert model.fixed_seed and model.seed == 123
            assert model.live_generation.seed_settings_before_live == (777, False, False)
            model.fixed_seed = False
            model.seed_increment = True
            assert model.fixed_seed and not model.seed_increment
            await wait_until(lambda: len(client.enqueued) == 1)
            model.regions.positive = "A cat in"
            await wait_until(lambda: cancelled)
            model.regions.positive = "A cat in a garden"
            await asyncio.sleep(0.2)
            assert len(client.enqueued) == 1
            assert not previews
            await wait_until(lambda: len(client.enqueued) == 2)

            preview = client.enqueued[1]
            assert preview.sampling and (preview.sampling.seed, preview.sampling.total_steps) == (
                123,
                2,
            )
            assert preview.conditioning and preview.conditioning.positive == model.regions.positive
            assert cancelled == ["mock-job-0"]
            client.push(ClientMessage(ClientEvent.finished, "mock-job-1", images=images))
            await wait_until(lambda: previews)
            assert len(previews) == 1
            assert previews[0][0] == "[Live] Preview"
            assert model._layer and not model.preview_layer_id and not krita_doc.autosave()
            live_layer_id = model._layer.id

            model.live_generation.randomize_seed()
            assert model.seed == 124
            await wait_until(lambda: len(client.enqueued) == 3)
            rerolled = client.enqueued[2]
            assert rerolled.sampling and rerolled.sampling.seed == 124
            client.push(ClientMessage(ClientEvent.finished, "mock-job-2", images=images))
            await wait_until(lambda: len(previews) == 2)

            model.generate()
            assert model.layers.updated().find(live_layer_id) is None
            assert krita_doc.autosave()
            await wait_until(lambda: len(client.enqueued) == 4)
            full = client.enqueued[3]
            assert full.sampling and (full.sampling.seed, full.sampling.total_steps) == (124, 8)
            assert full.models and not full.models.loras
            assert not full.extent.fast_preview
            assert model.fixed_seed
        finally:
            model.live_generation.is_active = False
            if model.live_generation._task is not None:
                await model.live_generation._task
        assert model.seed == 777
        assert not model.fixed_seed and not model.seed_increment


@pytest.mark.parametrize("size", [640, 768])
@qtapp
async def test_live_resolution_switches_from_moss_to_krea2(workflows_dir: Path, monkeypatch, size):
    if not isinstance(QApplication.instance(), QApplication):
        pytest.skip("Requires QApplication")
    monkeypatch.setattr("ai_diffusion.model.model.ComfyClient", MockClient)
    monkeypatch.setattr(MockClient, "performance_settings", ComfyClient.performance_settings)
    monkeypatch.setattr(settings, "krea2_live_resolution", size)

    moss = "moss_image_sft_int8_convrot.safetensors"
    krea = "krea2_turbo_fp8_scaled.safetensors"
    create_document = cast(Callable[[int, int], MockKritaDocument], MockKritaDocument)
    krita = Krita.instance()
    krita.setActiveDocument(create_document(1536, 1024))
    document = krita.openDocument("test")
    async with _model_env(document, workflows_dir) as (model, client):
        monkeypatch.setattr(root, "model_for_active_document", lambda: model)
        monkeypatch.setattr(root, "_models", [], raising=False)
        client.models.checkpoints[moss] = CheckpointInfo(moss, Arch.moss)
        client.models.checkpoints[krea] = CheckpointInfo(krea, Arch.krea2)
        client.models.loras = [workflow.moss_live_lora, workflow.krea_live_lora]
        model.style = _make_style(moss)
        button = QueueButton()
        popup = button._popup
        slider = popup._live_resolution_slider
        model.live_generation.is_active = True
        try:
            assert slider.isHidden()
            await _wait_for_enqueue(client)
            assert client.enqueued[0].extent.initial == Extent(512, 352)

            client.push(ClientMessage(ClientEvent.finished, "mock-job-0"))
            model.style = _make_style(krea)
            assert model.live_generation.is_active
            assert not slider.isHidden()
            assert slider.value() * 128 == size
            assert popup._live_resolution_display.text() == f"{size} px"
            await _wait_for_enqueue(client, count=2)
            assert client.enqueued[1].extent.initial.longest_side == size
        finally:
            client.push(ClientMessage(ClientEvent.finished, "mock-job-1"))
            model.live_generation.is_active = False
            if model.live_generation._task is not None:
                await model.live_generation._task


@pytest.mark.parametrize(
    "error, disable",
    [
        ("Krita Live VRAM has insufficient capacity for both models", True),
        ("CUDA out of memory", True),
        ("Experimental node failed", False),
    ],
)
@qtapp
async def test_live_vram_retries_with_the_same_input(
    workflows_dir: Path, monkeypatch, error, disable
):
    monkeypatch.setattr("ai_diffusion.model.model.ComfyClient", MockClient)
    monkeypatch.setattr(settings, "keep_live_models_loaded", True)
    saved = []
    monkeypatch.setattr(settings, "save", lambda: saved.append(settings.keep_live_models_loaded))
    doc = Krita.instance().openDocument("test")
    async with _model_env(doc, workflows_dir) as (model, client):
        checkpoint = "krea2_turbo_fp8_scaled.safetensors"
        client.models.checkpoints[checkpoint] = CheckpointInfo(checkpoint, Arch.krea2)
        client.models.loras = [workflow.krea_live_lora]
        client.models.node_inputs = ComfyObjectInfo({"KritaKeepLiveModelsLoaded": {}})
        model.style = _make_style(checkpoint)
        model.regions.positive = "A cat"
        model.live_generation.is_active = True
        try:
            async with asyncio.timeout(3):
                while len(client.enqueued) < 1:
                    await asyncio.sleep(0.02)
                experiment = client.enqueued[0]
                assert experiment.models and experiment.models.keep_live_models_loaded
                client.push(ClientMessage(ClientEvent.error, "mock-job-0", error=error))
                while len(client.enqueued) < 2:
                    await asyncio.sleep(0.02)
                retry = client.enqueued[1]
                assert retry.models and not retry.models.keep_live_models_loaded
                assert retry.sampling == experiment.sampling
                assert retry.conditioning == experiment.conditioning
                assert model.error == no_error
                assert settings.keep_live_models_loaded is not disable
                assert (model.live_generation.vram_warning.kind is ErrorKind.warning) is disable
                assert (False in saved) is disable
                model.live_generation.dismiss_vram_warning()
                assert model.live_generation.vram_warning == no_error
                client.push(ClientMessage(ClientEvent.error, "mock-job-1", error="standard error"))
                while model.error == no_error:
                    await asyncio.sleep(0.02)
                assert len(client.enqueued) == 2
        finally:
            model.live_generation.is_active = False
            if model.live_generation._task is not None:
                await model.live_generation._task


@qtapp
async def test_make_povs_enqueues_one_series(workflows_dir: Path, monkeypatch):
    krita_doc = Krita.instance().openDocument("test")
    layer = krita_doc.createNode("Source", "paintlayer")
    image = Image.create(Extent(512, 512), fill=Qt.GlobalColor.blue)
    layer.setPixelData(image.to_packed_bytes(), 0, 0, 512, 512)
    krita_doc.rootNode().addChildNode(layer, None)

    async with _model_env(krita_doc, workflows_dir) as (model, client):
        monkeypatch.setattr(settings, "server_mode", ServerMode.managed)
        monkeypatch.setattr(settings, "server_backend", ServerBackend.cuda)
        monkeypatch.setattr(settings, "server_components", [pov.pov_component])
        checkpoint = "krea2_turbo_int8_convrot.safetensors"
        client.models.checkpoints[checkpoint] = CheckpointInfo(checkpoint, Arch.krea2)
        character_lora = File.remote("characters/android.safetensors")
        files = FileLibrary(FileCollection(), FileCollection())
        files.loras.add(character_lora)
        monkeypatch.setattr(FileLibrary, "instance", lambda: files)
        client.models.loras = [pov.pov_lora, character_lora.id]
        client.models.resources.update({
            "text_encoder-qwen_3vl_4b-krea2": "encoder.safetensors",
            "vae-default-krea2": "vae.safetensors",
        })
        client.models.node_inputs = ComfyObjectInfo({name: {} for name in pov.pov_nodes})
        client.models.node_inputs.nodes["KritaPOVNormal"] = {
            "input": {"optional": {"subject_context": ["STRING"]}}
        }
        model.style = _make_style(checkpoint)
        prompt = "Retain the user prompt <lora:android:0.65>"
        model.regions.positive = prompt
        assert model.pov_available
        model.make_povs()
        model.make_povs()
        jobs = await _wait_for_enqueue(client, count=6)
        assert len(client.enqueued) == 6
        assert len({id(job.image) for job in jobs}) == 1
        assert all(
            job.conditioning and job.conditioning.positive == "Retain the user prompt"
            for job in jobs
        )
        assert all(
            job.models
            and [(lora.name, lora.strength) for lora in job.models.loras]
            == [(pov.pov_lora, 1.0), (character_lora.id, 0.65)]
            for job in jobs
        )
        assert len({job.params.batch_id for job in model.jobs}) == 1
        assert [job.params.metadata["camera"]["azimuth"] for job in model.jobs] == [
            45,
            90,
            135,
            180,
            -135,
            -90,
        ]
        assert model.regions.positive == prompt
        finished, failed, *remaining = list(model.jobs)
        monkeypatch.setattr(settings, "generation_finished_action", GenerationFinishedAction.apply)
        layer_count = len(model.layers.images)
        model.jobs.set_results(finished, ImageCollection([image]))
        model._show_sampling_preview(finished, finished.results)
        preview_id = model.preview_layer_id
        assert preview_id
        model._finish_job(finished, ClientEvent.finished)
        assert model.preview_layer_id == preview_id
        assert len(model.layers.images) == layer_count + 1
        assert finished.id is not None
        model.hide_preview(delete_layer=True)
        model.jobs.select(finished.id, 0)
        assert model.preview_layer_id
        assert len(model.layers.images) == layer_count + 1
        assert failed.id is not None
        model.handle_message(
            ClientMessage(ClientEvent.error, failed.id, error="Test render failure")
        )
        assert finished.state is JobState.finished
        assert failed.state is JobState.cancelled
        assert all(job.state is JobState.queued for job in remaining)
        assert model.clear_queued() == [job.id for job in remaining]
        assert list(model.history) == [finished]

        model.make_povs(vertical=True)
        jobs = await _wait_for_enqueue(client, count=11)
        views = [job.camera_view for job in jobs[6:]]
        assert [(view.azimuth, view.elevation) for view in views if view is not None] == [
            (0, -60),
            (0, 60),
            (180, -60),
            (180, 0),
            (180, 60),
        ]


@qtapp
async def test_generate_references(workflows_dir: Path):
    krita_doc = Krita.instance().openDocument("test")

    # Add three layers with distinct solid colours so we can identify them by image content
    layer_colors = [
        ("a", Qt.GlobalColor.red),
        ("b", Qt.GlobalColor.green),
        ("c", Qt.GlobalColor.blue),
    ]
    layer_images: dict[str, Image] = {}
    layer_nodes = {}
    for name, color in layer_colors:
        node = krita_doc.createNode(name, "paintlayer")
        img = Image.create(Extent(512, 512), fill=color)
        node.setPixelData(img.to_packed_bytes(), 0, 0, 512, 512)
        krita_doc.rootNode().addChildNode(node, None)
        layer_images[name] = img
        layer_nodes[name] = node

    async with _model_env(krita_doc, workflows_dir) as (model, client):
        # Register a flux2_4b checkpoint so the model resolves to that architecture;
        # flux2_4b uses the "image X" replacement format for <layer:name> tokens.
        client.models.checkpoints["test_flux2.safetensors"] = CheckpointInfo(
            "test_flux2.safetensors", Arch.flux2_4b
        )
        model.style = _make_style("test_flux2.safetensors")
        model.strength = 1.0

        # Add an explicit reference control layer for layer "a"
        krita_doc.setActiveNode(layer_nodes["a"])
        ctrl = model.regions.control.emplace()
        ctrl.set_mode(ControlMode.reference)

        # Reference layers "b" and "c" (with a duplicate "b") via the prompt
        model.regions.positive = "Use <layer:b> and <layer:c>, repeat <layer:b>"
        model.generate()

        result = await _wait_for_enqueue(client)
        assert result[0].kind is WorkflowKind.generate

        cond = result[0].conditioning
        assert cond is not None

        # All three layers were added as reference controls in order a, b, c
        assert len(cond.control) == 3
        assert all(c.mode is ControlMode.reference for c in cond.control)
        ctrl_imgs = [c.image for c in cond.control]
        assert all(img is not None for img in ctrl_imgs)
        img_a, img_b, img_c = ctrl_imgs[0], ctrl_imgs[1], ctrl_imgs[2]
        assert img_a is not None and img_b is not None and img_c is not None
        assert Image.compare(img_a, layer_images["a"]) < 0.01
        assert Image.compare(img_b, layer_images["b"]) < 0.01
        assert Image.compare(img_c, layer_images["c"]) < 0.01

        # Indexing starts at 2 because in edit mode the first image is always
        # implicitly the canvas.
        assert cond.positive == "Use image 2 and image 3, repeat image 2"


@qtapp
async def test_generate_refine(workflows_dir: Path):
    """With an input image and strength<1.0 the forwarded workflow should be WorkflowKind.refine
    and the initial_image should reflect the content of the Krita document."""
    krita_doc = Krita.instance().openDocument("test")
    red_img = Image.create(Extent(512, 512), fill=Qt.GlobalColor.red)
    bg_node = krita_doc.rootNode().childNodes()[0]
    bg_node.setPixelData(red_img.to_packed_bytes(), 0, 0, 512, 512)

    async with _model_env(krita_doc, workflows_dir) as (model, client):
        model.strength = 0.5
        model.regions.positive = "a blue sky"
        model.generate()

        result = await _wait_for_enqueue(client)
        assert result[0].kind is WorkflowKind.refine

        # The workflow must carry the document image as initial input
        assert result[0].images is not None
        assert result[0].images.initial_image is not None
        assert Image.compare(result[0].images.initial_image, red_img) < 0.01


@qtapp
async def test_generate_inpaint(workflows_dir: Path):
    """With an active selection and strength=1.0 the forwarded workflow should be
    WorkflowKind.inpaint; the initial_image and hires_mask must reflect the document
    image and the active selection respectively."""
    krita_doc = Krita.instance().openDocument("test")
    # Paint a solid colour so pixels are easy to reason about
    blue_bgra = bytes([200, 0, 0, 255] * 512 * 512)  # BGRA: B=200 G=0 R=0 A=255
    bg_node = krita_doc.rootNode().childNodes()[0]
    bg_node.setPixelData(QByteArray(blue_bgra), 0, 0, 512, 512)

    # Place a 256×256 selection in the centre of the 512×512 canvas
    sel = Selection()
    sel_x, sel_y, sel_w, sel_h = 128, 128, 256, 256
    sel.setPixelData(QByteArray(bytes([0xFF] * sel_w * sel_h)), sel_x, sel_y, sel_w, sel_h)
    krita_doc.setSelection(sel)

    async with _model_env(krita_doc, workflows_dir) as (model, client):
        model.strength = 1.0
        model.regions.positive = "a white cloud"
        model.generate()

        result = await _wait_for_enqueue(client)
        assert result[0].kind is WorkflowKind.inpaint

        # An inpaint workflow must supply both an input image and a mask
        assert result[0].images is not None
        assert result[0].images.initial_image is not None
        assert result[0].images.hires_mask is not None

        # The image must not be empty (some extent covering the selection context area)
        img = result[0].images.initial_image
        assert img.extent.width > 0 and img.extent.height > 0

        # The mask is a grayscale image the same size as the input image; it must
        # have fully-white pixels where the selection was active.
        mask_img = result[0].images.hires_mask
        assert mask_img.extent == img.extent
        # The selection centre maps to (sel_cx - bounds.x, sel_cy - bounds.y) within the
        # cropped canvas.  We only verify that at least some mask pixels are fully selected
        # (value 255 in grayscale) to confirm the selection was transferred.
        mask_arr = mask_img.to_array()  # shape (H, W, 1), values in [0, 1]
        assert float(mask_arr.max()) > 0.99, "hires_mask should have fully-selected pixels"


@qtapp
async def test_generate_batch(workflows_dir: Path):
    """With batch_count=8 and a wildcard prompt, DocumentModel.generate should enqueue 8 separate jobs.
    Each job re-evaluates the wildcard with a different seed, so both options must appear."""
    krita_doc = Krita.instance().openDocument("test")
    async with _model_env(krita_doc, workflows_dir) as (model, client):
        # Fix the seed so wildcard resolution is deterministic across runs
        model.fixed_seed = True
        model.seed = 0
        model.batch_count = 8
        model.regions.positive = "{apple|banana}"
        model.generate()

        results = await _wait_for_enqueue(client, count=8)
        assert len(results) == 8

        prompts = [r.conditioning.positive for r in results]  # type: ignore[union-attr]
        assert all(p in ("apple", "banana") for p in prompts)
        # With seed=0 and the default batch_size both options are guaranteed to appear
        assert "apple" in prompts
        assert "banana" in prompts


# ---------------------------------------------------------------------------
# Job processing tests
# ---------------------------------------------------------------------------


@qtapp
async def test_job_queued_progress_finished(workflows_dir: Path):
    """Happy path: queued → progress → finished delivers result images and marks the job done."""
    krita_doc = Krita.instance().openDocument("test")
    async with _model_env(krita_doc, workflows_dir) as (model, client):
        job = await _run_generate(model, client)
        assert job.id is not None

        client.push(ClientMessage(ClientEvent.queued, job.id))
        await _wait_for_job_state(job, JobState.executing)
        assert model.progress == -1

        client.push(ClientMessage(ClientEvent.progress, job.id, progress=0.5))
        await asyncio.sleep(0)
        assert job.state is JobState.executing
        assert model.progress == pytest.approx(0.5)
        assert model.progress_kind is ProgressKind.generation

        result_images = ImageCollection([Image.create(Extent(512, 512))])
        client.push(ClientMessage(ClientEvent.finished, job.id, images=result_images))
        await _wait_for_job_state(job, JobState.finished)
        assert model.progress == pytest.approx(1.0)
        assert len(job.results) == 1


@qtapp
async def test_job_queued_upload_progress_interrupted(workflows_dir: Path):
    """Upload phase followed by generation progress, then server interruption → job cancelled."""
    krita_doc = Krita.instance().openDocument("test")
    async with _model_env(krita_doc, workflows_dir) as (model, client):
        job = await _run_generate(model, client)
        assert job.id is not None

        client.push(ClientMessage(ClientEvent.queued, job.id))
        await _wait_for_job_state(job, JobState.executing)

        client.push(ClientMessage(ClientEvent.upload, job.id, progress=0.3))
        await asyncio.sleep(0)
        assert job.state is JobState.executing
        assert model.progress_kind is ProgressKind.upload
        assert model.progress == pytest.approx(0.3)

        client.push(ClientMessage(ClientEvent.progress, job.id, progress=0.6))
        await asyncio.sleep(0)
        assert model.progress_kind is ProgressKind.generation

        client.push(ClientMessage(ClientEvent.interrupted, job.id))
        await _wait_for_job_state(job, JobState.cancelled)
        assert model.progress == pytest.approx(0.0)


@qtapp
async def test_job_payment_required(workflows_dir: Path):
    """Payment required response marks the job as cancelled and sets an insufficient-funds error."""
    krita_doc = Krita.instance().openDocument("test")
    async with _model_env(krita_doc, workflows_dir) as (model, client):
        job = await _run_generate(model, client)
        assert job.id is not None

        client.push(ClientMessage(ClientEvent.queued, job.id))
        await _wait_for_job_state(job, JobState.executing)

        client.push(
            ClientMessage(
                ClientEvent.payment_required,
                job.id,
                error="insufficient funds",
                result={"balance": 0, "cost": 10},
            )
        )
        await _wait_for_job_state(job, JobState.cancelled)
        assert model.error.kind is ErrorKind.insufficient_funds


@qtapp
async def test_job_queued_progress_error(workflows_dir: Path):
    """Server error mid-generation marks the job as cancelled and surfaces the error message."""
    krita_doc = Krita.instance().openDocument("test")
    async with _model_env(krita_doc, workflows_dir) as (model, client):
        job = await _run_generate(model, client)
        assert job.id is not None

        client.push(ClientMessage(ClientEvent.queued, job.id))
        await _wait_for_job_state(job, JobState.executing)

        client.push(ClientMessage(ClientEvent.progress, job.id, progress=0.5))
        await asyncio.sleep(0)
        assert job.state is JobState.executing

        client.push(ClientMessage(ClientEvent.error, job.id, error="CUDA out of memory"))
        await _wait_for_job_state(job, JobState.cancelled)
        assert model.error.kind is ErrorKind.server_error
        assert "CUDA out of memory" in model.error.message


@qtapp
async def test_job_disconnect_reconnect(workflows_dir: Path):
    """Sporadic disconnect during generation: the first job's result is lost but its state is
    cleaned up (cancelled) when a second job completes successfully after reconnecting."""
    krita_doc = Krita.instance().openDocument("test")
    async with _model_env(krita_doc, workflows_dir) as (model, client):
        # Enqueue first job and drive it into executing state
        job1 = await _run_generate(model, client)
        assert job1.id is not None
        client.push(ClientMessage(ClientEvent.queued, job1.id))
        await _wait_for_job_state(job1, JobState.executing)
        client.push(ClientMessage(ClientEvent.progress, job1.id, progress=0.4))
        await asyncio.sleep(0)

        # Simulate a sporadic server disconnect followed immediately by reconnect.
        # Connection handles these internally; job states are not touched yet.
        client.push(ClientMessage(ClientEvent.disconnected, ""))
        client.push(ClientMessage(ClientEvent.connected, ""))
        await asyncio.sleep(0)
        assert job1.state is JobState.executing  # still executing, just a hiccup

        # After reconnect the user triggers a new generation
        job2 = await _run_generate(model, client)
        assert job2.id is not None
        client.push(ClientMessage(ClientEvent.queued, job2.id))
        await _wait_for_job_state(job2, JobState.executing)
        client.push(ClientMessage(ClientEvent.progress, job2.id, progress=0.7))
        await asyncio.sleep(0)

        result_images = ImageCollection([Image.create(Extent(512, 512))])
        client.push(ClientMessage(ClientEvent.finished, job2.id, images=result_images))
        await _wait_for_job_state(job2, JobState.finished)

        # Finishing job2 cleans up job1 via _cancel_earlier_jobs
        assert job1.state is JobState.cancelled
        assert model.error == no_error


# ---------------------------------------------------------------------------
# Helpers for result / preview tests
# ---------------------------------------------------------------------------

_DOC_EXTENT = Extent(512, 512)
_DOC_BOUNDS = Bounds(0, 0, 512, 512)

# Solid fill colours chosen so images are visually distinct and easy to compare.
_RED = 0xFFFF0000
_GREEN = 0xFF00FF00


def _make_finished_job(
    model: DocumentModel,
    result_images: list[Image],
    regions: list[JobRegion] | None = None,
    bounds: Bounds = _DOC_BOUNDS,
    seed: int = 42,
) -> Job:
    """Add a finished diffusion job with the given result images to *model*'s queue."""
    params = JobParams(bounds=bounds, name="test job", seed=seed)
    if regions:
        params.regions = regions
    job = model.jobs.add(JobKind.diffusion, params)
    job.id = "test-job"
    assert job.id is not None
    model.jobs.set_results(job, ImageCollection(result_images))
    job.state = JobState.finished
    return job


def _paint_layers(model: DocumentModel) -> list[Layer]:
    """Return all paint layers currently visible in the document tree."""
    return [l for l in model.layers.updated().images if l.type is LayerType.paint]


def _layer_matches(layer: Layer, expected: Image, bounds: Bounds) -> bool:
    """True when *layer*'s pixel content at *bounds* is nearly identical to *expected*.

    Image.compare() returns a normalised RMSE in [0, 1] (values are divided by 255
    before comparison), so 0.01 is a tight but noise-tolerant threshold.
    """
    if layer.bounds.is_zero:
        return False
    return Image.compare(layer.get_pixels(bounds), expected) < 0.01


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@qtapp
async def test_show_preview(workflows_dir: Path):
    """show_preview creates a locked layer the first time; the second call reuses it."""
    krita_doc = Krita.instance().openDocument("test")
    async with _model_env(krita_doc, workflows_dir) as (model, _client):
        await asyncio.sleep(0)  # let _handle_messages task start before disconnect
        result = Image.create(_DOC_EXTENT, fill=_RED)
        job = _make_finished_job(model, [result])
        assert job.id is not None

        # ── first call: a brand-new layer should be created ───────────────
        model.show_preview(job.id, 0)

        # Identify the preview layer from the document tree: it is the one locked layer.
        all_layers = _paint_layers(model)
        assert len(all_layers) == 2, "expected Background + 1 preview layer"
        preview_layers = [l for l in all_layers if l.is_locked]
        assert len(preview_layers) == 1, "expected exactly one locked (preview) layer"
        preview_layer = preview_layers[0]

        # Layer content must match the job result image.
        assert _layer_matches(preview_layer, result, _DOC_BOUNDS)

        # ── second call: must reuse the same layer, not create a new one ───
        model.show_preview(job.id, 0)

        all_layers_after = _paint_layers(model)
        assert len(all_layers_after) == 2, "second call must not add another layer"
        # The locked layer's identity (id) must be unchanged.
        preview_layers_after = [l for l in all_layers_after if l.is_locked]
        assert len(preview_layers_after) == 1
        assert preview_layers_after[0].id == preview_layer.id, (
            "second show_preview must reuse the existing layer"
        )


@qtapp
@pytest.mark.parametrize(
    "behavior",
    [ApplyBehavior.layer, ApplyBehavior.layer_active, ApplyBehavior.replace],
    ids=["layer", "layer_active", "replace"],
)
async def test_apply_result(workflows_dir: Path, behavior: ApplyBehavior):
    """apply_result writes the image to the correct document layer for every ApplyBehavior."""
    krita_doc = Krita.instance().openDocument("test")
    async with _model_env(krita_doc, workflows_dir) as (model, _client):
        await asyncio.sleep(0)  # let _handle_messages task start before disconnect
        result = Image.create(_DOC_EXTENT, fill=_RED)
        params = JobParams(bounds=_DOC_BOUNDS, name="diffusion", seed=7)

        model.apply_result(result, params, behavior=behavior)

        # Regardless of behavior, a paint layer with the result content must exist.
        matches = [l for l in _paint_layers(model) if _layer_matches(l, result, _DOC_BOUNDS)]
        assert len(matches) >= 1, f"no layer with the result image found for {behavior}"

        if behavior in (ApplyBehavior.layer, ApplyBehavior.layer_active):
            # A completely new layer was added; the document grows by one.
            assert len(_paint_layers(model)) == 2
        # For ApplyBehavior.replace, update_layer_image schedules the old layer for async
        # removal, so only the presence of the result content is asserted above.


@qtapp
async def test_apply_preview(workflows_dir: Path):
    """Applying a result removes the preview layer that was shown beforehand."""
    krita_doc = Krita.instance().openDocument("test")
    async with _model_env(krita_doc, workflows_dir) as (model, _client):
        await asyncio.sleep(0)  # let _handle_messages task start before disconnect
        result = Image.create(_DOC_EXTENT, fill=_GREEN)
        job = _make_finished_job(model, [result])
        assert job.id is not None

        # Show preview → a locked layer appears in the document tree.
        model.show_preview(job.id, 0)
        layers_with_preview = _paint_layers(model)
        preview_layers = [l for l in layers_with_preview if l.is_locked]
        assert len(preview_layers) == 1, "expected exactly one locked (preview) layer"
        preview_layer_id = preview_layers[0].id

        # Apply the result → preview layer must be removed synchronously.
        model.apply_generated_result(job.id, 0)

        # The preview node is no longer in the layer tree.
        assert model.layers.updated().find(preview_layer_id) is None, (
            "preview layer must be removed from the document after apply"
        )

        # The result image was written to a new layer in the document.
        result_layers = [l for l in _paint_layers(model) if _layer_matches(l, result, _DOC_BOUNDS)]
        assert len(result_layers) >= 1


@qtapp
async def test_apply_region_replace(workflows_dir: Path):
    """ApplyRegionBehavior.replace updates the linked region layers in place and re-links regions."""
    krita_doc = Krita.instance().openDocument("test")
    async with _model_env(krita_doc, workflows_dir) as (model, _client):
        await asyncio.sleep(0)  # let _handle_messages task start before disconnect
        result = Image.create(_DOC_EXTENT, fill=_RED)

        # ── document setup: two paint layers ──────────────────────────────
        # 'Background' is already active.  Add a second paint layer on top.
        layer1 = model.layers.active  # Background
        layer2 = model.layers.create("Layer 2", Image.create(_DOC_EXTENT, fill=_GREEN), _DOC_BOUNDS)

        # ── region setup: each region linked to one layer ─────────────────
        region1 = model.regions.emplace()
        region1.link(layer1)

        region2 = model.regions.emplace()
        region2.link(layer2)

        # ── build a job with two JobRegions, one per document layer ───────
        job_regions = [
            JobRegion(layer_id=layer1.id_string, prompt="prompt A", bounds=_DOC_BOUNDS),
            JobRegion(layer_id=layer2.id_string, prompt="prompt B", bounds=_DOC_BOUNDS),
        ]
        job = _make_finished_job(model, [result], regions=job_regions)

        # ── apply with replace behavior ───────────────────────────────────
        model.apply_result(
            result,
            job.params,
            behavior=ApplyBehavior.layer,
            region_behavior=ApplyRegionBehavior.replace,
        )

        # Two replacement layers must exist, each carrying the result image content.
        # (The original layers are scheduled for async removal via remove_later().)
        all_paint = _paint_layers(model)
        replacements = [l for l in all_paint if _layer_matches(l, result, _DOC_BOUNDS)]
        assert len(replacements) == 2, (
            f"expected 2 replacement layers with result content, got {len(replacements)}"
        )

        # Each replacement layer must carry the result image content.
        for layer in replacements:
            assert _layer_matches(layer, result, _DOC_BOUNDS), (
                f"layer '{layer.name}' does not contain the expected result image"
            )

        # Each region must now be linked to one of the replacement layers.
        for region in (region1, region2):
            linked = [l for l in replacements if region.is_linked(l)]
            assert len(linked) >= 1, f"region '{region.positive}' lost its layer link after apply"


@qtapp
async def test_apply_region_group(workflows_dir: Path):
    """ApplyRegionBehavior.layer_group places results inside groups, hides old layers,
    and applies the group's alpha mask to the new result content."""
    krita_doc = Krita.instance().openDocument("test")
    async with _model_env(krita_doc, workflows_dir) as (model, _client):
        await asyncio.sleep(0)  # let _handle_messages task start before disconnect

        HALF = _DOC_EXTENT.width // 2

        # ── document setup ────────────────────────────────────────────────
        # layer1: root-level paint layer, left half transparent, right half opaque.
        layer1_content = Image.create(_DOC_EXTENT, fill=0)
        layer1_content.draw_image(
            Image.create(Extent(HALF, _DOC_EXTENT.height), fill=_GREEN),
            (HALF, 0),
            blend=BlendMode.replace,
        )
        layer1 = model.layers.create("Layer 1", layer1_content, _DOC_BOUNDS)

        # group: an existing group layer containing one paint layer.
        # The paint layer has the complementary alpha: left opaque, right transparent.
        group_child_content = Image.create(_DOC_EXTENT, fill=0)
        group_child_content.draw_image(
            Image.create(Extent(HALF, _DOC_EXTENT.height), fill=_GREEN),
            (0, 0),
            blend=BlendMode.replace,
        )
        group = model.layers.create_group("Layer Group")
        layer_in_group = model.layers.create(
            "In Group", group_child_content, _DOC_BOUNDS, parent=group
        )

        # ── regions ───────────────────────────────────────────────────────
        region1 = model.regions.emplace()
        region1.link(layer1)

        region2 = model.regions.emplace()
        region2.link(group)

        # ── job ──────────────────────────────────────────────────────────
        result = Image.create(_DOC_EXTENT, fill=_RED)
        job_regions = [
            JobRegion(layer_id=layer1.id_string, prompt="region1", bounds=_DOC_BOUNDS),
            JobRegion(layer_id=group.id_string, prompt="region2", bounds=_DOC_BOUNDS),
        ]
        job = _make_finished_job(model, [result], regions=job_regions)

        # ── apply ────────────────────────────────────────────────────────
        model.apply_result(
            result,
            job.params,
            behavior=ApplyBehavior.layer,
            region_behavior=ApplyRegionBehavior.layer_group,
        )

        # ── check: layer1 placed into a new group ─────────────────────────
        new_group = layer1.parent_layer
        assert new_group is not None
        assert new_group.type is LayerType.group
        assert not new_group.is_root

        # The result layer is the last child (topmost) of new_group; layer1 is below it.
        children1 = new_group.child_layers
        assert len(children1) == 2
        assert children1[-1] is not layer1  # result layer, not the original
        result1 = children1[-1]

        # region1 must now be linked to the new group (not the ungrouped layer1).
        assert region1.is_linked(new_group)

        # ── check: result for the already-grouped region is in the existing group ──
        children2 = group.child_layers
        assert len(children2) == 2
        assert children2[-1] is not layer_in_group
        result2 = children2[-1]

        # ── check: old layers hidden, new result layers visible ───────────
        assert not layer1.is_visible, "layer1 must be hidden after apply"
        assert not layer_in_group.is_visible, "layer_in_group must be hidden after apply"
        assert result1.is_visible, "result1 must be visible"
        assert result2.is_visible, "result2 must be visible"

        # ── check: alpha from existing layers applied to result content ───
        # layer1 had right half opaque → result1 right is red, left transparent.
        p1 = result1.get_pixels(_DOC_BOUNDS)
        r1_right = p1.pixel(HALF + 50, 50)
        r1_left = p1.pixel(50, 50)
        assert isinstance(r1_right, tuple) and r1_right[3] == 255, (
            "result1: right side must be opaque"
        )
        assert r1_right[:3] == (255, 0, 0), "result1: right side must be red"
        assert isinstance(r1_left, tuple) and r1_left[3] == 0, (
            "result1: left side must be transparent"
        )

        # layer_in_group had left half opaque → result2 left is red, right transparent.
        p2 = result2.get_pixels(_DOC_BOUNDS)
        r2_left = p2.pixel(50, 50)
        r2_right = p2.pixel(HALF + 50, 50)
        assert isinstance(r2_left, tuple) and r2_left[3] == 255, "result2: left side must be opaque"
        assert r2_left[:3] == (255, 0, 0), "result2: left side must be red"
        assert isinstance(r2_right, tuple) and r2_right[3] == 0, (
            "result2: right side must be transparent"
        )


def _configure_krea(model: DocumentModel, client: MockClient):
    checkpoint = "krea2_turbo_int8_convrot.safetensors"
    client.models.checkpoints[checkpoint] = CheckpointInfo(checkpoint, Arch.krea2)
    style = _make_style(checkpoint)
    style.architecture = Arch.krea2
    style.linked_edit_style = "Krea 2 Identity Edit"
    model.style = style
    return style


@pytest.mark.parametrize("arch", [Arch.krea2, Arch.minimax_h3_image])
@pytest.mark.parametrize("editing", [False, True])
@qtapp
async def test_pose_studio_is_optional(workflows_dir: Path, arch: Arch, editing: bool):
    doc = Krita.instance().openDocument("test")
    async with _model_env(doc, workflows_dir) as (model, client):
        await asyncio.sleep(0)
        if arch is Arch.krea2:
            _configure_krea(model, client)
            if editing:
                client.models.loras = ["krea2_identity_edit_v2.safetensors"]
        else:
            checkpoint = "minimax_h3_image_pruned_int8_convrot.safetensors"
            client.models.checkpoints[checkpoint] = CheckpointInfo(checkpoint, arch)
            style = _make_style(checkpoint)
            style.architecture = arch
            model.style = style
        if editing:
            source = model.layers.create("Subject", Image.create(_DOC_EXTENT, _RED), _DOC_BOUNDS)
            model.edit_layer(source)
        model.active_regions.positive = "A character in a garden."
        model.fixed_seed = True
        model.seed = 1234
        baseline, *_ = model._prepare_workflow()
        assert baseline.kind is (WorkflowKind.refine if editing else WorkflowKind.generate)
        assert baseline.conditioning and baseline.conditioning.pose_guide is None
        expected = baseline.to_dict()

        model.pose_studio_enabled = True  # No saved scene yet.
        empty, *_ = model._prepare_workflow()
        assert empty.to_dict() == expected

        model.pose_studio_enabled = False
        model.pose_studio_state = PoseScene().save()
        disabled, *_ = model._prepare_workflow()
        assert disabled.to_dict() == expected


@qtapp
async def test_krea_edit_uses_linked_v2_and_retains_extra_loras(workflows_dir: Path):
    doc = Krita.instance().openDocument("test")
    async with _model_env(doc, workflows_dir) as (model, client):
        await asyncio.sleep(0)
        style = _configure_krea(model, client)
        style.loras = [{"name": "extra.safetensors", "strength": 0.7}]
        model.regions.positive = "Add sunglasses"
        model.set_editing(True)
        assert model.active_style is Styles.list().find("built-in/krea2-identity-edit.json")
        assert model.active_style.edit_kind == "identity"
        assert model.edit_regions.positive == "Add sunglasses"
        assert [(l.name, l.strength) for l in model._edit_loras([])] == [("extra.safetensors", 0.7)]
        general = Styles.list().find("built-in/krea2-general-edit.json")
        assert general is not None
        model.style = general
        assert model.is_editing
        assert model.active_style.edit_kind == "general"


@qtapp
async def test_edit_source_is_stable_layer_not_visible_composite(workflows_dir: Path):
    doc = Krita.instance().openDocument("test")
    async with _model_env(doc, workflows_dir) as (model, client):
        await asyncio.sleep(0)
        _configure_krea(model, client)
        bounds = Bounds(0, 0, 64, 64)
        image = Image.create(bounds.extent, fill=Qt.GlobalColor.red)
        source = model.layers.create("Subject", image, bounds)
        model.layers.create(
            "Other visible layer", Image.create(bounds.extent, fill=Qt.GlobalColor.blue), bounds
        )
        model.edit_layer(source)
        source.name = "Renamed subject"
        assert Image.compare(model._get_edit_image(bounds), image) < 0.01
        source.remove()
        with pytest.raises(Exception, match="source layer was removed"):
            model._get_edit_image(bounds)


@qtapp
async def test_layer_reference_is_named_unique_and_survives_rename(workflows_dir: Path):
    doc = Krita.instance().openDocument("test")
    async with _model_env(doc, workflows_dir) as (model, client):
        await asyncio.sleep(0)
        _configure_krea(model, client)
        model.set_editing(True)
        bounds = Bounds(0, 0, 64, 64)
        layer = model.layers.create("Face reference", Image.create(bounds.extent), bounds)
        token = model.add_layer_reference(layer)
        assert token == "@Face_reference"
        assert model.add_layer_reference(layer) == token
        assert len(model.edit_regions.control) == 1
        layer.name = "Renamed"
        assert model.edit_regions.control[0].layer_id == layer.id
        assert model.edit_regions.positive.count(token) == 1
        _, mapping = model._add_reference_layers(ConditioningInput(model.edit_regions.positive))
        assert not mapping
        second = model.layers.create("Face reference", Image.create(bounds.extent), bounds)
        assert model.add_layer_reference(second) == "@Face_reference-2"


@pytest.mark.parametrize("reference", [False, True])
@qtapp
async def test_history_image_becomes_persistent_edit_input_or_reference(
    workflows_dir: Path, reference
):
    doc = Krita.instance().openDocument("test")
    async with _model_env(doc, workflows_dir) as (model, client):
        await asyncio.sleep(0)
        _configure_krea(model, client)
        image = Image.create(_DOC_EXTENT, fill=_RED)
        job = _make_finished_job(model, [image])
        assert job.id is not None
        layer = model.history_result_to_layer(job.id, 0, reference)
        assert _layer_matches(layer, image, _DOC_BOUNDS)
        if reference:
            assert len(model.active_regions.control) == 1
            assert "@" in model.active_regions.positive
        else:
            assert model.is_editing
            assert model.edit_source_layer_id == layer.id_string


@qtapp
async def test_krea_rejects_references_which_would_be_silently_ignored(workflows_dir: Path):
    doc = Krita.instance().openDocument("test")
    async with _model_env(doc, workflows_dir) as (model, client):
        await asyncio.sleep(0)
        _configure_krea(model, client)
        model.set_editing(True)
        bounds = Bounds(0, 0, 64, 64)
        for name in ["one", "two"]:
            layer = model.layers.create(name, Image.create(bounds.extent), bounds)
            model.add_layer_reference(layer)
        with pytest.raises(Exception, match="at most two input images"):
            model._add_reference_layers(ConditioningInput(model.edit_regions.positive))


@qtapp
async def test_krea_workflow_receives_selected_pixels_edit_lora_and_extra_lora(workflows_dir: Path):
    doc = Krita.instance().openDocument("test")
    async with _model_env(doc, workflows_dir) as (model, client):
        await asyncio.sleep(0)
        style = _configure_krea(model, client)
        style.loras = [{"name": "extra.safetensors", "strength": 0.7}]
        client.models.loras = ["krea2_identity_edit_v2.safetensors", "extra.safetensors"]
        image = Image.create(_DOC_EXTENT, fill=_RED)
        source = model.layers.create("Input subject", image, _DOC_BOUNDS)
        model.layers.create("Other layer", Image.create(_DOC_EXTENT, fill=_GREEN), _DOC_BOUNDS)
        model.regions.positive = "Add sunglasses"
        model.edit_layer(source)
        input, *_ = model._prepare_workflow()
        assert input.kind is WorkflowKind.refine
        assert input.conditioning is not None and input.conditioning.edit_reference
        assert input.models is not None
        assert {l.name for l in input.models.loras} >= {
            "krea2_identity_edit_v2.safetensors",
            "extra.safetensors",
        }
        assert input.images is not None and input.images.initial_image is not None
        assert Image.compare(input.images.initial_image, image) < 0.01
