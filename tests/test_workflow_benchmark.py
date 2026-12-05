import hashlib
import itertools
import json
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any
from uuid import uuid4

import pytest
from PIL import Image as PILImage
from PyQt6.QtGui import QImage

from ai_diffusion.backend import workflow
from ai_diffusion.backend.api import (
    ConditioningInput,
    CustomWorkflowInput,
    ImageInput,
    InpaintMode,
    InpaintParams,
    SamplingInput,
    WorkflowInput,
    WorkflowKind,
)
from ai_diffusion.backend.client import ClientEvent
from ai_diffusion.backend.cloud_client import CloudClient
from ai_diffusion.backend.comfy_client import ComfyClient
from ai_diffusion.backend.comfy_workflow import ComfyWorkflow
from ai_diffusion.backend.workflow import detect_inpaint
from ai_diffusion.image import Bounds, Extent, Image, Mask
from ai_diffusion.style import Arch
from ai_diffusion.util import ensure
from scripts.benchmark_report import upscale_metrics, write_upscale_report

from . import config
from .config import image_dir, root_dir
from .workflow_common import client as client  # noqa: PLC0414
from .workflow_common import create, default_style, run_and_save

inpaint_benchmark: dict[str, tuple[InpaintMode, str, Bounds | None]] = {
    "tori": (InpaintMode.fill, "photo of tori, japanese garden", None),
    "bruges": (InpaintMode.fill, "photo of a canal in bruges, belgium", None),
    "apple-tree": (
        InpaintMode.expand,
        "children's illustration showing kids next to an apple tree with a ladder",
        Bounds(0, 416, 1024, 1024 - 416),
    ),
    "girl-cornfield": (
        InpaintMode.expand,
        "anime artwork showing a girl standing in a wheat field under a blue sky",
        Bounds(0, 0, 1200 - 400, 1272),
    ),
    "street": (InpaintMode.remove_object, "photo of a street in tokyo", None),
    "nature": (
        InpaintMode.add_object,
        "photo of a stony river bed surrounded by trees. on the right side there is a black bear",
        Bounds(420, 200, 604, 718),
    ),
    "park": (
        InpaintMode.add_object,
        "photo of a lady sitting on a bench in a park",
        Bounds(310, 370, 940, 1110),
    ),
    "superman": (
        InpaintMode.expand,
        "superman giving a speech at a congress hall filled with people",
        None,
    ),
    "woman-travel": (
        InpaintMode.fill,
        "photo of a woman in a trenchcoat at a brisk walk. she is pulling a trolley suitcase. it is spring, she is walking alongside a brick wall trimmed by a victorian style fence. tree branches can be seen reaching over the wall, with early blossom buds. the woman is seen in profile, she has long hair. her clothes are fashionable and she is wearing sunglasses.",
        Bounds(275, 400, 1024 - 275, 1280 - 400),
    ),
    "bistro-table": (InpaintMode.remove_object, "photo of an empty bistro table", None),
}


def run_inpaint_benchmark(
    qtapp, client, sdver: Arch, prompt_mode: str, scenario: str, seed: int, out_dir: Path
):
    mode, prompt, bounds = inpaint_benchmark[scenario]
    image = Image.load(image_dir / "inpaint" / f"{scenario}-image.webp")
    mask = Mask.load(image_dir / "inpaint" / f"{scenario}-mask.webp")
    if bounds:
        mask = Mask.crop(mask, bounds)
    cond = ConditioningInput(prompt if prompt_mode == "prompt" else "")
    style = default_style(client, sdver)
    cond, _, md = workflow.prepare_prompts(cond, style, 1, sdver, mode)
    params = detect_inpaint(mode, mask.bounds, sdver, cond, 1.0)
    params.blend = 30
    params.feather = min(81, max(33, int(0.1 * mask.bounds.extent.diagonal)))
    params.grow = 4 + params.feather // 2
    job = create(
        WorkflowKind.inpaint,
        client,
        style=style,
        canvas=image,
        mask=mask,
        cond=cond,
        inpaint=params,
        seed=seed,
    )
    result_name = f"benchmark_inpaint_{scenario}_{sdver.name}_{prompt_mode}_{seed}"
    run_and_save(qtapp, client, job, result_name, image, mask, output_dir=out_dir)
    return result_name, md


async def run_upscale_benchmark(
    client: ComfyClient, messages, image: Image, model: dict[str, Any], scale: int
):
    # Unique PNG metadata invalidates ComfyUI's image cache without changing any pixels.
    qimage = QImage.fromData(image.to_bytes())
    qimage.setText("benchmark-run", uuid4().hex)
    if node_type := model.get("node_type"):
        graph = ComfyWorkflow()
        canvas = graph.add("ETN_KritaCanvas", 1)
        upscaled = graph.add(node_type, 1, images=canvas, **model["node_inputs"])
        graph.send_image(upscaled)
        work = WorkflowInput(
            WorkflowKind.custom,
            images=ImageInput.from_extent(image.extent),
            sampling=SamplingInput("custom", "custom", 1, 1, seed=0),
            inpaint=InpaintParams(InpaintMode.fill, Bounds.from_extent(image.extent)),
            custom_workflow=CustomWorkflowInput(graph.root, {}),
        )
        ensure(work.images).initial_image = Image(qimage)
    else:
        node_type = "ImageUpscaleWithModel"
        work = workflow.prepare_upscale_simple(Image(qimage), model["filename"], scale)
    flow = workflow.create(work, client.models)
    upscale_node = next(n.id for n in flow if n.type == node_type)

    start = perf_counter()
    job_id = await client.enqueue(work)
    async for msg in messages:
        if msg.event is ClientEvent.disconnected:
            raise RuntimeError(
                "ComfyUI disconnected; resume the saved benchmark after restarting it"
            )
        if msg.job_id != job_id:
            continue
        if msg.event is ClientEvent.error:
            raise RuntimeError(msg.error)
        if msg.event is ClientEvent.interrupted:
            raise RuntimeError("Upscale benchmark was interrupted")
        if msg.event is ClientEvent.finished:
            elapsed = perf_counter() - start
            assert msg.images is not None and len(msg.images) == 1
            result = msg.images[0]
            break
    else:
        raise RuntimeError("Connection closed without receiving benchmark result")

    history = (await client._get(f"history/{job_id}"))[job_id]
    events = history["status"]["messages"]
    cached = [
        node for event, data in events if event == "execution_cached" for node in data["nodes"]
    ]
    assert str(upscale_node) not in cached, "Upscale node was cached; timing would be invalid"
    timestamps = {event: data["timestamp"] for event, data in events}
    server_seconds = (timestamps["execution_success"] - timestamps["execution_start"]) / 1000
    return result, {
        "wall_seconds": elapsed,
        "server_seconds": server_seconds,
        "job_id": job_id,
        "workflow": flow.root,
    }


def save_upscale_metadata(path: Path, data: dict):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=4))
    temporary.replace(path)


def test_upscale_benchmark(pytestconfig, qtapp, client):
    if not pytestconfig.getoption("--benchmark"):
        pytest.skip("Only runs with --benchmark")
    if not isinstance(client, ComfyClient):
        pytest.skip("Upscale benchmark runs local")

    manifest_path = root_dir / pytestconfig.getoption("--upscale-manifest")
    manifest = json.loads(manifest_path.read_text())
    scale, repeats = manifest["scale"], manifest["repeats"]
    multiple = manifest.get("output_multiple", scale)
    assert scale in (2, 4) and repeats >= 1 and multiple % scale == 0
    models = manifest["models"]
    for model in models:
        if node_type := model.get("node_type"):
            assert node_type in client.models.node_inputs, f"Install node pack for {node_type}"
        else:
            assert model["filename"] in client.models.upscalers, f"Download model: {model}"
            path = (
                root_dir / "scripts" / "downloads" / "models" / "upscale_models" / model["filename"]
            )
            if path.exists():
                assert hashlib.sha256(path.read_bytes()).hexdigest() == model["sha256"], path

    queue = qtapp.run(client._get("queue"))
    assert not queue["queue_running"] and not queue["queue_pending"], "Server must be idle"
    resume = pytestconfig.getoption("--upscale-resume")
    label = f"{manifest['name']}-" if manifest.get("name") else ""
    output_dir = (
        root_dir / resume
        if resume
        else config.benchmark_dir / datetime.now(UTC).strftime(f"upscale-{label}%Y%m%d-%H%M%S")
    )
    output_dir.mkdir(parents=True, exist_ok=bool(resume))
    run = {
        **manifest,
        "kind": "upscale",
        "manifest": pytestconfig.getoption("--upscale-manifest"),
        "created": datetime.now(UTC).isoformat(),
        "system": qtapp.run(client._get("system_stats")),
        "method": (
            f"{scale}x upscale, full original references cropped at right/bottom to multiples of {multiple}; "
            "Pillow bicubic antialiased downsampling; lossless PNG inputs/outputs. "
            f"One untimed warmup per image/model, then {repeats} timed runs with identical pixels "
            "and unique PNG metadata; history verifies the upscale node was not cached. "
            "Times include the simple workflow's image decoding, upscale, PNG encoding and "
            "(wall time only) client transfers; not isolated GPU kernel time. "
            f"Node-default precision/tiling, no diffusion. Metrics shave {scale} output pixels: "
            "PSNR on RGB, SSIM on full-range BT.601 luma, Gaussian 11x11 sigma=1.5, "
            "population covariance and valid windows. Report means weight images equally. "
            + manifest.get("method_notes", "")
        ),
    }
    meta = {}
    if resume:
        previous = json.loads((output_dir / "run.json").read_text())
        for key in ["models", "scale", "repeats", "output_multiple"]:
            assert previous.get(key) == run.get(key), f"Resume manifest differs: {key}"
        for key in ["comfyui_version", "pytorch_version"]:
            assert previous["system"]["system"][key] == run["system"]["system"][key]
        assert previous["system"]["devices"][0]["name"] == run["system"]["devices"][0]["name"]
        previous.setdefault("resumes", []).append({
            "created": run["created"],
            "system": run["system"],
        })
        run = previous
        meta = json.loads((output_dir / "meta.json").read_text())
    save_upscale_metadata(output_dir / "run.json", run)
    samples: list[tuple[str, dict, Image]] = []
    for path in sorted((image_dir / "upscale").iterdir()):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            continue
        if resume:
            info = dict(meta[f"benchmark_upscale_{path.stem}_lanczos"])
            for key in ["model", "name", "timings", "psnr_rgb", "ssim_y"]:
                del info[key]
            assert (output_dir / info["reference"]).exists()
            samples.append((path.stem, info, Image.load(output_dir / info["input"])))
            continue
        with PILImage.open(path) as original:
            reference = original.convert("RGB")
        width, height = reference.size
        reference = reference.crop((
            0,
            0,
            width // multiple * multiple,
            height // multiple * multiple,
        ))
        reference.save(output_dir / f"{path.stem}_reference.png")
        low_res = reference.resize(
            (reference.width // scale, reference.height // scale), PILImage.Resampling.BICUBIC
        )
        low_res.save(output_dir / f"{path.stem}_input.png")
        lanczos = low_res.resize(reference.size, PILImage.Resampling.LANCZOS)
        result_name = f"benchmark_upscale_{path.stem}_lanczos"
        lanczos.save(output_dir / f"{result_name}_local.png")
        info = {
            "kind": "upscale",
            "scenario": path.stem,
            "category": path.stem.split("-")[0],
            "image": path.name,
            "reference": f"{path.stem}_reference.png",
            "input": f"{path.stem}_input.png",
            "input_size": list(low_res.size),
            "reference_size": list(reference.size),
            "original_size": [width, height],
            "scale": scale,
        }
        meta[result_name] = {
            **info,
            "model": "lanczos",
            "name": "Lanczos (interpolation)",
            "timings": [],
            **upscale_metrics(reference, lanczos, border=scale),
        }
        samples.append((path.stem, info, Image.load(output_dir / info["input"])))
    assert samples, "No benchmark images found"
    save_upscale_metadata(output_dir / "meta.json", meta)
    print(f"\nUpscale benchmark: {output_dir}", flush=True)

    messages = client.listen()
    qtapp.run(anext(messages))
    for model in models:
        for scenario, info, image in samples:
            result_name = f"benchmark_upscale_{scenario}_{model['id']}"
            if result_name in meta:
                assert len(meta[result_name]["timings"]) == repeats
                assert (output_dir / f"{result_name}_local.png").exists()
                print(f"- {model['id']} | {scenario} (already complete)", flush=True)
                continue
            print(f"- {model['id']} | {scenario}", flush=True)
            result, warmup = qtapp.run(run_upscale_benchmark(client, messages, image, model, scale))
            timings = []
            for _ in range(repeats):
                result, timing = qtapp.run(
                    run_upscale_benchmark(client, messages, image, model, scale)
                )
                assert result.extent == Extent(*info["reference_size"])
                timings.append(timing)
            result.save(output_dir / f"{result_name}_local.png")
            with PILImage.open(output_dir / info["reference"]) as reference:
                metrics = upscale_metrics(reference, result.to_pil(), border=scale)
            meta[result_name] = {
                **info,
                "model": model["id"],
                "name": model["name"],
                "backend": model,
                "warmup": warmup,
                "timings": timings,
                **metrics,
            }
            save_upscale_metadata(output_dir / "meta.json", meta)
            print(
                f"  {median(t['wall_seconds'] for t in timings):.3f}s | "
                f"{metrics['psnr_rgb']:.2f} dB | SSIM {metrics['ssim_y']:.4f}",
                flush=True,
            )
    qtapp.run(messages.aclose())
    write_upscale_report(output_dir)


def test_inpaint_benchmark(pytestconfig, qtapp, client):
    if not pytestconfig.getoption("--benchmark"):
        pytest.skip("Only runs with --benchmark")
    if isinstance(client, CloudClient):
        pytest.skip("Inpaint benchmark runs local")
    print()

    output_dir = config.benchmark_dir / datetime.now(UTC).strftime("%Y%m%d-%H%M")
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [4213, 897281]
    prompt_modes = ["prompt", "noprompt"]
    scenarios = inpaint_benchmark.keys()
    sdvers = [Arch.sdxl, Arch.zimage, Arch.flux2_4b]
    runs = itertools.product(sdvers, scenarios, prompt_modes, seeds)
    meta = {}

    for sdver, scenario, prompt_mode, seed in runs:
        mode, prompt, bounds = inpaint_benchmark[scenario]
        prompt_required = mode in [InpaintMode.add_object, InpaintMode.replace_background]
        if prompt_required and prompt_mode == "noprompt":
            continue

        print("-", scenario, "|", sdver.name, "|", prompt_mode, "|", seed)
        result_name, md = run_inpaint_benchmark(
            qtapp, client, sdver, prompt_mode, scenario, seed, output_dir
        )
        meta[result_name] = {
            "arch": sdver.name,
            "user_prompt": prompt if prompt_mode == "prompt" else "",
            "full_prompt": md["prompt_final"],
            "scenario": scenario,
            "image": f"{scenario}-image.webp",
            "mask": f"{scenario}-mask.webp",
            "seed": seed,
            "mode": mode.name,
            "bounds": [bounds.x, bounds.y, bounds.width, bounds.height] if bounds else None,
        }
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=4))
