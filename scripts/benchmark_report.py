"""Generate benchmark reports.

Upscale: python scripts/benchmark_report.py tests/benchmark/upscale-<timestamp>
Run with: pytest tests/test_workflow_benchmark.py -k upscale_benchmark --benchmark -s
Checkpoint URLs and hashes are in scripts/upscale_benchmark.json.
"""

import html
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import TypedDict

import numpy as np
from PIL import Image

prefixes = [
    "benchmark_inpaint_apple-tree",
    "benchmark_inpaint_bruges",
    "benchmark_inpaint_girl-cornfield",
    "benchmark_inpaint_jungle",
    "benchmark_inpaint_nature",
    "benchmark_inpaint_park",
    "benchmark_inpaint_street",
    "benchmark_inpaint_superman",
    "benchmark_inpaint_tori",
]

names = [
    "Apple tree - illustration - outpaint",
    "Canal - photo - inpaint",
    "Cornfield - anime - outpaint",
    "Jungle - painting - inpaint",
    "Nature - photo - inpaint",
    "Park - photo - inpaint",
    "Street - photo - inpaint",
    "Superman - illustration - inpaint",
    "Torii - photo - inpaint",
]

suffixes = [
    "_sdxl_noprompt_4213_local.png",
    "_sdxl_noprompt_897281_local.png",
    "_sdxl_prompt_4213_local.png",
    "_sdxl_prompt_897281_local.png",
]


def _gaussian_valid(array: np.ndarray):
    weights = np.exp(-(np.arange(-5, 6, dtype=np.float64) ** 2) / (2 * 1.5**2))
    weights /= weights.sum()
    height, width = array.shape
    vertical = np.zeros((height - 10, width))
    for i, weight in enumerate(weights):
        vertical += weight * array[i : height - 10 + i]
    result = np.zeros((height - 10, width - 10))
    for i, weight in enumerate(weights):
        result += weight * vertical[:, i : width - 10 + i]
    return result


def upscale_metrics(reference: Image.Image, result: Image.Image, border=4):
    assert reference.size == result.size, (reference.size, result.size)
    bounds = (border, border, reference.width - border, reference.height - border)
    a = np.asarray(reference.convert("RGB").crop(bounds))
    b = np.asarray(result.convert("RGB").crop(bounds))
    height, width = a.shape[:2]
    assert height >= 11 and width >= 11, "Images are too small for SSIM"
    squared_error = 0.0
    for row in range(0, height, 256):
        diff = a[row : row + 256].astype(np.float64) - b[row : row + 256]
        squared_error += float(np.sum(diff**2))
    mse = squared_error / a.size
    psnr = 10 * math.log10(255**2 / mse) if mse else math.inf

    ssim_sum = 0.0
    for row in range(0, height - 10, 256):
        stop = min(row + 256, height - 10) + 10
        x = a[row:stop] @ np.array([0.299, 0.587, 0.114])
        y = b[row:stop] @ np.array([0.299, 0.587, 0.114])
        ux, uy = _gaussian_valid(x), _gaussian_valid(y)
        vx = _gaussian_valid(x * x) - ux * ux
        vy = _gaussian_valid(y * y) - uy * uy
        covariance = _gaussian_valid(x * y) - ux * uy
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        score = ((2 * ux * uy + c1) * (2 * covariance + c2)) / (
            (ux * ux + uy * uy + c1) * (vx + vy + c2)
        )
        ssim_sum += float(score.sum())
    return {"psnr_rgb": psnr, "ssim_y": ssim_sum / ((height - 10) * (width - 10))}


class UpscaleSummary(TypedDict):
    model: str
    name: str
    count: int
    psnr_rgb: float
    ssim_y: float
    wall_seconds: float | None
    server_seconds: float | None


def upscale_summary(meta: dict):
    groups = defaultdict(list)
    for item in meta.values():
        groups[item["model"]].append(item)
    rows: list[UpscaleSummary] = []
    for model, items in groups.items():
        wall = [median(t["wall_seconds"] for t in i["timings"]) for i in items if i["timings"]]
        server = [median(t["server_seconds"] for t in i["timings"]) for i in items if i["timings"]]
        rows.append({
            "model": model,
            "name": items[0]["name"],
            "count": len(items),
            "psnr_rgb": mean(i["psnr_rgb"] for i in items),
            "ssim_y": mean(i["ssim_y"] for i in items),
            "wall_seconds": mean(wall) if wall else None,
            "server_seconds": mean(server) if server else None,
        })
    return sorted(rows, key=lambda r: -r["psnr_rgb"])


def _summary_markdown(rows):
    lines = [
        "| Model | Images | Mean PSNR RGB (dB) | Mean SSIM Y | Wall s/image | Server s/image |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        wall = f"{row['wall_seconds']:.3f}" if row["wall_seconds"] is not None else "—"
        server = f"{row['server_seconds']:.3f}" if row["server_seconds"] is not None else "—"
        lines.append(
            f"| {row['name']} | {row['count']} | {row['psnr_rgb']:.2f} | "
            f"{row['ssim_y']:.4f} | {wall} | {server} |"
        )
    return "\n".join(lines)


def write_upscale_report(folder: Path):
    run = json.loads((folder / "run.json").read_text())
    meta = json.loads((folder / "meta.json").read_text())
    rows = upscale_summary(meta)
    (folder / "summary.json").write_text(json.dumps(rows, indent=4))
    system = run["system"]["system"]
    gpu = run["system"]["devices"][0]["name"]
    lines = [
        "# Upscale benchmark",
        "",
        f"{run['created']} — {gpu}",
        f"ComfyUI {system['comfyui_version']}, PyTorch {system['pytorch_version']}",
        "",
        run["method"],
        "",
        "## Overall",
        "",
        _summary_markdown(rows),
        "",
        (
            "Fidelity metrics do not measure perceptual sharpness or invented detail. "
            "Lanczos is a local interpolation baseline and is not timed through ComfyUI. "
            "JPEG/WebP source artifacts remain in the references; this is not a pristine SR dataset."
        ),
    ]
    if resumes := run.get("resumes"):
        lines.extend((
            "",
            "Run resumed after interruption at " + ", ".join(r["created"] for r in resumes) + ". "
            "Completed image/model results were preserved; incomplete cases were rerun with a fresh warmup.",
        ))
    for category in sorted({i["category"] for i in meta.values()}):
        subset = {k: v for k, v in meta.items() if v["category"] == category}
        lines.extend(("", f"## {category.title()}", "", _summary_markdown(upscale_summary(subset))))
    manifest = run.get("manifest", "scripts/upscale_benchmark.json")
    lines.extend((
        "",
        "## Reproduce",
        "",
        (
            f"Activate `.venv`, download the checkpoints listed in `{manifest}` "
            "into a ComfyUI `upscale_models` search path, install any node packs listed below, "
            "and start ComfyUI on localhost:8188. The manifest specifies settings and timed repeats."
        ),
        "",
        "```sh",
        f"pytest tests/test_workflow_benchmark.py -k upscale_benchmark --benchmark -s --upscale-manifest {manifest}",
        "# Continue this folder after an interrupted run:",
        f"pytest tests/test_workflow_benchmark.py -k upscale_benchmark --benchmark -s --upscale-manifest {manifest} --upscale-resume {folder.as_posix()}",
        f"python scripts/benchmark_report.py {folder.as_posix()}",
        "# The existing HTML entrypoint also accepts one or more upscale result folders:",
        f"python scripts/benchmark_html.py {folder.as_posix()} -o comparison.html",
        "```",
        "",
        "## Models and settings",
        "",
    ))
    for model in run["models"]:
        lines.append(f"### {model['name']}")
        if node_type := model.get("node_type"):
            lines.extend((
                f"- Node: `{node_type}`",
                f"- Inputs: `{json.dumps(model['node_inputs'])}`",
                f"- Mode: {model['training']}",
            ))
        else:
            lines.extend((
                f"- File: `{model['filename']}`",
                f"- SHA256: `{model['sha256']}`",
                f"- Training: {model['training']}",
            ))
        lines.append(f"- Source: {model['source']}")
        for key in ["source_revision", "runtime"]:
            if value := model.get(key):
                lines.append(f"- {key}: `{value}`")
        if url := model.get("url"):
            lines.append(f"- Download: {url}")
    (folder / "results.md").write_text("\n".join(lines) + "\n")
    generate_upscale_html([folder], folder / "results.html")
    print(f"Reports: {folder / 'results.md'} and {folder / 'results.html'}", flush=True)


def generate_upscale_html(benchmark_dirs: list[Path], output_path: Path | None = None):
    output_path = output_path or benchmark_dirs[0] / "results.html"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns = {}
    scenarios = {}
    summaries = []
    methods = []
    for index, folder in enumerate(benchmark_dirs):
        run = json.loads((folder / "run.json").read_text())
        meta = json.loads((folder / "meta.json").read_text())
        methods.append(run["method"])
        summary = upscale_summary(meta)
        summaries.append(
            f"<h2>{html.escape(folder.name)}</h2><table><tr>"
            "<th>Model</th><th>Images</th><th>PSNR RGB</th><th>SSIM Y</th>"
            "<th>Wall s/img</th><th>Server s/img</th></tr>"
        )
        for row in summary:
            wall = f"{row['wall_seconds']:.3f}" if row["wall_seconds"] is not None else "—"
            server = f"{row['server_seconds']:.3f}" if row["server_seconds"] is not None else "—"
            summaries.append(
                f"<tr><td>{html.escape(row['name'])}</td><td>{row['count']}</td>"
                f"<td>{row['psnr_rgb']:.2f}</td><td>{row['ssim_y']:.4f}</td>"
                f"<td>{wall}</td><td>{server}</td></tr>"
            )
        summaries.append("</table>")
        for key, item in meta.items():
            model = f"{index}-{item['model']}"
            columns[model] = f"{folder.name}: {item['name']}"
            relative = Path(os.path.relpath(folder.resolve(), output_path.parent.resolve()))
            scenario = scenarios.setdefault(
                item["scenario"],
                {
                    "reference": (relative / item["reference"]).as_posix(),
                    "input": (relative / item["input"]).as_posix(),
                    "width": item["reference_size"][0],
                    "height": item["reference_size"][1],
                    "input_size": item["input_size"],
                    "results": {},
                },
            )
            assert [scenario["width"], scenario["height"]] == item["reference_size"]
            timings = item["timings"]
            timing = f" · {median(t['wall_seconds'] for t in timings):.3f} s" if timings else ""
            scenario["results"][model] = {
                "path": (relative / f"{key}_local.png").as_posix(),
                "metrics": f"{item['psnr_rgb']:.2f} dB · SSIM {item['ssim_y']:.4f}{timing}",
            }
    options = "".join(
        f'<option value="{key}">{html.escape(value)}</option>' for key, value in columns.items()
    )
    sections = []
    for name, info in sorted(scenarios.items()):
        sections.append(
            f'<section data-scenario="{html.escape(name, quote=True)}"><h2>{html.escape(name)}</h2>'
            f"<p>{info['input_size'][0]}×{info['input_size'][1]} → "
            f"{info['width']}×{info['height']}. "
            f'<a href="{html.escape(info["input"], quote=True)}">Input PNG</a>. '
            "Lossless previews; detail windows are 1:1 pixels.</p>"
            f'<label>Crop X <input class="x" type="range" min="0" max="1" step="0.01" value="0.5"></label> '
            f'<label>Crop Y <input class="y" type="range" min="0" max="1" step="0.01" value="0.5"></label>'
            '<div class="comparison">'
        )
        for role in ["reference", "left", "right"]:
            sections.append(
                f'<article data-role="{role}"><h3></h3><p class="metrics"></p>'
                '<a target="_blank"><img class="overview" loading="lazy"></a>'
                '<div class="detail"><img loading="lazy"></div></article>'
            )
        sections.append("</div></section>")
    data = json.dumps(scenarios).replace("<", "\\u003c")
    labels = json.dumps(columns).replace("<", "\\u003c")
    content = """<!doctype html>
<html lang="en"><meta charset="utf-8"><title>Upscale benchmark</title>
<style>
body {font:15px system-ui; margin:24px; background:#17191d; color:#e6e6e6}
table {border-collapse:collapse} td,th {padding:7px 16px; border:1px solid #555; text-align:right}
td:first-child,th:first-child {text-align:left} section {border-top:1px solid #555; margin-top:32px}
.controls {position:sticky; top:0; background:#17191d; padding:16px 0; z-index:1}
select {max-width:43vw; padding:8px} .comparison {display:flex; gap:20px; overflow-x:auto}
article {flex:1; min-width:320px} .overview {width:100%; height:280px; object-fit:contain}
.detail {position:relative; width:320px; height:320px; overflow:hidden; background:#333}
.detail img {position:absolute; max-width:none} h3 {min-height:48px} p {max-width:1200px}
</style><h1>Upscale benchmark</h1>
""" + "".join(f"<p>{html.escape(m)}</p>" for m in dict.fromkeys(methods))
    content += "".join(summaries)
    content += (
        '<div class="controls">Left <select id="left">' + options + "</select> "
        'Right <select id="right">' + options + "</select></div>" + "".join(sections)
    )
    content += "<script>\nconst scenarios = " + data + ";\nconst labels = " + labels + ";\n"
    content += """
const left = document.getElementById('left'), right = document.getElementById('right');
const keys = Object.keys(labels);
left.value = keys.find(k => k.endsWith('-omnisr')) || keys[0];
right.value = keys.find(k => k.endsWith('-vsr-highbitrate-ultra')) ||
    keys.find(k => k.endsWith('-plksr')) || keys.find(k => k !== left.value) || keys[0];
function update(section) {
    const info = scenarios[section.dataset.scenario];
    const x = Math.round(Math.max(0, info.width - 320) * section.querySelector('.x').value);
    const y = Math.round(Math.max(0, info.height - 320) * section.querySelector('.y').value);
    for (const article of section.querySelectorAll('article')) {
        const role = article.dataset.role;
        const key = role === 'left' ? left.value : right.value;
        const result = role === 'reference' ? {path:info.reference, metrics:'Reference'} : info.results[key];
        article.querySelector('h3').textContent = role === 'reference' ? 'Reference' : labels[key];
        article.querySelector('.metrics').textContent = result ? result.metrics : 'Not available';
        article.querySelector('a').href = result ? result.path : '#';
        for (const img of article.querySelectorAll('img')) {
            img.hidden = !result;
            if (result && img.getAttribute('src') !== result.path) img.src = result.path;
        }
        const detail = article.querySelector('.detail img');
        detail.style.left = -x + 'px'; detail.style.top = -y + 'px';
    }
}
function updateAll() { document.querySelectorAll('section').forEach(update); }
left.addEventListener('change', updateAll); right.addEventListener('change', updateAll);
for (const section of document.querySelectorAll('section')) {
    section.querySelectorAll('input').forEach(i => i.addEventListener('input', () => update(section)));
}
updateAll();
</script></html>
"""
    output_path.write_text(content)
    return content


def main(folder):
    path = Path(folder)
    if (path / "run.json").exists():
        write_upscale_report(path)
        return
    out = path / "compressed"
    out.mkdir(exist_ok=True)
    for prefix in prefixes:
        images = []
        for suffix in suffixes:
            p = path / (prefix + suffix)
            if p.exists():
                img = Image.open(p)
                img = img.resize((480, img.height * 480 // img.width), Image.Resampling.LANCZOS)
                images.append(img)
        strip = Image.new("RGB", (480 * len(images), images[0].height))
        for i, img in enumerate(images):
            strip.paste(img, (480 * i, 0))
        strip.save(out / (prefix + ".jpg"), "JPEG", quality=90)

    with open(path / "results.md", "w", encoding="utf-8") as f:
        f.write("# Results\n")
        for name, prefix in zip(names, prefixes):
            f.write(f"\n## {name}\n")
            f.write(f"![{name}](compressed/{prefix}_input.jpg)\n\n")
            f.write("Results\n")
            f.write(f"![{name}](compressed/{prefix}.jpg)\n")

            img = Image.open(prefix.replace("benchmark_inpaint_", "") + ".png")
            img = img.resize((320, img.height * 320 // img.width), Image.Resampling.LANCZOS)
            img.save(out / (prefix + "_input.jpg"), "JPEG", quality=90)


if __name__ == "__main__":
    main(sys.argv[1])
