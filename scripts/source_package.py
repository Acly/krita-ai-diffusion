from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root_files = {
    "LICENSE",
    "README.md",
    "AGENTS.md",
    "CONTRIBUTING.md",
    "BUILD-REPORT.md",
    "SECURITY-UPDATE.md",
    "THIRD-PARTY-NOTICES.md",
    "RELEASE-NOTES.md",
    "requirements.txt",
    "pyproject.toml",
    "ai_diffusion.desktop",
    "install.py",
    ".gitignore",
    ".gitattributes",
    ".gitmodules",
}
source_folders = {"ai_diffusion", "scripts", "tests", "custom_workflows", "branding", "media"}
generated_folders = {"__pycache__", "debugpy", "node_modules"}
local_output_folders = {
    ("scripts", "downloads"),
    ("scripts", "docker", "ComfyUI"),
    ("scripts", "docker", "krita-ai-diffusion"),
    ("tests", "benchmark"),
    ("tests", "images", "inpaint"),
    ("tests", "results"),
    ("tests", "server"),
}
local_suffixes = {
    ".7z",
    ".bak",
    ".ckpt",
    ".gguf",
    ".log",
    ".pyc",
    ".pyo",
    ".safetensors",
    ".sha256",
    ".swp",
    ".tmp",
    ".whl",
    ".zip",
}


def allowed(path: Path):
    if len(path.parts) == 1:
        return path.name in root_files
    if path.as_posix() in {
        "docs/MINIMAX-H3-IMAGE.md",
        "docs/make-povs-experiment.md",
        "docs/screenshots/make-povs.webp",
        "docs/screenshots/wangp-video-prompt.png",
    }:
        return True
    if path.parts[0] not in source_folders:
        return False
    if any(part.startswith(".") or part in generated_folders for part in path.parts):
        return False
    if any(path.parts[: len(folder)] == folder for folder in local_output_folders):
        return False
    return path.suffix.lower() not in local_suffixes and not path.name.endswith("~")


def git_files(root: Path):
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    return (Path(p.decode("utf-8")) for p in result.stdout.split(b"\0") if p)


def collect_files(root: Path):
    root = root.resolve()
    candidates: set[Path] = set()
    if (root / ".git").exists():
        candidates.update(git_files(root))
        websockets = Path("ai_diffusion/websockets")
        if (root / websockets / ".git").exists():
            candidates.update(websockets / path for path in git_files(root / websockets))
    elif (root / "SOURCE-MANIFEST.json").exists():
        manifest = json.loads((root / "SOURCE-MANIFEST.json").read_text(encoding="utf-8"))
        candidates.update(Path(name) for name in manifest["files"])
    else:
        candidates.update(p.relative_to(root) for p in root.rglob("*") if p.is_file())
    return sorted(
        path.as_posix()
        for path in candidates
        if allowed(path) and (root / path).is_file() and (root / path).resolve() == root / path
    )


def build_source(root: Path, version: str, output_dir: Path | None = None):
    output_dir = output_dir or root / "builds" / version
    output_dir.mkdir(parents=True, exist_ok=True)
    files = collect_files(root)
    manifest = {
        "format": "krita-ai-diffusion-source-v1",
        "version": version,
        "modified_date": datetime.now(timezone.utc).date().isoformat(),
        "snapshot": "Exact working-copy sources; file hashes are authoritative, including uncommitted changes.",
        "provenance": {
            "Acly/krita-ai-diffusion": "0217cd2197fcadbd70d7e63af25e29cc21cb7c8b",
            "FatGuy84/krita-ai-reloaded": "08082efef6f2d4a90a80c32a90895a8c0e3f913d",
            "python-websockets/websockets": "624a36cc9c1ea1369971387d7bb23533b2797350",
        },
        "files": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files},
    }
    manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    (output_dir / "SOURCE-MANIFEST.json").write_bytes(manifest_text.encode("utf-8"))
    prefix = f"krita_ai_diffusion-{version}-source"
    destination = output_dir / f"{prefix}.zip"
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(root / name, f"{prefix}/{name}")
        archive.writestr(f"{prefix}/SOURCE-MANIFEST.json", manifest_text)
    return destination


def write_checksums(output_dir: Path, version: str, artifacts: list[Path]):
    content = "".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in artifacts
    )
    destination = output_dir / f"SHA256SUMS-{version}.txt"
    destination.write_text(content, encoding="utf-8")
    return destination
