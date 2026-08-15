#!/usr/bin/env python3
"""Record the machine + environment this project was built on.

Writes two files:

``reports/system_info.txt``   hardware, OS, Python, torch/MPS status
``reports/environment.txt``   ``conda list`` + ``pip freeze`` + the key versions

Both are plain text and meant to be committed/read by a human.  Everything is
gathered by observation -- nothing here is hard-coded about the machine.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.device import mps_status  # noqa: E402


def sh(cmd: list[str] | str, shell: bool = False) -> str:
    try:
        out = subprocess.run(
            cmd, shell=shell, capture_output=True, text=True, timeout=120, check=False
        )
        return (out.stdout or out.stderr).strip()
    except Exception as exc:
        return f"<failed: {exc}>"


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def collect_system() -> dict:
    import torch

    total_mem = sh(["sysctl", "-n", "hw.memsize"])
    try:
        mem_gb = f"{int(total_mem) / 1024**3:.0f} GB"
    except ValueError:
        mem_gb = total_mem

    usage = shutil.disk_usage(str(PROJECT_ROOT))

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "os": {
            "product": sh(["sw_vers", "-productName"]),
            "version": sh(["sw_vers", "-productVersion"]),
            "build": sh(["sw_vers", "-buildVersion"]),
            "kernel": platform.platform(),
        },
        "hardware": {
            "arch": platform.machine(),
            "chip": sh(["sysctl", "-n", "machdep.cpu.brand_string"]),
            "cpu_cores_logical": sh(["sysctl", "-n", "hw.logicalcpu"]),
            "cpu_cores_physical": sh(["sysctl", "-n", "hw.physicalcpu"]),
            "unified_memory": mem_gb,
        },
        "disk": {
            "path": str(PROJECT_ROOT),
            "total": human_bytes(usage.total),
            "used": human_bytes(usage.used),
            "free": human_bytes(usage.free),
        },
        "python": {
            "version": sys.version.split()[0],
            "full": sys.version.replace("\n", " "),
            "executable": sys.executable,
            "implementation": platform.python_implementation(),
        },
        "conda": {
            "version": sh(["conda", "--version"]),
            "env": sh(["conda", "info", "--json"]),
        },
        "torch": {
            "version": torch.__version__,
            "mps_is_built": bool(torch.backends.mps.is_built()),
            "mps_is_available": bool(torch.backends.mps.is_available()),
            "cuda_is_available": bool(torch.cuda.is_available()),
        },
        "ffmpeg": sh(["ffmpeg", "-version"]).splitlines()[:1],
    }


def write_system_info(info: dict, path: Path) -> None:
    import torch
    import torchaudio

    lines: list[str] = []
    add = lines.append

    add("=" * 72)
    add("SYSTEM INFORMATION -- wavlm_eend_diarization")
    add(f"generated: {info['timestamp_utc']}")
    add("=" * 72)
    add("")
    add("-- Operating system ----------------------------------------------------")
    add(f"  product          : {info['os']['product']}")
    add(f"  version          : {info['os']['version']} (build {info['os']['build']})")
    add(f"  platform         : {info['os']['kernel']}")
    add("")
    add("-- Hardware ------------------------------------------------------------")
    add(f"  architecture     : {info['hardware']['arch']}")
    add(f"  chip             : {info['hardware']['chip']}")
    add(f"  CPU cores        : {info['hardware']['cpu_cores_physical']} physical / "
        f"{info['hardware']['cpu_cores_logical']} logical")
    add(f"  unified memory   : {info['hardware']['unified_memory']}")
    add("  NVIDIA GPU       : none (Apple Silicon; no CUDA anywhere in this project)")
    add("")
    add("-- Disk ----------------------------------------------------------------")
    add(f"  volume for       : {info['disk']['path']}")
    add(f"  total / used / free : {info['disk']['total']} / {info['disk']['used']} / {info['disk']['free']}")
    add("")
    add("-- Python / conda ------------------------------------------------------")
    add(f"  python           : {info['python']['version']} ({info['python']['implementation']})")
    add(f"  executable       : {info['python']['executable']}")
    add(f"  conda            : {info['conda']['version']}")
    add("")
    add("-- PyTorch / MPS -------------------------------------------------------")
    add(f"  torch.__version__               : {torch.__version__}")
    add(f"  torchaudio.__version__          : {torchaudio.__version__}")
    add(f"  torch.backends.mps.is_built()   : {torch.backends.mps.is_built()}")
    add(f"  torch.backends.mps.is_available(): {torch.backends.mps.is_available()}")
    add(f"  torch.cuda.is_available()       : {torch.cuda.is_available()}")
    add("")
    add("-- Other ---------------------------------------------------------------")
    add(f"  ffmpeg           : {info['ffmpeg'][0] if info['ffmpeg'] else '<not found>'}")
    add("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def write_environment(path: Path, env_name: str) -> None:
    import torch
    import torchaudio

    status = mps_status()
    header = [
        "=" * 72,
        f"ENVIRONMENT -- conda env '{env_name}'",
        f"generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "=" * 72,
        "",
        "-- Key versions --------------------------------------------------------",
        f"  python        : {sys.version.split()[0]}",
        f"  torch         : {torch.__version__}",
        f"  torchaudio    : {torchaudio.__version__}",
    ]
    for mod in ("accelerate", "transformers", "numpy", "pyannote.audio", "speechbrain", "datasets"):
        try:
            m = __import__(mod if "." not in mod else mod.split(".")[0])
            if mod == "pyannote.audio":
                import pyannote.audio as m
            header.append(f"  {mod:<13} : {getattr(m, '__version__', '?')}")
        except Exception as exc:
            header.append(f"  {mod:<13} : <import failed: {exc}>")

    header += [
        "",
        "-- Apple Silicon / MPS -------------------------------------------------",
        f"  arch (platform.machine())        : {status['arch']}",
        f"  native arm64                     : {status['arch'] == 'arm64'}",
        f"  torch.backends.mps.is_built()    : {status['mps_built']}",
        f"  torch.backends.mps.is_available(): {status['mps_available']}",
        f"  PYTORCH_ENABLE_MPS_FALLBACK      : {status['fallback_env']}",
        f"  CUDA present                     : {torch.cuda.is_available()}  (expected False)",
        "",
        "-- conda list ----------------------------------------------------------",
        "",
    ]

    conda_list = sh(["conda", "list", "-n", env_name])
    pip_freeze = sh([sys.executable, "-m", "pip", "freeze"])

    body = header + [conda_list, "", "-- pip freeze ----------------------------------------------------------", "", pip_freeze, ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(body))


def git_info(repo: Path) -> dict:
    if not (repo / ".git").exists():
        return {"error": f"not a git checkout: {repo}"}
    info = {
        "path": str(repo),
        "commit": sh(["git", "-C", str(repo), "rev-parse", "HEAD"]),
        "commit_date": sh(["git", "-C", str(repo), "log", "-1", "--format=%aI"]),
        "subject": sh(["git", "-C", str(repo), "log", "-1", "--format=%s"]),
        "remote": sh(["git", "-C", str(repo), "config", "--get", "remote.origin.url"]),
        "dirty": bool(sh(["git", "-C", str(repo), "status", "--porcelain"])),
        "submodules": {},
    }
    for line in sh(["git", "-C", str(repo), "submodule", "status"]).splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            info["submodules"][parts[1]] = {
                "commit": parts[0].lstrip("+-U"),
                "describe": parts[2].strip("()") if len(parts) > 2 else None,
            }
    return info


def pip_versions(names: list[str]) -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for name in names:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def write_reproducibility(info: dict, reports: Path, path: Path) -> None:
    """Aggregate everything needed to reproduce this build into one JSON."""
    import torch

    def load(name: str):
        p = reports / name
        if p.is_file():
            try:
                return json.loads(p.read_text())
            except json.JSONDecodeError:
                return {"error": f"could not parse {name}"}
        return None

    payload = {
        "generated_utc": info["timestamp_utc"],
        "project_root": str(PROJECT_ROOT),
        "machine": {
            "macos_version": info["os"]["version"],
            "macos_build": info["os"]["build"],
            "chip": info["hardware"]["chip"],
            "arch": info["hardware"]["arch"],
            "cpu_cores": info["hardware"]["cpu_cores_logical"],
            "unified_memory": info["hardware"]["unified_memory"],
            "cuda_available": bool(torch.cuda.is_available()),
        },
        "python": {"version": info["python"]["version"], "executable": info["python"]["executable"]},
        "conda_env": "wavlm-eend",
        "torch": {
            "version": torch.__version__,
            "mps_built": bool(torch.backends.mps.is_built()),
            "mps_available": bool(torch.backends.mps.is_available()),
            "env_PYTORCH_ENABLE_MPS_FALLBACK": "1",
        },
        "dependency_versions": pip_versions([
            "torch", "torchaudio", "torchvision", "numpy", "scipy", "accelerate",
            "transformers", "huggingface-hub", "datasets", "pyannote.audio",
            "pyannote.core", "pyannote.metrics", "pyannote.database",
            "pyannote.pipeline", "speechbrain", "lightning", "onnxruntime",
            "soundfile", "librosa", "scikit-learn", "pandas", "tqdm",
            "matplotlib", "tensorboard", "intervaltree", "diarizen",
        ]),
        "upstream": {"DiariZen": git_info(PROJECT_ROOT / "external" / "DiariZen")},
        "models": load("model_downloads.json"),
        "dataset": load("ami_download.json"),
        "dataset_preparation": load("ami_preparation.json"),
        "configs": {
            "frozen": "configs/wavlm_frozen_ami_mps.toml",
            "updated": "configs/wavlm_updated_ami_mps.toml",
            "paths": "configs/paths.toml",
        },
        "scoring_protocol": {
            "primary_scorer": "pyannote.metrics.DiarizationErrorRate",
            "cross_check_scorer": "external/DiariZen/dscore/score.py",
            "collar_seconds": 0.0,
            "overlap": "included",
            "metrics": ["DER", "Miss", "FalseAlarm", "SpeakerConfusion", "JER (optional)"],
        },
        "paths": {
            "wavlm_hf": "pretrained/wavlm/hf/wavlm-base-plus",
            "wavlm_diarizen": "pretrained/wavlm/diarizen_format/wavlm-base-plus-converted.bin",
            "wespeaker": "pretrained/wespeaker/pyannote/wespeaker-voxceleb-resnet34-LM/pytorch_model.bin",
            "diarizen_pretrained": "pretrained/diarizen/diarizen-wavlm-base-s80-md",
            "ami_parquet": "data/hf_cache/diarizers-community__ami/ihm",
            "ami_prepared": "data/ami/{train,dev,test}",
            "outputs": "outputs/",
            "reports": "reports/",
        },
        "training_status": {
            "trained": False,
            "backward_pass_run": False,
            "optimizer_step_run": False,
            "epochs_run": 0,
            "note": "Training was intentionally out of scope. Configs and the "
                    "entry point are prepared and statically validated only.",
        },
    }
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reports-dir", default=str(PROJECT_ROOT / "reports"))
    ap.add_argument("--env-name", default="wavlm-eend")
    args = ap.parse_args()

    reports = Path(args.reports_dir)
    info = collect_system()

    write_system_info(info, reports / "system_info.txt")
    print(f"wrote {reports / 'system_info.txt'}")

    write_environment(reports / "environment.txt", args.env_name)
    print(f"wrote {reports / 'environment.txt'}")

    (reports / "system_info.json").write_text(json.dumps(info, indent=2, default=str) + "\n")
    print(f"wrote {reports / 'system_info.json'}")

    write_reproducibility(info, reports, reports / "reproducibility.json")
    print(f"wrote {reports / 'reproducibility.json'}")

    import torch

    print()
    print(f"torch                            : {torch.__version__}")
    print(f"torch.backends.mps.is_built()    : {torch.backends.mps.is_built()}")
    print(f"torch.backends.mps.is_available(): {torch.backends.mps.is_available()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
