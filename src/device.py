"""Device selection for Apple Silicon (MPS) with CPU fallback.

This project targets an Apple Silicon Mac: there is no CUDA anywhere.  Every
module that needs a device asks for one here instead of hard-coding
``.cuda()`` / ``cuda:0``.

Preference order is MPS -> CPU.  ``cuda`` is still recognised so that upstream
DiariZen code paths keep working unchanged if this ever runs on an NVIDIA box,
but it is never selected automatically on this machine.
"""

from __future__ import annotations

import os
import platform
from typing import Optional

import torch


# DiariZen / pyannote touch a handful of ops that have no MPS kernel yet
# (see reports/mps_modifications.md).  Letting them silently fall back to CPU
# is the documented, math-preserving mitigation, so turn it on at import time
# for any process that pulls in this module.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def mps_status() -> dict:
    """Return a small dict describing MPS support on this build/machine."""
    return {
        "mps_built": bool(torch.backends.mps.is_built()),
        "mps_available": bool(torch.backends.mps.is_available()),
        "arch": platform.machine(),
        "torch": torch.__version__,
        "fallback_env": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
    }


def get_device(preference: str = "auto", verbose: bool = False) -> torch.device:
    """Resolve a torch device.

    Parameters
    ----------
    preference : {"auto", "mps", "cpu", "cuda"}
        ``auto`` picks MPS when it is both built and available, else CPU.
        An explicit ``mps`` that is unavailable degrades to CPU with a warning
        rather than raising -- long inference jobs should not die on this.
    verbose : bool
        Print the resolved device and the reason.
    """
    preference = (preference or "auto").lower()
    if preference not in {"auto", "mps", "cpu", "cuda"}:
        raise ValueError(f"unknown device preference: {preference!r}")

    if preference == "cpu":
        device, reason = torch.device("cpu"), "requested explicitly"
    elif preference == "cuda":
        if torch.cuda.is_available():
            device, reason = torch.device("cuda:0"), "requested explicitly"
        else:
            device, reason = torch.device("cpu"), "cuda requested but unavailable"
    elif preference == "mps":
        if torch.backends.mps.is_available():
            device, reason = torch.device("mps"), "requested explicitly"
        else:
            built = torch.backends.mps.is_built()
            device = torch.device("cpu")
            reason = f"mps requested but unavailable (built={built}) -- falling back"
    else:  # auto
        if torch.backends.mps.is_available():
            device, reason = torch.device("mps"), "auto: MPS available"
        elif torch.cuda.is_available():  # not expected on this machine
            device, reason = torch.device("cuda:0"), "auto: CUDA available"
        else:
            device, reason = torch.device("cpu"), "auto: no accelerator"

    if verbose:
        print(f"[device] using {device} ({reason})")
    return device


def probe_device(device: torch.device, verbose: bool = False) -> bool:
    """Run a tiny op on ``device`` to confirm it is actually usable.

    MPS can report available but still blow up on allocation in odd states
    (e.g. very low memory).  A 3-line probe is cheap insurance before we move a
    300 MB model onto it.
    """
    try:
        x = torch.randn(8, 8, device=device)
        _ = (x @ x).sum().item()
        return True
    except Exception as exc:  # pragma: no cover - defensive
        if verbose:
            print(f"[device] probe of {device} failed: {exc}")
        return False


def resolve_device(preference: str = "auto", verbose: bool = True) -> torch.device:
    """``get_device`` + a live probe, degrading to CPU if the probe fails."""
    device = get_device(preference, verbose=verbose)
    if device.type != "cpu" and not probe_device(device, verbose=verbose):
        if verbose:
            print(f"[device] {device} failed live probe -- falling back to cpu")
        device = torch.device("cpu")
    return device


def describe(device: Optional[torch.device] = None) -> str:
    """One-line human-readable device description for logs/reports."""
    status = mps_status()
    dev = device if device is not None else get_device()
    return (
        f"device={dev} torch={status['torch']} arch={status['arch']} "
        f"mps_built={status['mps_built']} mps_available={status['mps_available']} "
        f"PYTORCH_ENABLE_MPS_FALLBACK={status['fallback_env']}"
    )
