"""Device-aware construction of the DiariZen inference pipeline.

Upstream ``diarizen.pipelines.inference.DiariZenPipeline.__init__`` hard-codes

    device=torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

which on this machine always resolves to CPU -- MPS is never considered.  Rather
than editing the vendored source (which would drift from upstream on every
``git pull``), we build the pipeline as-is and then relocate it with
``pyannote.audio.core.pipeline.Pipeline.to()``, which is the officially
supported way to move a pipeline and moves the segmentation model, the
embedding inference and any sub-pipelines together.

Both neural stages default to MPS.  An earlier version of this file pinned
WeSpeaker to CPU on the theory that many short masked crops would be dominated
by per-call transfer overhead; measurement disproved that -- on a 30 s example
the embedding stage is **3.9x faster on MPS** (31.5 s -> 8.0 s wall) and the
resulting RTTM is byte-identical.  The split-device option is kept because it
is a useful diagnostic and a fallback if an MPS kernel ever misbehaves, but CPU
is no longer the default.

Clustering (VBx/AHC) is numpy/scipy and runs on CPU regardless of this setting.

Nothing here trains anything.  Every entry point runs under ``torch.inference_mode``.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.device import resolve_device  # noqa: E402

DEFAULT_DIARIZEN_HUB = PROJECT_ROOT / "pretrained" / "diarizen" / "diarizen-wavlm-base-s80-md"
DEFAULT_EMBEDDING = (
    PROJECT_ROOT
    / "pretrained"
    / "wespeaker"
    / "pyannote"
    / "wespeaker-voxceleb-resnet34-LM"
    / "pytorch_model.bin"
)


@dataclass
class PipelineHandles:
    """The built pipeline plus where each stage actually ended up."""

    pipeline: Any
    segmentation_device: torch.device
    embedding_device: torch.device
    config: Dict[str, Any]

    def describe(self) -> str:
        return (
            f"segmentation(WavLM+Conformer)={self.segmentation_device} "
            f"embedding(WeSpeaker)={self.embedding_device} "
            f"clustering=cpu (numpy/scipy)"
        )


def _check_paths(diarizen_hub: Path, embedding_model: Path) -> None:
    if not diarizen_hub.is_dir():
        raise FileNotFoundError(
            f"DiariZen hub directory not found: {diarizen_hub}\n"
            f"Run: python scripts/download_models.py"
        )
    for required in ("config.toml", "pytorch_model.bin"):
        if not (diarizen_hub / required).is_file():
            raise FileNotFoundError(f"{diarizen_hub} is missing {required}")
    if not embedding_model.is_file():
        raise FileNotFoundError(
            f"WeSpeaker checkpoint not found: {embedding_model}\n"
            f"Run: python scripts/download_models.py"
        )
    # pyannote.audio dispatches PretrainedSpeakerEmbedding on this substring
    if "pyannote" not in str(embedding_model):
        raise ValueError(
            f"embedding path must contain 'pyannote' for pyannote.audio to route it to "
            f"PyannoteAudioPretrainedSpeakerEmbedding; got {embedding_model}"
        )


def build_pipeline(
    diarizen_hub: str | Path = DEFAULT_DIARIZEN_HUB,
    embedding_model: str | Path = DEFAULT_EMBEDDING,
    device: str = "auto",
    embedding_device: Optional[str] = "auto",
    rttm_out_dir: Optional[str | Path] = None,
    config_parse: Optional[Dict[str, Any]] = None,
    verbose: bool = True,
) -> PipelineHandles:
    """Build the pretrained DiariZen pipeline and place it on a device.

    Parameters
    ----------
    device
        Device preference for the WavLM/Conformer segmentation model
        ("auto" | "mps" | "cpu").
    embedding_device
        Device for the WeSpeaker embedding extractor.  ``None`` means "same as
        ``device``".  Defaults to ``auto`` (MPS when available) -- measured
        3.9x faster than CPU with identical output.
    config_parse
        Optional override of the hub's ``[inference.args]`` / ``[clustering.args]``
        blocks, in the shape upstream expects.
    """
    import toml
    from diarizen.pipelines.inference import DiariZenPipeline

    diarizen_hub = Path(diarizen_hub).expanduser().resolve()
    embedding_model = Path(embedding_model).expanduser().resolve()
    _check_paths(diarizen_hub, embedding_model)

    config = toml.load((diarizen_hub / "config.toml").as_posix())

    # Upstream builds on CPU here (no CUDA on this machine); we relocate after.
    pipeline = DiariZenPipeline(
        diarizen_hub=diarizen_hub,
        embedding_model=str(embedding_model),
        config_parse=config_parse,
        rttm_out_dir=str(rttm_out_dir) if rttm_out_dir is not None else None,
    )

    seg_device = resolve_device(device, verbose=verbose)
    pipeline.to(seg_device)

    if embedding_device is None:
        emb_device = seg_device
    else:
        emb_device = resolve_device(embedding_device, verbose=verbose)
        if emb_device != seg_device:
            pipeline._embedding.to(emb_device)

    handles = PipelineHandles(
        pipeline=pipeline,
        segmentation_device=seg_device,
        embedding_device=emb_device,
        config=config,
    )
    if verbose:
        print(f"[pipeline] {handles.describe()}")
    return handles


def diarize(
    handles: PipelineHandles,
    wav_path: str | Path,
    sess_name: str,
) -> Any:
    """Run the full audio -> RTTM pipeline for one recording, inference only."""
    with torch.inference_mode():
        return handles.pipeline(str(wav_path), sess_name=sess_name)
