#!/usr/bin/env python3
"""Training entry point for WavLM + Conformer/EEND.  ==> NOT RUN IN THIS TASK <==

    #####################################################################
    #  This script is PREPARED, VALIDATED and READY.  It has never been #
    #  executed in training mode.  No backward pass, no optimizer step, #
    #  and no parameter update has occurred anywhere in this project.   #
    #####################################################################

It is a thin wrapper around the upstream DiariZen recipe rather than a
reimplementation.  The real training loops live in

    external/DiariZen/recipes/diar_ssl/run_single_opt.py   (frozen WavLM)
    external/DiariZen/recipes/diar_ssl/run_dual_opt.py     (updated WavLM)

and this wrapper only does the things the upstream recipe assumes a shell
script did for you:

  * picks single- vs dual-optimizer automatically from ``freeze_wavlm``
  * resolves every relative path in the config to an absolute one (upstream
    runs with cwd = the recipe directory, so relative data paths would break)
  * checks the data, the WavLM checkpoint and the output directory exist
  * pins seeds
  * selects the device (MPS -> CPU; never CUDA on this machine)
  * builds the exact ``accelerate launch`` command line

Two modes:

``--mode validate``  (DEFAULT, and what has actually been run)
    Parse and resolve the config, verify inputs, instantiate the model, the
    train/dev Datasets, the DataLoaders and the optimizer(s), report shapes and
    parameter groups, and print the launch command.  Explicitly does NOT run a
    forward pass, a loss, a backward pass or an optimizer step.

``--mode launch``  (requires ``--yes-train``)
    Actually starts training.  Deliberately double-gated so it cannot happen by
    accident or by a stray default.

Usage:
    python scripts/train_wavlm_eend.py --config configs/wavlm_frozen_ami_mps.toml
    python scripts/train_wavlm_eend.py --config configs/wavlm_updated_ami_mps.toml
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

RECIPE_DIR = PROJECT_ROOT / "external" / "DiariZen" / "recipes" / "diar_ssl"

# config keys whose values are paths relative to the project root
PATH_KEYS = [
    ("meta", "save_dir"),
    ("model", "args", "wavlm_src"),
    ("train_dataset", "args", "scp_file"),
    ("train_dataset", "args", "rttm_file"),
    ("train_dataset", "args", "uem_file"),
    ("validate_dataset", "args", "scp_file"),
    ("validate_dataset", "args", "rttm_file"),
    ("validate_dataset", "args", "uem_file"),
]


def _get(cfg: Dict[str, Any], keys) -> Any:
    node = cfg
    for k in keys[:-1]:
        node = node.get(k, {})
    return node.get(keys[-1])


def _set(cfg: Dict[str, Any], keys, value) -> None:
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def resolve_paths(cfg: Dict[str, Any], root: Path) -> list[str]:
    """Rewrite relative config paths as absolute; return a human-readable list."""
    resolved = []
    for keys in PATH_KEYS:
        value = _get(cfg, keys)
        if value is None:
            continue
        p = Path(value)
        if not p.is_absolute():
            p = (root / p).resolve()
            _set(cfg, keys, str(p))
        resolved.append(f"{'.'.join(keys)} = {p}")
    return resolved


def check_inputs(cfg: Dict[str, Any]) -> list[str]:
    """Return a list of problems; empty means everything needed is present."""
    problems = []
    wavlm = Path(_get(cfg, ("model", "args", "wavlm_src")))
    if not wavlm.is_file():
        problems.append(f"WavLM checkpoint missing: {wavlm} (run scripts/download_models.py)")

    for split in ("train_dataset", "validate_dataset"):
        for key in ("scp_file", "rttm_file", "uem_file"):
            p = Path(_get(cfg, (split, "args", key)))
            if not p.is_file():
                problems.append(f"{split}.{key} missing: {p} (run scripts/prepare_ami_diarizen.py)")

    save_dir = Path(_get(cfg, ("meta", "save_dir")))
    save_dir.mkdir(parents=True, exist_ok=True)
    if not os.access(save_dir, os.W_OK):
        problems.append(f"checkpoint dir not writable: {save_dir}")

    chunk_model = _get(cfg, ("model", "args", "chunk_size"))
    chunk_data = _get(cfg, ("train_dataset", "args", "chunk_size"))
    if chunk_model != chunk_data:
        problems.append(
            f"chunk_size mismatch: model={chunk_model} but train_dataset={chunk_data}; "
            f"the target tensor length is derived from the model's receptive field, "
            f"so these must agree"
        )
    return problems


def launch_command(config_path: Path, dual: bool, resume: bool, num_processes: int = 1) -> list[str]:
    """The exact command that would start training."""
    runner = "run_dual_opt.py" if dual else "run_single_opt.py"
    cmd = [
        "accelerate", "launch",
        "--num_processes", str(num_processes),
        "--mixed_precision", "no",          # MPS has no bf16/fp16 autocast path worth trusting here
        "--main_process_port", "1134",
        runner,
        "-C", str(config_path),
        "-M", "train",
    ]
    if resume:
        cmd.append("-R")
    return cmd


def validate(cfg: Dict[str, Any], config_path: Path, dual: bool, deep: bool) -> dict:
    """Static + instantiation validation.  No forward, no loss, no backward."""
    import torch

    from src.device import resolve_device

    report: dict = {"config": str(config_path), "dual_optimizer": dual}

    print("\n-- resolved paths ----------------------------------------------------------")
    for line in resolve_paths(cfg, PROJECT_ROOT):
        print(f"  {line}")

    print("\n-- input checks ------------------------------------------------------------")
    problems = check_inputs(cfg)
    if problems:
        for p in problems:
            print(f"  [FAIL] {p}")
    else:
        print("  [PASS] WavLM checkpoint, train/dev data and checkpoint dir all present")
    report["problems"] = problems

    print("\n-- device ------------------------------------------------------------------")
    device = resolve_device("auto", verbose=True)
    report["device"] = str(device)

    print("\n-- training settings -------------------------------------------------------")
    t = cfg["trainer"]["args"]
    train_dl = cfg["train_dataset"]["dataloader"]
    accum = t.get("gradient_accumulation_steps", 1)
    print(f"  trainer                     : {cfg['trainer']['path']}")
    print(f"  freeze_wavlm                : {t.get('freeze_wavlm')}")
    print(f"  max_epochs                  : {t.get('max_epochs')}")
    print(f"  batch_size                  : {train_dl.get('batch_size')}")
    print(f"  gradient_accumulation_steps : {accum}")
    print(f"  effective batch             : {train_dl.get('batch_size') * accum}")
    print(f"  num_workers / pin_memory    : {train_dl.get('num_workers')} / {train_dl.get('pin_memory')}")
    print(f"  seed                        : {cfg['meta']['seed']}")
    if dual:
        print(f"  optimizer_small (WavLM)     : {cfg['optimizer_small']['path']} "
              f"lr={cfg['optimizer_small']['args']['lr']}")
        print(f"  optimizer_big   (backend)   : {cfg['optimizer_big']['path']} "
              f"lr={cfg['optimizer_big']['args']['lr']}")
    else:
        print(f"  optimizer                   : {cfg['optimizer']['path']} "
              f"lr={cfg['optimizer']['args']['lr']}")
    report["settings"] = {
        "trainer": cfg["trainer"]["path"],
        "freeze_wavlm": t.get("freeze_wavlm"),
        "batch_size": train_dl.get("batch_size"),
        "gradient_accumulation_steps": accum,
        "effective_batch": train_dl.get("batch_size") * accum,
        "seed": cfg["meta"]["seed"],
    }

    if problems or not deep:
        return report

    # ---- instantiate model / datasets / dataloaders / optimizers ----------
    # Allowed: building these objects does not modify any parameter.
    sys.path.insert(0, str(RECIPE_DIR))
    from diarizen.utils import instantiate

    print("\n-- model instantiation -----------------------------------------------------")
    model = instantiate(cfg["model"]["path"], args=cfg["model"]["args"])
    num_frames, rf_duration, rf_step = model.get_rf_info
    n_total = sum(p.numel() for p in model.parameters())
    n_wavlm = sum(p.numel() for p in model.wavlm_model.parameters())
    n_backend = sum(p.numel() for p in model.non_wavlm_parameters())
    print(f"  class                : {cfg['model']['path']}")
    print(f"  total parameters     : {n_total / 1e6:.1f} M")
    print(f"    WavLM              : {n_wavlm / 1e6:.1f} M  "
          f"({'FROZEN' if t.get('freeze_wavlm') else 'TRAINABLE'})")
    print(f"    Conformer/backend  : {n_backend / 1e6:.1f} M  (TRAINABLE)")
    print(f"  output frames/chunk  : {num_frames}")
    print(f"  receptive field      : {rf_duration * 1000:.1f} ms, step {rf_step * 1000:.1f} ms "
          f"({1 / rf_step:.1f} frames/s)")
    print(f"  powerset             : {model.specifications.powerset}")
    print(f"  max spk/chunk        : {cfg['model']['args']['max_speakers_per_chunk']}, "
          f"max spk/frame: {cfg['model']['args'].get('max_speakers_per_frame', 2)}")
    print(f"  powerset classes     : {model.specifications.num_powerset_classes}")
    report["model"] = {
        "params_total_millions": round(n_total / 1e6, 2),
        "params_wavlm_millions": round(n_wavlm / 1e6, 2),
        "params_backend_millions": round(n_backend / 1e6, 2),
        "num_frames_per_chunk": int(num_frames),
        "receptive_field_duration_s": rf_duration,
        "receptive_field_step_s": rf_step,
        "powerset": bool(model.specifications.powerset),
        "num_powerset_classes": int(model.specifications.num_powerset_classes),
    }

    print("\n-- dataset / dataloader ----------------------------------------------------")
    from functools import partial

    from torch.utils.data import DataLoader

    from dataset import _collate_fn  # noqa: E402  (recipe-local module)

    ds_args = dict(cfg["train_dataset"]["args"])
    ds_args.update(
        model_num_frames=num_frames, model_rf_duration=rf_duration, model_rf_step=rf_step
    )
    train_ds = instantiate(cfg["train_dataset"]["path"], args=ds_args)

    val_args = dict(cfg["validate_dataset"]["args"])
    val_args.update(
        model_num_frames=num_frames, model_rf_duration=rf_duration, model_rf_step=rf_step
    )
    val_ds = instantiate(cfg["validate_dataset"]["path"], args=val_args)

    collate = partial(
        _collate_fn, max_speakers_per_chunk=cfg["model"]["args"]["max_speakers_per_chunk"]
    )
    train_dl_obj = DataLoader(
        dataset=train_ds, collate_fn=collate, shuffle=True, **cfg["train_dataset"]["dataloader"]
    )
    val_dl_obj = DataLoader(
        dataset=val_ds, collate_fn=collate, shuffle=False, **cfg["validate_dataset"]["dataloader"]
    )

    print(f"  train chunks         : {len(train_ds)}  "
          f"(chunk {ds_args['chunk_size']}s, shift {ds_args['chunk_shift']}s)")
    print(f"  dev chunks           : {len(val_ds)}  "
          f"(chunk {val_args['chunk_size']}s, shift {val_args['chunk_shift']}s)")
    print(f"  train batches/epoch  : {len(train_dl_obj)}")
    print(f"  optimizer steps/epoch: {len(train_dl_obj) // accum}")

    batch = collate([train_ds[0]])
    print(f"  sample batch xs      : {tuple(batch['xs'].shape)} {batch['xs'].dtype}  "
          f"(batch, channel, samples)")
    print(f"  sample batch ts      : {tuple(batch['ts'].shape)} {batch['ts'].dtype}  "
          f"(batch, frames, speakers)")
    # _collate_fn returns torch tensors; ts is (batch, frames, speakers) uint8
    active_speakers = int((batch["ts"].sum(dim=(0, 1)) > 0).sum())
    print(f"  active speakers in sample chunk: {active_speakers} of "
          f"{batch['ts'].shape[-1]} slots")
    report["data"] = {
        "train_chunks": len(train_ds),
        "dev_chunks": len(val_ds),
        "train_batches_per_epoch": len(train_dl_obj),
        "optimizer_steps_per_epoch": len(train_dl_obj) // accum,
        "sample_xs_shape": list(batch["xs"].shape),
        "sample_ts_shape": list(batch["ts"].shape),
    }

    print("\n-- optimizer wiring --------------------------------------------------------")
    if dual:
        opt_small = instantiate(
            cfg["optimizer_small"]["path"],
            args={"params": model.wavlm_model.parameters()} | cfg["optimizer_small"]["args"],
        )
        opt_big = instantiate(
            cfg["optimizer_big"]["path"],
            args={"params": model.non_wavlm_parameters()} | cfg["optimizer_big"]["args"],
        )
        print(f"  optimizer_small      : {type(opt_small).__name__} "
              f"lr={opt_small.param_groups[0]['lr']} "
              f"tensors={sum(len(g['params']) for g in opt_small.param_groups)}")
        print(f"  optimizer_big        : {type(opt_big).__name__} "
              f"lr={opt_big.param_groups[0]['lr']} "
              f"tensors={sum(len(g['params']) for g in opt_big.param_groups)}")
        report["optimizers"] = {
            "small": {"lr": opt_small.param_groups[0]["lr"],
                      "num_tensors": sum(len(g["params"]) for g in opt_small.param_groups)},
            "big": {"lr": opt_big.param_groups[0]["lr"],
                    "num_tensors": sum(len(g["params"]) for g in opt_big.param_groups)},
        }
    else:
        opt = instantiate(
            cfg["optimizer"]["path"], args={"params": model.parameters()} | cfg["optimizer"]["args"]
        )
        print(f"  optimizer            : {type(opt).__name__} lr={opt.param_groups[0]['lr']} "
              f"tensors={sum(len(g['params']) for g in opt.param_groups)}")
        print(f"  (WavLM is frozen by the trainer via freeze_by_name('wavlm_model') "
              f"+ wavlm_model.eval())")
        report["optimizers"] = {
            "single": {"lr": opt.param_groups[0]["lr"],
                       "num_tensors": sum(len(g["params"]) for g in opt.param_groups)}
        }

    print("\n-- loss ---------------------------------------------------------------------")
    print("  powerset NLL: pyannote.audio.utils.loss.nll_loss over "
          "powerset classes, with permutation-invariant target alignment via "
          "pyannote.audio.utils.permutation.permutate")
    print("  (defined in the trainer; NOT evaluated here)")

    report["backward_pass_run"] = False
    report["optimizer_step_run"] = False
    report["forward_pass_run"] = False
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="configs/wavlm_{frozen,updated}_ami_mps.toml")
    ap.add_argument("--data-dir", default=None,
                    help="repoint train/dev at <dir>/{train,dev} -- use this to train on your "
                         "own corpus without editing or duplicating the config")
    ap.add_argument("--mode", default="validate", choices=["validate", "launch"])
    ap.add_argument("--yes-train", action="store_true",
                    help="required alongside --mode launch; without it nothing trains")
    ap.add_argument("--resume", action="store_true", help="resume from the latest checkpoint")
    ap.add_argument("--num-processes", type=int, default=1,
                    help="accelerate processes (1 on a single Apple Silicon GPU)")
    ap.add_argument("--no-deep", action="store_true",
                    help="config/path checks only; skip instantiating model and datasets")
    ap.add_argument("--out", default=None, help="write the validation report here as JSON")
    args = ap.parse_args()

    import toml

    config_path = Path(args.config).resolve()
    cfg = toml.load(config_path.as_posix())

    dual = not cfg["trainer"]["args"].get("freeze_wavlm", False)

    if args.data_dir:
        data_dir = Path(args.data_dir).expanduser().resolve()
        for cfg_key, split in (("train_dataset", "train"), ("validate_dataset", "dev")):
            for key, fname in (("scp_file", "wav.scp"), ("rttm_file", "rttm"), ("uem_file", "all.uem")):
                _set(cfg, (cfg_key, "args", key), str(data_dir / split / fname))
        # keep the resolved-config filename distinct so two corpora cannot
        # silently overwrite each other's resolved config or checkpoints
        config_path = config_path.with_name(f"{config_path.stem}__{data_dir.name}{config_path.suffix}")

    print("=" * 78)
    print("WAVLM + CONFORMER/EEND TRAINING ENTRY POINT")
    print("=" * 78)
    print(f"  config      : {args.config}")
    if args.data_dir:
        print(f"  data override: {args.data_dir}  (train/ and dev/)")
    print(f"  mode        : {args.mode}")
    print(f"  WavLM       : {'UPDATED (trainable)' if dual else 'FROZEN'}")
    print(f"  optimizers  : {'dual (small=WavLM, big=backend)' if dual else 'single'}")
    print(f"  runner      : {'run_dual_opt.py' if dual else 'run_single_opt.py'}")

    report = validate(cfg, config_path, dual, deep=not args.no_deep)

    # Upstream runners import recipe-local modules (dataset, trainer_*), so the
    # command has to run with cwd = the recipe directory. Paths in the config
    # were made absolute above, which is what makes that safe.
    resolved_dir = PROJECT_ROOT / "outputs" / "checkpoints"
    resolved_dir.mkdir(parents=True, exist_ok=True)
    resolved_path = resolved_dir / f"{config_path.stem}.resolved.toml"
    resolved_path.write_text(toml.dumps(cfg))

    cmd = launch_command(resolved_path, dual, args.resume, args.num_processes)
    printable = " ".join(cmd)

    print("\n" + "=" * 78)
    print("EXACT FUTURE TRAINING COMMAND  --  NOT RUN")
    print("=" * 78)
    print(f"  resolved config written to: {resolved_path}")
    print()
    print(f"  cd {RECIPE_DIR} && \\")
    print(f"  PYTORCH_ENABLE_MPS_FALLBACK=1 \\")
    print(f"  {printable}")
    print()
    print("  (or, equivalently, via this wrapper:)")
    print(f"  python scripts/train_wavlm_eend.py --config {args.config} --mode launch --yes-train")

    report["launch_command"] = printable
    report["launch_cwd"] = str(RECIPE_DIR)
    report["resolved_config"] = str(resolved_path)
    report["executed"] = False

    out = Path(args.out) if args.out else PROJECT_ROOT / "reports" / f"train_validation_{config_path.stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"\n  validation report -> {out}")

    if args.mode == "launch":
        if not args.yes_train:
            print("\n  REFUSING to launch: --mode launch requires --yes-train.")
            print("  Nothing was trained.")
            return 2
        if report["problems"]:
            print("\n  REFUSING to launch: input checks failed (see above).")
            return 3
        print("\n  LAUNCHING TRAINING (this WILL update model parameters)...")
        env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1")
        return subprocess.run(cmd, cwd=str(RECIPE_DIR), env=env, check=False).returncode

    print("\n  mode=validate: nothing was trained. "
          "No forward pass, no backward pass, no optimizer step.")
    return 0 if not report["problems"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
