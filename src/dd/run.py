"""Experiment driver: width sweep, sample-size sweep, and the early-stopping re-analysis.

Every run appends to results/runs.csv (one row per config x seed) and results/curves.csv
(one row per epoch), so a Kaggle session that dies at the 9-hour mark can be resumed
without recomputing finished runs.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dd.data import loaders
from dd.models import make_model, n_params
from dd.train import summarise, train_one

# The package may sit under /kaggle/input (read-only). DD_OUT redirects every artifact to a
# writable directory; the notebook sets it to /kaggle/working.
ROOT = Path(os.environ.get("DD_OUT", Path(__file__).resolve().parents[2]))
RES = ROOT / "results"

WIDTHS = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]  # stage-1 channels: 1.1k .. 1.15M params
SAMPLE_SIZES = [500, 1000, 2000, 4000, 8000, 16000]
EPOCHS = 100


def cifar_root() -> str:
    """Prefer the Kaggle-mounted dataset, fall back to a local cache."""
    for cand in ("/kaggle/input/cifar10/cifar-10-batches-py",
                 "/kaggle/input/cifar-10-batches-py"):
        if os.path.isdir(cand):
            return os.path.dirname(cand.rstrip("/")) or "/kaggle/input"
    for cand in (ROOT / "data", "/kaggle/working/data", Path.home() / ".cache"):
        if (Path(cand) / "cifar-10-batches-py").is_dir():
            return str(cand)
    return str(ROOT / "data")


def append_csv(path: Path, row: dict):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def already_done(path: Path, key: dict[str, str]) -> bool:
    if not path.exists():
        return False
    with open(path) as f:
        for row in csv.DictReader(f):
            if all(str(row.get(k)) == str(v) for k, v in key.items()):
                return True
    return False


def run_one(exp: str, width: int, n_train: int, seed: int, epochs: int,
            augment: bool = False, weight_decay: float = 0.0, lr: float = 0.05,
            root: str | None = None, device: str = "cuda", tag: str = "",
            noise: float = 0.0):
    # wd / augment 必须进 key：否则 `--wd 5e-4` 会被判成"已完成"而静默跳过，
    # 这是做正则化对照实验时最容易踩的坑。
    key = dict(exp=exp, width=width, n_train=n_train, seed=seed, tag=tag,
               augment=augment, weight_decay=weight_decay, noise=noise)
    runs = RES / "runs.csv"
    if already_done(runs, key):
        print(f"[skip] {key}", flush=True)
        return None

    root = root or cifar_root()
    tr, te, info = loaders(root, n_train=n_train, seed=seed, augment=augment, n_test=10000)
    model = make_model(width)
    p = n_params(model)
    print(f"[run] {exp} w={width} n={n_train} seed={seed} params={p:,} "
          f"aug={augment} wd={weight_decay} noise={noise}", flush=True)

    if noise > 0:
        _inject_label_noise(tr, noise, seed)

    hist = train_one(model, tr, te, epochs=epochs, lr=lr, weight_decay=weight_decay,
                     device=device, log_prefix=f"  {exp} w{width} s{seed} ")
    s = summarise(hist)
    row = dict(key, params=p, augment=augment, weight_decay=weight_decay, lr=lr,
               noise=noise, **s)
    append_csv(runs, row)
    for h in hist:
        append_csv(RES / "curves.csv", dict(key, params=p, noise=noise, **h))
    return row


def _inject_label_noise(loader, frac: float, seed: int):
    """Flip a fraction of training labels in place (symmetric noise).

    Unwraps nested Subset layers so that the global index of every sample is resolved
    correctly, and mutates the *underlying* dataset's target list (torchvision stores it
    as a plain list). `loaders()` builds a fresh CIFAR10 per call, so this mutation does
    not leak into another run.
    """
    ds = loader.dataset
    idx = np.arange(len(ds))                       # position -> global index
    while hasattr(ds, "dataset") and hasattr(ds, "indices"):
        idx = np.asarray(ds.indices)[idx]
        ds = ds.dataset
    targets = np.asarray(ds.targets)
    rng = np.random.default_rng(seed + 999)
    pick = rng.choice(len(idx), int(round(len(idx) * frac)), replace=False)
    for j in pick:
        i = int(idx[j])
        targets[i] = (targets[i] + rng.integers(1, 10)) % 10
    ds.targets = targets.tolist()


def stage_width(epochs: int, seeds: int, device: str, augment=False, wd=0.0,
                n_train: int = 4000, tag: str = ""):
    # exp label "width2": the earlier sweep (base 16, widths 1..24) never crossed the
    # interpolation threshold, so its rows are kept for the record but excluded downstream.
    for w in WIDTHS:
        for s in range(seeds):
            run_one("width2", w, n_train, s, epochs, augment=augment,
                    weight_decay=wd, device=device, tag=tag)


def stage_samples(epochs: int, seeds: int, device: str, width: int = 8,
                  n_list: list[int] | None = None):
    # width 8 -> ~18k parameters: interpolates the small subsets but not the large ones,
    # which is exactly the hinge the sample-size sweep needs.
    for n in (n_list or SAMPLE_SIZES):
        for s in range(seeds):
            run_one("samples", width, n, s, epochs, device=device)


def stage_noise(epochs: int, device: str, frac: float = 0.2):
    for w in WIDTHS:
        run_one("noise", w, 4000, 0, epochs, noise=frac, device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["smoke", "width", "samples", "noise", "all"])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-train", type=int, default=4000,
                    help="training subset size for the width sweep (class-balanced)")
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for the run key, e.g. a control variant")
    ap.add_argument("--n-list", default="",
                    help="comma-separated subset sizes for --stage samples, e.g. 8000,16000,32000")
    ap.add_argument("--wd", type=float, default=0.0)
    args = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)

    print(f"device={args.device} torch={torch.__version__}", flush=True)
    if args.stage == "smoke":
        # 2 minutes: proves data path, model, AMP, CSV and resume all work
        run_one("smoke", 2, 500, 0, 2, device=args.device)
        run_one("smoke", 8, 500, 0, 2, device=args.device)
        print("SMOKE OK", flush=True)
    elif args.stage == "width":
        stage_width(args.epochs, args.seeds, args.device, args.augment, args.wd,
                    args.n_train, args.tag)
    elif args.stage == "samples":
        nl = [int(x) for x in args.n_list.split(",") if x.strip()] or None
        stage_samples(args.epochs, args.seeds, args.device, n_list=nl)
    elif args.stage == "noise":
        stage_noise(args.epochs, args.device)
    else:
        stage_width(args.epochs, args.seeds, args.device, n_train=args.n_train,
                    tag=args.tag)
        stage_samples(args.epochs, args.seeds, args.device)


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"DONE in {(time.time() - t0) / 60:.1f} min", flush=True)
