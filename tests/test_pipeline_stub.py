"""Verify the orchestration layer without a GPU.

torch is not installed on this machine (Intel macOS has no current wheels), so the parts
that need a real model cannot run here. Everything *around* the model can: the resume
ledger, the CSV schema, the noise-injection hook, and the whole downstream chain
(aggregate -> figures -> report/generated.typ).

Strategy: replace dd.data / dd.models / dd.train with stubs that return synthetic
histories, then drive dd.run exactly as the notebook does. If the ledger skips a finished
run, the CSVs have the expected columns, analyze.py draws the figures and every identifier
the report refers to is defined, then the pipeline is sound up to the GPU call itself.

    PYTHONPATH=src python tests/test_pipeline_stub.py
"""
from __future__ import annotations

import csv
import importlib
import re
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FAILS = []


def check(name, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        FAILS.append(name)


# --------------------------------------------------------------------- stubs
def _stub_torch():
    t = types.ModuleType("torch")
    t.__version__ = "stub"
    t.cuda = types.SimpleNamespace(is_available=lambda: False)
    sys.modules["torch"] = t
    return t


def _stub_modules():
    data = types.ModuleType("dd.data")

    class _Base:
        def __init__(self, n):
            self.n = n
            self.targets = list(np.arange(n) % 10)

        def __len__(self):
            return self.n

    class _Sub:
        def __init__(self, n, k):
            self.dataset = _Base(n)
            self.indices = list(range(k))

    def loaders(root, n_train, seed=0, augment=False, n_test=None, **kw):
        return (_Sub(n_train, n_train), _Sub(n_test or 1000, 1000),
                dict(n_train=n_train, n_test=n_test or 1000, augment=augment))

    data.loaders = loaders
    sys.modules["dd.data"] = data

    models = types.ModuleType("dd.models")

    class _P:
        def __init__(self, n):
            self.n = n

        def numel(self):
            return self.n

    class _M:
        def __init__(self, w):
            self.w = w

        def parameters(self):
            return [_P(1000 * w * w)]

    models.make_model = lambda width, **kw: _M(width)
    models.n_params = lambda m: 1000 * m.w * m.w
    sys.modules["dd.models"] = models

    train = types.ModuleType("dd.train")

    def train_one(model, tr, te, epochs=100, lr=0.05, momentum=0.9, weight_decay=0.0,
                  device="cpu", amp=True, label_smoothing=0.0, log_prefix=""):
        w = model.w
        # synthetic double descent: peak at width 4
        err = 0.42 - 0.01 * w + 0.22 * np.exp(-((np.log(max(w, 1)) - np.log(4.2)) ** 2) / 0.09)
        hist = []
        for ep in range(1, epochs + 1):
            frac = min(1.0, ep / 20)
            hist.append(dict(epoch=ep,
                             train_loss=0.5 * (1 - frac) + 0.01,
                             train_acc=min(0.999, 0.1 + frac * 1.1) if w >= 4 else 0.6 * frac,
                             test_loss=1.0,
                             test_acc=max(0.05, min(0.95, 1 - err - 0.05 * (1 - frac))),
                             lr=lr, sec=ep * 1.5))
        return hist

    def summarise(hist):
        best = max(hist, key=lambda h: h["test_acc"])
        last = hist[-1]
        return dict(final_train_acc=last["train_acc"], final_train_loss=last["train_loss"],
                    final_test_acc=last["test_acc"], final_test_loss=last["test_loss"],
                    best_test_acc=best["test_acc"], best_test_loss=best["test_loss"],
                    best_epoch=best["epoch"], epochs=len(hist), seconds=last["sec"])

    train.train_one = train_one
    train.summarise = summarise
    sys.modules["dd.train"] = train


def main():
    _stub_torch()
    _stub_modules()
    run = importlib.import_module("dd.run")

    tmp = Path(tempfile.mkdtemp(prefix="dd_stub_"))
    run.RES = tmp
    run.cifar_root = lambda: str(tmp)

    # ---- 1. unknown stage must be rejected by argparse
    old = sys.argv
    sys.argv = ["run", "--stage", "nope"]
    rejected = False
    try:
        run.main()
    except SystemExit:
        rejected = True
    finally:
        sys.argv = old
    check("argparse rejects unknown stage", rejected)

    # ---- 2. first run writes ledger + curves
    row = run.run_one("width2", 4, 4000, 0, epochs=10, device="cpu")
    check("run_one returns summary", row is not None and "final_test_acc" in row)
    runs_csv = tmp / "runs.csv"
    curves_csv = tmp / "curves.csv"
    check("runs.csv created", runs_csv.exists())
    check("curves.csv created", curves_csv.exists())
    with open(runs_csv) as f:
        rows = list(csv.DictReader(f))
    check("runs.csv has one row", len(rows) == 1, f"n={len(rows)}")
    need = {"exp", "width", "n_train", "seed", "params", "final_train_acc",
            "final_test_acc", "best_test_acc", "best_epoch", "epochs", "seconds"}
    check("runs.csv schema complete", need <= set(rows[0].keys()),
          f"missing={sorted(need - set(rows[0].keys()))}")
    with open(curves_csv) as f:
        crows = list(csv.DictReader(f))
    check("curves.csv has one row per epoch", len(crows) == 10, f"n={len(crows)}")
    check("params recorded", int(rows[0]["params"]) == 16000, rows[0]["params"])

    # ---- 3. rerun must skip (resume)
    row2 = run.run_one("width2", 4, 4000, 0, epochs=10, device="cpu")
    check("rerun returns None (skipped)", row2 is None)
    with open(runs_csv) as f:
        check("ledger did not grow", len(list(csv.DictReader(f))) == 1)

    # ---- 4. a different seed is a different run
    run.run_one("width2", 4, 4000, 1, epochs=5, device="cpu")
    with open(runs_csv) as f:
        check("new seed appended", len(list(csv.DictReader(f))) == 2)

    # ---- 5. label-noise path must mutate the training targets
    data_stub = sys.modules["dd.data"]
    tr, te, info = data_stub.loaders("x", 1000)
    before = list(tr.dataset.targets)
    run._inject_label_noise(tr, 0.2, seed=0)
    after = list(tr.dataset.targets)
    flipped = sum(1 for a, b in zip(before, after) if a != b)
    check("noise flips ~20% of labels", 120 <= flipped <= 280, f"flipped={flipped}")

    # ---- 6. full sweep then downstream chain
    for w in run.WIDTHS:
        run.run_one("width2", w, 4000, 0, epochs=20, device="cpu")
    for n in run.SAMPLE_SIZES:
        run.run_one("samples", 8, n, 0, epochs=20, device="cpu")

    analyze = importlib.import_module("dd.analyze")
    analyze.RES = tmp
    analyze.FIG = tmp / "figures"
    analyze.ROOT = tmp
    (tmp / "figures").mkdir(exist_ok=True)
    analyze.main()

    check("fig_width_dd.png drawn", (tmp / "figures" / "fig_width_dd.png").exists())
    check("fig_curves.png drawn", (tmp / "figures" / "fig_curves.png").exists())
    check("fig_samples.png drawn", (tmp / "figures" / "fig_samples.png").exists())
    check("summary_width.csv written", (tmp / "summary_width.csv").exists())
    gen = tmp / "report" / "generated.typ"
    check("report/generated.typ written", gen.exists())

    # ---- 7. every identifier the report uses must exist in generated.typ
    gtxt = gen.read_text(encoding="utf-8")
    check("has-data set true", "#let has-data = true" in gtxt)
    needed = ["tbl-width", "fig-width", "fig-curves", "fig-samples", "fig-noise",
              "peak-err-txt", "peak-params-txt", "peak-width-txt", "peak-train-txt",
              "last-err-txt", "best-gain-txt", "peak-to-last-txt", "n-runs-txt"]
    missing = [n for n in needed if f"#let {n} =" not in gtxt]
    check("all report identifiers defined", not missing, f"missing={missing}")

    report = (ROOT / "report" / "report.typ").read_text(encoding="utf-8")
    defs = needed + ["has-data"]
    used = set(re.findall(r"#([a-z][a-z0-9]*(?:-[a-z0-9]+)+)", report))
    candidates = {u for u in used if u.endswith("-txt")
                  or u in {"tbl-width", "fig-width", "fig-curves", "fig-samples",
                           "fig-noise", "has-data"}}
    check("identifier scan is not vacuous", len(candidates) >= 5, f"n={len(candidates)}")
    missing = sorted(candidates - set(defs))
    check("report references only defined identifiers", not missing, f"unknown={missing}")
    print("   scanned:", ", ".join(sorted(candidates)))

    print("\n" + ("ALL CHECKS PASSED" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}"))
    print("artifacts:", tmp)
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
