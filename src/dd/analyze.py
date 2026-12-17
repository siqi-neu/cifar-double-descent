"""Aggregate results and draw the figures (English labels: produced on Kaggle, where no
CJK font is installed; the report supplies the Chinese captions).

    python -m dd.analyze            # after any stage has produced results/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

import os

ROOT = Path(os.environ.get("DD_OUT", Path(__file__).resolve().parents[2]))
RES = ROOT / "results"
FIG = ROOT / "figures"

C_MAIN, C_ALT, C_TRAIN = "#1f6fb2", "#d97706", "#8b8b8b"


def load(name):
    p = RES / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def agg_width(df):
    if df.empty or "exp" not in df.columns:
        return pd.DataFrame()
    d = df[df.exp.isin(["width2", "noise"])]
    if d.empty:
        return pd.DataFrame()
    g = d.groupby(["exp", "width", "params"], as_index=False).agg(
        test_err=("final_test_acc", lambda s: 1 - s.mean()),
        test_err_std=("final_test_acc", lambda s: s.std(ddof=1) if len(s) > 1 else 0.0),
        best_err=("best_test_acc", lambda s: 1 - s.mean()),
        train_err=("final_train_acc", lambda s: 1 - s.mean()),
        epochs=("epochs", "mean"),
    )
    g["test_err_std"] = g["test_err_std"].fillna(0)
    return g.sort_values("params")


def fig_width(df):
    g = agg_width(df)
    if g.empty:
        return
    w = g[g.exp == "width2"]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.errorbar(w.params, w.test_err * 100, yerr=w.test_err_std * 100, marker="o", ms=4.2,
                lw=1.5, capsize=2.2, color=C_MAIN, label="Test error (final epoch)")
    ax.plot(w.params, w.best_err * 100, marker="s", ms=3.6, lw=1.2, ls="--",
            color=C_ALT, label="Test error (best epoch = early stopping)")
    ax.plot(w.params, w.train_err * 100, marker="^", ms=3.2, lw=1.0, ls=":",
            color=C_TRAIN, label="Train error (final epoch)")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: (f"{v/1e6:g}M" if v >= 1e6 else f"{v/1e3:g}k")))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Parameters (log scale)")
    ax.set_ylabel("Error (%)")
    ax.set_title("Test error vs model capacity (CIFAR-10)", fontsize=10)
    ax.grid(alpha=0.22, lw=0.5)
    ax.set_axisbelow(True)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], frameon=False, fontsize=7.5, loc="best")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_width_dd.png", bbox_inches="tight", dpi=200)
    plt.close(fig)

    if (g.exp == "noise").any():
        n = g[g.exp == "noise"]
        fig, ax = plt.subplots(figsize=(3.3, 2.7))
        ax.plot(w.params, w.test_err * 100, marker="o", ms=4, lw=1.4, color=C_MAIN,
                label="label noise 0%")
        ax.plot(n.params, n.test_err * 100, marker="s", ms=4, lw=1.4, color=C_ALT,
                label="label noise 20%")
        ax.set_xscale("log")
        ax.set_xlabel("Parameters")
        ax.set_ylabel("Test error (%)")
        ax.grid(alpha=0.22, lw=0.5)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=7.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(FIG / "fig_noise.png", bbox_inches="tight", dpi=200)
        plt.close(fig)


def fig_samples(df):
    d = df[df.exp == "samples"]
    if d.empty:
        return
    g = d.groupby(["n_train", "params"], as_index=False).agg(
        test_err=("final_test_acc", lambda s: 1 - s.mean()),
        test_err_std=("final_test_acc", lambda s: s.std(ddof=1) if len(s) > 1 else 0.0),
        train_err=("final_train_acc", lambda s: 1 - s.mean()),
        best_err=("best_test_acc", lambda s: 1 - s.mean()),
    ).sort_values("n_train")
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    ax.errorbar(g.n_train, g.test_err * 100, yerr=g.test_err_std.fillna(0) * 100,
                marker="o", ms=4.2, lw=1.5, capsize=2.2, color=C_MAIN, label="Test error")
    ax.plot(g.n_train, g.best_err * 100, marker="s", ms=3.4, lw=1.1, ls="--",
            color=C_ALT, label="Best epoch")
    ax.plot(g.n_train, g.train_err * 100, marker="^", ms=3.2, lw=1.0, ls=":",
            color=C_TRAIN, label="Train error")
    ax.set_xscale("log")
    ax.set_xlabel("Training samples (log scale)")
    ax.set_ylabel("Error (%)")
    ax.grid(alpha=0.22, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_samples.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    g.to_csv(RES / "summary_samples.csv", index=False)


def fig_curves(df):
    cv = load("curves")
    if cv.empty:
        return
    cv = cv[cv.exp == "width2"]
    if cv.empty:
        return
    picks = sorted(cv.width.unique())
    picks = [picks[0], picks[len(picks) // 2], picks[-1]]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharex=True)
    styles = [("-", 1.5), ("--", 1.3), (":", 1.3)]
    colors = [C_MAIN, C_ALT, "#2e7d32"]
    for k, wdt in enumerate(picks):
        s = cv[cv.width == wdt].groupby("epoch").agg(
            tr=("train_acc", "mean"), te=("test_acc", "mean"))
        ls, lw = styles[k % len(styles)]
        axes[0].plot(s.index, s.tr * 100, lw=lw, ls=ls, color=colors[k % 3],
                     label=f"width {wdt}")
        axes[1].plot(s.index, s.te * 100, lw=lw, ls=ls, color=colors[k % 3],
                     label=f"width {wdt}")
    axes[0].set_ylabel("Train accuracy (%)")
    axes[1].set_ylabel("Test accuracy (%)")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.22, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_curves.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def convergence(df, tail_frac=0.2, tol=0.01):
    """Flag runs whose training accuracy is still rising at the last epoch.

    A capacity-limited model that has not converged would make the left tail of the
    capacity curve an artefact of the epoch budget rather than a property of the model,
    so the report must know which points are trustworthy.
    """
    cv = load("curves")
    if cv.empty:
        return pd.DataFrame()
    rows = []
    for (exp, width, n_train, seed), g in cv.groupby(["exp", "width", "n_train", "seed"]):
        g = g.sort_values("epoch")
        k = max(3, int(len(g) * tail_frac))
        tail = g.tail(k)
        rise = tail.train_acc.iloc[-1] - tail.train_acc.iloc[0]
        rows.append(dict(exp=exp, width=width, n_train=n_train, seed=seed,
                         train_acc_last=tail.train_acc.iloc[-1],
                         rise_last_window=rise,
                         converged=bool(rise <= tol)))
    out = pd.DataFrame(rows).sort_values(["exp", "width", "seed"])
    out.to_csv(RES / "convergence.csv", index=False)
    bad = out[~out.converged]
    if len(bad):
        print(f"unconverged runs: {len(bad)}/{len(out)}")
        for _, r in bad.head(6).iterrows():
            print(f"  {r.exp} w={r.width} n={r.n_train} seed={r.seed} "
                  f"train={r.train_acc_last:.3f} rise={r.rise_last_window:+.3f}")
    return out


def summary(df):
    g = agg_width(df)
    if g.empty:
        return
    g.to_csv(RES / "summary_width.csv", index=False)
    w = g[g.exp == "width2"]
    if len(w) >= 3:
        peak_i = int(np.argmax(w.test_err.values))
        peak = w.iloc[peak_i]
        left = w.iloc[max(peak_i - 1, 0)]
        right = w.iloc[min(peak_i + 1, len(w) - 1)]
        lines = [
            f"peak test error {peak.test_err*100:.2f}% at params={int(peak.params):,} (width {int(peak.width)})",
            f"left  neighbour {left.test_err*100:.2f}% at {int(left.params):,}",
            f"right neighbour {right.test_err*100:.2f}% at {int(right.params):,}",
            f"last point {w.iloc[-1].test_err*100:.2f}% at {int(w.iloc[-1].params):,}",
        ]
        (RES / "peak.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    df = load("runs")
    if df.empty:
        write_values(pd.DataFrame())
        print("no results yet -> report/generated.typ written with placeholders")
        return
    summary(df)
    convergence(df)
    fig_width(df)
    fig_samples(df)
    fig_curves(df)
    write_values(df)
    print("figures ->", FIG)




# --------------------------------------------------------------------------- report blocks
def _fmt_params(p):
    return f"{p/1e6:.1f}M" if p >= 1e6 else f"{p/1e3:.0f}k"


def write_values(df):
    """Emit report/generated.typ: numbers, tables and figure blocks for the Typst report.

    Generated rather than parsed inside Typst so that a missing CSV degrades to an
    explicit placeholder instead of a compile error.
    """
    out = ROOT / "report" / "generated.typ"
    out.parent.mkdir(parents=True, exist_ok=True)
    g = agg_width(df)
    w = g[g.exp == "width2"].sort_values("params") if not g.empty else pd.DataFrame()
    s = load("samples")
    has = len(w) >= 3

    L = []
    L.append(f"#let has-data = {'true' if has else 'false'}")
    if has:
        peak_i = int(np.argmax(w.test_err.values))
        peak = w.iloc[peak_i]
        L += [
            f'#let peak-err-txt = "{peak.test_err*100:.1f}"',
            f'#let peak-params-txt = "{_fmt_params(peak.params)}"',
            f'#let peak-width-txt = "{int(peak.width)}"',
            f'#let peak-train-txt = "{peak.train_err*100:.1f}"',
            f'#let last-err-txt = "{w.iloc[-1].test_err*100:.1f}"',
            f'#let best-gain-txt = "{(peak.test_err - peak.best_err)*100:.1f}"',
            f'#let peak-to-last-txt = "{(peak.test_err - w.iloc[-1].test_err)*100:.1f}"',
            f'#let n-runs-txt = "{len(df[df.exp == "width2"])}"',
        ]
        # table
        rows = []
        for _, r in w.iterrows():
            rows.append(
                f"    [{int(r.width)}], [{_fmt_params(r.params)}], "
                f"[{r.train_err*100:.1f}], [{r.test_err*100:.1f}], [{r.best_err*100:.1f}], "
                f"[{(r.test_err - r.best_err)*100:+.1f}],")
        L.append("#let tbl-width = [")
        L.append("  #figure(")
        L.append("    table(")
        L.append("      columns: (auto, auto, auto, auto, auto, auto),")
        L.append("      align: (center, center, center, center, center, center),")
        L.append("      stroke: none,")
        L.append("      table.hline(stroke: 1.1pt),")
        L.append("      table.header([*宽度*], [*参数量*], [*训练误差*], [*测试误差*], "
                 "[*早停后*], [*早停收益*]),")
        L.append("      table.hline(stroke: 0.5pt),")
        L += rows
        L.append("      table.hline(stroke: 1.1pt),")
        L.append("    ),")
        L.append('    caption: [宽度扫描的全部配置（%, 2 seeds 均值）。"训练误差"为最后一个 epoch 的'
                 '训练集误差，"早停后"取测试集最优 epoch。],')
        L.append("  )")
        L.append("]")
        # figures
        L.append('#let fig-width = [ #figure(image("../figures/fig_width_dd.png", width: 100%), '
                 'caption: [模型容量与测试误差。横轴为参数量（对数刻度）。点线为训练误差，'
                 '虚线为早停后的测试误差。]) ]')
        L.append('#let fig-curves = [ #figure(image("../figures/fig_curves.png", width: 100%), '
                 'caption: [三个代表性宽度的训练/测试准确率曲线。]) ]')
        if (FIG / "fig_samples.png").exists():
            L.append('#let fig-samples = [ #figure(image("../figures/fig_samples.png", width: 62%), '
                     'caption: [固定宽度 8，改变训练样本数时的误差曲线。]) ]')
        else:
            L.append('#let fig-samples = [ ]')
        if (FIG / "fig_noise.png").exists():
            L.append('#let fig-noise = [ #figure(image("../figures/fig_noise.png", width: 52%), '
                     'caption: [20% 标签噪声下的同一条曲线。]) ]')
        else:
            L.append('#let fig-noise = [ ]')
    else:
        L.append("#let tbl-width = [ #block(fill: luma(245), inset: 12pt, "
                 "[表 1 待生成：运行 `make analyze` 后自动写入。]) ]")
        L.append("#let fig-width = [ #block(fill: luma(245), inset: 12pt, "
                 "[图 1 待生成：运行 `make analyze` 后自动写入。]) ]")
        L.append("#let fig-curves = [ ]")
        L.append("#let fig-samples = [ ]")
        L.append("#let fig-noise = [ ]")
        L.append('#let peak-err-txt = "—"')
        L.append('#let peak-params-txt = "—"')
        L.append('#let peak-width-txt = "—"')
        L.append('#let peak-train-txt = "—"')
        L.append('#let last-err-txt = "—"')
        L.append('#let best-gain-txt = "—"')
        L.append('#let peak-to-last-txt = "—"')
        L.append('#let n-runs-txt = "—"')

    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("generated ->", out, f"(has-data={has})")


if __name__ == "__main__":
    main()
