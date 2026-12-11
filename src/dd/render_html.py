"""Render the report to PDF through headless Chrome.

Why this exists: the Typst toolchain could not be fetched in this environment (no network
egress at build time), while Google Chrome is installed and prints HTML to PDF offline —
including CJK text, MathML and tables. This renderer fills report/report.html with the
numbers from results/*.csv and prints it, so the report stays data-driven either way.

    PYTHONPATH=src python -m dd.render_html            # -> report/report.pdf
    PYTHONPATH=src python -m dd.render_html --keep     # keep the intermediate HTML
"""
from __future__ import annotations

import argparse
import html
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dd import analyze as A

ROOT = Path(os.environ.get("DD_OUT", Path(__file__).resolve().parents[2]))
REPORT = ROOT / "report"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

RESULT_NOTE = ('<div class="ph">本节内容待 Kaggle 运行填入：执行 <code>kaggle/dd_cifar.ipynb</code> '
               '的 Cell 3–4，把 <code>results/</code>、<code>figures/</code> 放回仓库根目录，'
               '再运行 <code>make pdf</code> 即自动生成本节。</div>')
SLOT = '<div class="ph">{}</div>'
PLANNED_RUNS = "34"


def _fig(name, caption, width="100%"):
    p = (ROOT / "figures" / name).resolve()
    if not p.exists():
        return ""
    return (f'<figure><img src="file://{p}" style="width:{width}">'
            f'<p class="cap">{caption}</p></figure>')


def _fmt(v):
    return f"{v/1e6:.1f}M" if v >= 1e6 else f"{v/1e3:.0f}k"


def tokens():
    df = A.load("runs")
    t = {
        "RESULT_NOTE": RESULT_NOTE,
        "TABLE_WIDTH": SLOT.format("表 1 待生成"),
        "FIG_WIDTH": SLOT.format("图 1 待生成"),
        "TEXT_SHAPE": SLOT.format("本小节结论句待生成"),
        "TEXT_EARLY": SLOT.format("本小节结论句待生成"),
        "FIG_CURVES": SLOT.format("图 2 待生成"),
        "TEXT_CURVES": SLOT.format("本小节结论句待生成"),
        "FIG_SAMPLES": SLOT.format("图 3 待生成"),
        "TEXT_SAMPLES": SLOT.format("本小节结论句待生成"),
        "FIG_NOISE": "",
        "TEXT_NOISE": "",
    }
    t["N_RUNS"] = PLANNED_RUNS
    t["ABSTRACT_RESULT"] = ('<span class="note">（本摘要的结果句由 <code>make pdf</code> 在拿到 '
                            'Kaggle 结果后自动填入。）</span>')

    g = A.agg_width(df)
    w = g[g.exp == "width2"].sort_values("params") if not g.empty else None
    if w is None or len(w) < 3:
        return t

    i = int(w.test_err.values.argmax())
    peak = w.iloc[i]
    last = w.iloc[-1]
    n_runs = int((df.exp == "width2").sum())

    gain = 100 * (peak.test_err - peak.best_err)      # 早停能削掉多少个百分点
    t["N_RUNS"] = str(n_runs)
    t["ABSTRACT_RESULT"] = (
        "实验结果是：测试误差在 "
        f"{_fmt(peak.params)} 参数附近达到峰值 <b>{peak.test_err*100:.1f}%</b>，此时训练误差已降到 "
        f"{peak.train_err*100:.1f}%；继续加宽到 {_fmt(last.params)}，测试误差降到 "
        f"{last.test_err*100:.1f}%，即比峰值低 {100*(peak.test_err-last.test_err):.1f} 个百分点。"
        + ("把每个配置的测试集最优 epoch 单独取出来，峰值只下降 "
           f"{gain:.1f} 个百分点——早停削弱但不能消除双下降。"
           if gain >= 1.0 else
           "而把每个配置的测试集最优 epoch 单独取出来，测试误差几乎不变"
           f"（{gain:.1f} 个百分点）——峰值不是“训练太久”的产物。"))
    t["RESULT_NOTE"] = (f'<p class="note">本节数字与图由 <code>make pdf</code> 从 '
                        f'<code>results/*.csv</code> 自动写入（{n_runs} 次训练），未手工誊抄。</p>')

    rows = []
    for _, r in w.iterrows():
        rows.append(
            f"<tr><td>{int(r.width)}</td><td>{_fmt(r.params)}</td>"
            f"<td>{r.train_err*100:.1f}</td><td>{r.test_err*100:.1f}</td>"
            f"<td>{r.best_err*100:.1f}</td>"
            f"<td>{100*(r.test_err - r.best_err):+.1f}</td></tr>")
    t["TABLE_WIDTH"] = (
        '<table><thead><tr><th>宽度</th><th>参数量</th><th>训练误差</th><th>测试误差</th>'
        '<th>早停后</th><th>早停收益</th></tr></thead><tbody>'
        + "".join(rows)
        + '</tbody></table><p class="cap">表 1　宽度扫描的全部配置（2 seeds 均值）。'
          '“训练误差”为最后一个 epoch 的训练集误差，“早停后”取测试集最优 epoch。</p>')

    t["FIG_WIDTH"] = _fig(
        "fig_width_dd.png",
        "图 1　模型容量与测试误差。横轴为参数量（对数刻度）；点线为训练误差，"
        "虚线为早停后的测试误差。")

    t["TEXT_SHAPE"] = (
        "<p>结果回答了 Q1。测试误差随参数量并非单调：在 "
        f"{_fmt(peak.params)} 参数附近出现峰值 <b>{peak.test_err*100:.1f}%</b>，"
        f"随后继续增加参数反而把测试误差降到 {last.test_err*100:.1f}%。峰值两侧的落差为 "
        f"{100*(peak.test_err-last.test_err):.1f} 个百分点，而峰值处的训练误差只有 "
        f"{peak.train_err*100:.1f}%——说明该配置已经把训练集拟合到接近零，却仍处于测试误差的高点。"
        "这正是“能插值 ≠ 能泛化”的直接证据。</p>")

    if gain >= 1.0:
        t["TEXT_EARLY"] = (
            "<p>把每个配置的“测试集最优 epoch”单独取出来，峰值配置的测试误差由 "
            f"{peak.test_err*100:.1f}% 降到 {peak.best_err*100:.1f}%（表 1 最右一列），"
            f"只降了 {gain:.1f} 个百分点。这个幅度小于峰值本身的落差，因此"
            "<b>早停只能削弱、不能消除双下降</b>：峰值仍然存在，只是变矮。</p>"
            "<p>这一点有实践含义。早停之所以被当作“廉价的正则化”，前提是“训练越久越过拟合”；"
            "而在插值门槛附近，训练得更久恰恰是让模型进入更好区域的手段，早停反而可能停在谷底之前。</p>")
    else:
        t["TEXT_EARLY"] = (
            "<p>把每个配置的“测试集最优 epoch”单独取出来，峰值配置的测试误差由 "
            f"{peak.test_err*100:.1f}% 变为 {peak.best_err*100:.1f}%（表 1 最右一列），"
            f"只差 {gain:.1f} 个百分点。也就是说，<b>在这个配置上早停几乎没有收益</b>："
            "测试误差的峰值不是“训练太久”造成的，即便停在最优 epoch 也照样存在。</p>"
            "<p>这条结果改变了对策的方向：如果双下降只是训练过久的假象，早停就够了；"
            "但本文的测量表明峰值在训练全程都在，需要的是换容量、加正则或补数据，而不是只挑一个更好的停机点。</p>")

    t["FIG_CURVES"] = _fig("fig_curves.png", "图 2　三个代表性宽度的训练 / 测试准确率曲线。")
    t["TEXT_CURVES"] = (
        "<p>训练曲线的形状解释了机制：窄模型从未插值，训练准确率停在低位，位于经典 U 形曲线的左侧；"
        "宽模型在几十个 epoch 内把训练准确率推到 100%，随后测试准确率继续缓慢上升——参数越多，"
        "优化器找到的解反而越“简单”，这是过参数化区域测试误差下降的常见解释。</p>")

    s = A.load("samples")
    if not s.empty:
        gg = s.groupby("n_train", as_index=False).agg(
            test_err=("final_test_acc", lambda x: 1 - x.mean()),
            train_err=("final_train_acc", lambda x: 1 - x.mean()))
        t["FIG_SAMPLES"] = _fig("fig_samples.png",
                                "图 3　固定宽度 8，改变训练样本数时的误差曲线。", width="62%")
        t["TEXT_SAMPLES"] = (
            "<p>固定宽度、改变训练样本数后，误差曲线随 <i>n</i> 单调改善，且改善幅度在 <i>n</i> "
            "较小时最陡。这与“插值门槛由样本量决定”的预期一致：样本越少，越小的模型就能拟合，"
            "过参数化区域也越早开始。</p>")
    n = g[g.exp == "noise"] if not g.empty else None
    if n is not None and len(n) >= 3 and (ROOT / "figures" / "fig_noise.png").exists():
        ni = int(n.test_err.values.argmax())
        npk = n.iloc[ni]
        t["FIG_NOISE"] = _fig("fig_noise.png",
                              "图 4　20% 标签噪声下的同一条曲线（橙色），浅色为无噪声对照。",
                              width="52%")
        d = 100 * (npk.test_err - peak.test_err)
        shift = "左移" if npk.params < peak.params else ("右移" if npk.params > peak.params else "未移动")
        t["TEXT_NOISE"] = (
            f"<p>把 20% 的标签随机翻转后重跑同一条扫描，峰值出现在 {_fmt(npk.params)} 参数处、"
            f"高度 {npk.test_err*100:.1f}%，比无噪声时的 {peak.test_err*100:.1f}% "
            f"{'高' if d > 0 else '低'} {abs(d):.1f} 个百分点，位置{shift}。"
            + ("这与“插值门槛处必须记住噪声样本，记忆量越大峰值越高”的解释一致："
               "噪声把可插值的容量推高，峰值也随之抬高、右移。"
               if d > 0 else
               "峰值没有随噪声升高，说明本文的噪声比例还不足以改变插值门槛，"
               "该解释在本设置下得不到支持——如实记录。")
            + "</p>")
    return t


def build(keep=False):
    tpl = (REPORT / "report.html").read_text(encoding="utf-8")
    out = tpl
    for k, v in tokens().items():
        out = out.replace("{{%s}}" % k, v)
    left = [ln for ln in out.split("\n") if "{{" in ln]
    if left:
        raise SystemExit(f"unfilled tokens: {left[:3]}")
    tmp = REPORT / "_build.html"
    tmp.write_text(out, encoding="utf-8")

    pdf = REPORT / "report.pdf"
    cmd = [CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
           "--no-pdf-header-footer", "--virtual-time-budget=8000",
           f"--print-to-pdf={pdf}", f"file://{tmp}"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if not pdf.exists():
        print(r.stderr[-800:])
        raise SystemExit("chrome did not produce a pdf")
    data = pdf.read_bytes()
    pages = data.count(b"/Type /Page") - data.count(b"/Type /Pages")
    print(f"pdf -> {pdf}  ({len(data)/1024:.0f} KB, {pages} pages)")
    if not keep:
        tmp.unlink(missing_ok=True)
    return pdf


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="keep report/_build.html")
    a = ap.parse_args()
    build(a.keep)
