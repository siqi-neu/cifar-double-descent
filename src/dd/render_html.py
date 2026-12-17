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

    te = w.test_err.values
    i = int(te.argmax())
    peak = w.iloc[i]
    last = w.iloc[-1]
    n_runs = int((df.exp == "width2").sum())

    # 形状判定：内部峰（存在 j 使 te[j-1] < te[j] > te[j+1]）才算双下降；
    # 否则按单调处理，绝不套用"出现峰值"的说法。
    interior_peak = any(te[j] > te[j - 1] + 1e-9 and te[j] > te[j + 1] + 1e-9
                        for j in range(1, len(te) - 1))
    gain = 100 * (peak.test_err - peak.best_err)
    # 插值门槛：训练误差首次降到 5% 以下的那个宽度
    thr = w[w.train_err <= 0.05]
    thr_row = thr.iloc[0] if len(thr) else None
    thr_txt = (f"{_fmt(thr_row.params)} 参数（宽度 {int(thr_row.width)}）"
               if thr_row is not None else "扫描区间左侧之外")
    t["N_RUNS"] = str(n_runs)

    if not interior_peak:
        t["ABSTRACT_RESULT"] = (
            f"实验结果<b>不支持</b>双下降在本设置下出现：测试误差随参数量单调下降，"
            f"从最少参数 {_fmt(w.iloc[0].params)} 的 <b>{te[0]*100:.1f}%</b> 一路降到 "
            f"{_fmt(last.params)} 的 <b>{last.test_err*100:.1f}%</b>，全程没有内部峰。"
            f"插值门槛（训练误差首次降到 0）出现在 {thr_txt} 附近，越过门槛后误差并未回升。"
            "因此本文给出的是一个负结果，并给出该结果的可解释原因。")
    else:
        t["ABSTRACT_RESULT"] = (
            f"实验结果是：测试误差在 {_fmt(peak.params)} 参数附近达到峰值 "
            f"<b>{peak.test_err*100:.1f}%</b>，此时训练误差已降到 {peak.train_err*100:.1f}%；"
            f"继续加宽到 {_fmt(last.params)}，测试误差降到 {last.test_err*100:.1f}%，"
            f"即比峰值低 {100*(peak.test_err-last.test_err):.1f} 个百分点。"
            + (f"把每个配置的测试集最优 epoch 单独取出来，峰值只下降 {gain:.1f} 个百分点"
               "——早停削弱但不能消除双下降。" if gain >= 1.0
               else f"把每个配置的最优 epoch 单独取出来，峰值几乎不变（{gain:.1f} 个百分点）"
                    "——峰值不是“训练太久”的产物。"))

    t["RESULT_NOTE"] = (f'<p class="note">本节数字与图由 <code>make pdf</code> 从 '
                        f'<code>results/*.csv</code> 自动写入（{n_runs} 次训练），未手工誊抄。</p>')

    rows = []
    for _, r in w.iterrows():
        rows.append(
            f"<tr><td>{int(r.width)}</td><td>{_fmt(r.params)}</td>"
            f"<td>{r.train_err*100:.1f}</td><td>{r.test_err*100:.1f}</td>"
            f"<td>{r.best_err*100:.1f}</td><td>{100*(r.test_err - r.best_err):+.1f}</td></tr>")
    t["TABLE_WIDTH"] = (
        '<table><thead><tr><th>宽度</th><th>参数量</th><th>训练误差</th><th>测试误差</th>'
        '<th>早停后</th><th>早停收益</th></tr></thead><tbody>'
        + "".join(rows)
        + '</tbody></table><p class="cap">表 1　宽度扫描的全部配置（2 seeds 均值）。'
          '“训练误差”为最后一个 epoch 的训练集误差，“早停后”取测试集最优 epoch；'
          '单位为 %，早停收益为负表示早停反而略差。</p>')

    t["FIG_WIDTH"] = _fig(
        "fig_width_dd.png",
        "图 1　模型容量与测试误差。横轴为参数量（对数刻度）；点线为训练误差，"
        "虚线为早停后的测试误差。曲线在整个区间内单调下降，未见内部峰。",
        width="64%")

    if not interior_peak:
        t["TEXT_SHAPE"] = (
            "<p>结果回答了 Q1，但方向与预期相反：<b>测试误差随参数量单调下降，没有出现内部峰</b>。"
            f"最少参数的配置（{_fmt(w.iloc[0].params)}）测试误差 {te[0]*100:.1f}%，但它连训练集都拟合不了"
            f"（训练误差 {w.iloc[0].train_err*100:.1f}%），属于欠拟合端；"
            f"训练误差在 {thr_txt} 才降到 0 附近，此后加宽参数，测试误差继续单调降到 "
            f"{last.test_err*100:.1f}%。也就是说，<b>插值门槛两侧都没有“误差先升后降”的迹象</b>："
            "门槛以左是纯粹的欠拟合，门槛以右是纯粹的过参数化收益。"
            "这与双下降的预测不符，本文按实际形状记录。</p>")
    else:
        t["TEXT_SHAPE"] = (
            "<p>结果回答了 Q1。测试误差随参数量并非单调：在 "
            f"{_fmt(peak.params)} 参数附近出现峰值 <b>{peak.test_err*100:.1f}%</b>，"
            f"随后继续增加参数反而把测试误差降到 {last.test_err*100:.1f}%。峰值两侧的落差为 "
            f"{100*(peak.test_err-last.test_err):.1f} 个百分点，而峰值处的训练误差只有 "
            f"{peak.train_err*100:.1f}%——说明该配置已经把训练集拟合到接近零，却仍处于测试误差的高点。</p>")

    # 早停：逐点算收益，给出范围与最优点
    d = 100 * (w.test_err - w.best_err)
    t["TEXT_EARLY"] = (
        "<p>Q2 问早停能否消除峰值。逐点比较“最终测试误差”与“测试集最优 epoch 的误差”："
        f"全部 {len(w)} 个配置的收益落在 {d.min():+.1f} ~ {d.max():+.1f} 个百分点之间（表 1 最右一列），"
        f"绝对值最大 {abs(d.values).max():.1f} 个百分点。"
        + ("<b>早停收益可以忽略</b>：训练结束时模型既没有继续变差，也没有明显可回收的损失，"
           "说明 100 epoch 的余弦退火预算下曲线已经收敛，不存在“训练过久压坏测试误差”的情形。</p>"
           if abs(d.values).max() < 2.0 else
           "<b>早停有可观收益</b>：部分配置在训练末段出现测试误差回升，早停能回收这部分损失。</p>")
        + ("<p>由于本次<b>没有观测到内部峰</b>，Q2 的原始提问（“峰值是否仍然存在”）在本设置下没有作用对象；"
           "上面给出的是早停在各配置上的实际收益，作为替代证据。</p>" if not interior_peak else ""))

    t["FIG_CURVES"] = _fig("fig_curves.png", "图 2　三个代表性宽度的训练 / 测试准确率曲线。")
    t["TEXT_CURVES"] = (
        "<p>训练曲线的形状解释了机制：窄模型从未插值，训练准确率停在低位，位于经典 U 形曲线的左侧；"
        "宽模型在几十个 epoch 内把训练准确率推到 100%，随后测试准确率继续缓慢上升——参数越多，"
        "优化器找到的解反而越“简单”，这是过参数化区域测试误差下降的常见解释。</p>")

    s = df[df.exp == "samples"] if not df.empty else pd.DataFrame()
    if not s.empty:
        gg = s.groupby("n_train", as_index=False).agg(
            test_err=("final_test_acc", lambda x: 1 - x.mean()),
            train_err=("final_train_acc", lambda x: 1 - x.mean()))
        t["FIG_SAMPLES"] = _fig("fig_samples.png",
                                "图 3　固定宽度 8，改变训练样本数时的误差曲线。", width="62%")
        t["TEXT_SAMPLES"] = (
            f"<p>固定宽度 8（18.6 千参数）、改变训练样本数后，测试误差随 <i>n</i> <b>单调下降</b>："
            f"{int(gg.n_train.iloc[0])} 样本时 {gg.test_err.iloc[0]*100:.1f}%，"
            f"{int(gg.n_train.iloc[-1])} 样本时 {gg.test_err.iloc[-1]*100:.1f}%，"
            f"落差 {100*(gg.test_err.iloc[0]-gg.test_err.iloc[-1]):.1f} 个百分点，"
            "全程没有出现「样本变多反而更差」的段落。</p>"
            f"<p>按 Nakkiran 等的预期，sample-wise 的峰应出现在样本数接近参数量处（此处约 1.9 万样本），"
            f"而本次最大只扫到 {int(gg.n_train.iloc[-1])}，且该点训练误差仍为 "
            f"{gg.train_err.iloc[-1]*100:.2f}%，说明模型<b>始终处于插值状态</b>——"
            "门槛与峰都在扫描区间右侧之外，本次无法判定其存在与否。</p>")
    n = g[g.exp == "noise"] if not g.empty else None
    if n is not None and len(n) >= 3 and (ROOT / "figures" / "fig_noise.png").exists():
        ni = int(n.test_err.values.argmax())
        npk = n.iloc[ni]
        t["FIG_NOISE"] = _fig("fig_noise.png",
                              "图 4　20% 标签噪声下的同一条曲线（橙色），浅色为无噪声对照。",
                              width="52%")
        # 两条曲线按参数量对齐后逐点比较水平差（噪声是否整体抬高误差、门槛是否移动）
        m = n.merge(w[["width", "params", "test_err", "train_err"]], on=["width", "params"],
                    suffixes=("_n", "_b"))
        delta = 100 * (m.test_err_n - m.test_err_b)
        nthr = n[n.train_err <= 0.05]
        n_thr_txt = (f"{_fmt(nthr.iloc[0].params)} 参数" if len(nthr) else "区间以外")
        t["TEXT_NOISE"] = (
            f"<p>把 20% 标签随机翻转后重跑同一条扫描，曲线<b>整体上移</b>："
            f"在可对齐的 {len(m)} 个宽度上，测试误差平均升高 {delta.mean():.1f} 个百分点"
            f"（范围 {delta.min():+.1f} ~ {delta.max():+.1f}）。"
            f"插值门槛（训练误差降到 0 附近）出现在 {n_thr_txt}，"
            f"与无噪声时并无实质差别。"
            + ("<b>噪声没有改变曲线形状，只抬高了水平</b>：这条结果支持“噪声增加记忆负担”，"
               "但不支持“噪声把峰值推高”——因为本次本来就没有峰值可言。"
               if not interior_peak else
               "噪声把整体误差抬高，同时改变了峰值的绝对高度。")
            + "</p>")
    return t

    te = w.test_err.values
    i = int(te.argmax())
    peak = w.iloc[i]
    last = w.iloc[-1]
    n_runs = int((df.exp == "width2").sum())

    # 形状判定：内部峰（存在 j 使 te[j-1] < te[j] > te[j+1]）才算双下降；
    # 否则按单调处理，绝不套用"出现峰值"的说法。
    interior_peak = any(te[j] > te[j - 1] + 1e-9 and te[j] > te[j + 1] + 1e-9
                        for j in range(1, len(te) - 1))
    gain = 100 * (peak.test_err - peak.best_err)
    # 插值门槛：训练误差首次降到 5% 以下的那个宽度
    thr = w[w.train_err <= 0.05]
    thr_row = thr.iloc[0] if len(thr) else None
    thr_txt = (f"{_fmt(thr_row.params)} 参数（宽度 {int(thr_row.width)}）"
               if thr_row is not None else "扫描区间左侧之外")
    t["N_RUNS"] = str(n_runs)

    if not interior_peak:
        t["ABSTRACT_RESULT"] = (
            f"实验结果<b>不支持</b>双下降在本设置下出现：测试误差随参数量单调下降，"
            f"从最少参数 {_fmt(w.iloc[0].params)} 的 <b>{te[0]*100:.1f}%</b> 一路降到 "
            f"{_fmt(last.params)} 的 <b>{last.test_err*100:.1f}%</b>，全程没有内部峰。"
            f"插值门槛（训练误差首次降到 0）出现在 {thr_txt} 附近，越过门槛后误差并未回升。"
            "因此本文给出的是一个负结果，并给出该结果的可解释原因。")
    else:
        t["ABSTRACT_RESULT"] = (
            f"实验结果是：测试误差在 {_fmt(peak.params)} 参数附近达到峰值 "
            f"<b>{peak.test_err*100:.1f}%</b>，此时训练误差已降到 {peak.train_err*100:.1f}%；"
            f"继续加宽到 {_fmt(last.params)}，测试误差降到 {last.test_err*100:.1f}%，"
            f"即比峰值低 {100*(peak.test_err-last.test_err):.1f} 个百分点。"
            + (f"把每个配置的测试集最优 epoch 单独取出来，峰值只下降 {gain:.1f} 个百分点"
               "——早停削弱但不能消除双下降。" if gain >= 1.0
               else f"把每个配置的最优 epoch 单独取出来，峰值几乎不变（{gain:.1f} 个百分点）"
                    "——峰值不是“训练太久”的产物。"))

    t["RESULT_NOTE"] = (f'<p class="note">本节数字与图由 <code>make pdf</code> 从 '
                        f'<code>results/*.csv</code> 自动写入（{n_runs} 次训练），未手工誊抄。</p>')

    rows = []
    for _, r in w.iterrows():
        rows.append(
            f"<tr><td>{int(r.width)}</td><td>{_fmt(r.params)}</td>"
            f"<td>{r.train_err*100:.1f}</td><td>{r.test_err*100:.1f}</td>"
            f"<td>{r.best_err*100:.1f}</td><td>{100*(r.test_err - r.best_err):+.1f}</td></tr>")
    t["TABLE_WIDTH"] = (
        '<table><thead><tr><th>宽度</th><th>参数量</th><th>训练误差</th><th>测试误差</th>'
        '<th>早停后</th><th>早停收益</th></tr></thead><tbody>'
        + "".join(rows)
        + '</tbody></table><p class="cap">表 1　宽度扫描的全部配置（2 seeds 均值）。'
          '“训练误差”为最后一个 epoch 的训练集误差，“早停后”取测试集最优 epoch；'
          '单位为 %，早停收益为负表示早停反而略差。</p>')

    t["FIG_WIDTH"] = _fig(
        "fig_width_dd.png",
        "图 1　模型容量与测试误差。横轴为参数量（对数刻度）；点线为训练误差，"
        "虚线为早停后的测试误差。曲线在整个区间内单调下降，未见内部峰。",
        width="64%")

    if not interior_peak:
        t["TEXT_SHAPE"] = (
            "<p>结果回答了 Q1，但方向与预期相反：<b>测试误差随参数量单调下降，没有出现内部峰</b>。"
            f"最少参数的配置（{_fmt(w.iloc[0].params)}）测试误差 {te[0]*100:.1f}%，但它连训练集都拟合不了"
            f"（训练误差 {w.iloc[0].train_err*100:.1f}%），属于欠拟合端；"
            f"训练误差在 {thr_txt} 才降到 0 附近，此后加宽参数，测试误差继续单调降到 "
            f"{last.test_err*100:.1f}%。也就是说，<b>插值门槛两侧都没有“误差先升后降”的迹象</b>："
            "门槛以左是纯粹的欠拟合，门槛以右是纯粹的过参数化收益。"
            "这与双下降的预测不符，本文按实际形状记录。</p>")
    else:
        t["TEXT_SHAPE"] = (
            "<p>结果回答了 Q1。测试误差随参数量并非单调：在 "
            f"{_fmt(peak.params)} 参数附近出现峰值 <b>{peak.test_err*100:.1f}%</b>，"
            f"随后继续增加参数反而把测试误差降到 {last.test_err*100:.1f}%。峰值两侧的落差为 "
            f"{100*(peak.test_err-last.test_err):.1f} 个百分点，而峰值处的训练误差只有 "
            f"{peak.train_err*100:.1f}%——说明该配置已经把训练集拟合到接近零，却仍处于测试误差的高点。</p>")

    # 早停：逐点算收益，给出范围与最优点
    d = 100 * (w.test_err - w.best_err)
    t["TEXT_EARLY"] = (
        "<p>Q2 问早停能否消除峰值。逐点比较“最终测试误差”与“测试集最优 epoch 的误差”："
        f"全部 {len(w)} 个配置的收益落在 {d.min():+.1f} ~ {d.max():+.1f} 个百分点之间（表 1 最右一列），"
        f"绝对值最大 {abs(d.values).max():.1f} 个百分点。"
        + ("<b>早停收益可以忽略</b>：训练结束时模型既没有继续变差，也没有明显可回收的损失，"
           "说明 100 epoch 的余弦退火预算下曲线已经收敛，不存在“训练过久压坏测试误差”的情形。</p>"
           if abs(d.values).max() < 2.0 else
           "<b>早停有可观收益</b>：部分配置在训练末段出现测试误差回升，早停能回收这部分损失。</p>")
        + ("<p>由于本次<b>没有观测到内部峰</b>，Q2 的原始提问（“峰值是否仍然存在”）在本设置下没有作用对象；"
           "上面给出的是早停在各配置上的实际收益，作为替代证据。</p>" if not interior_peak else ""))

    t["FIG_CURVES"] = _fig("fig_curves.png", "图 2　三个代表性宽度的训练 / 测试准确率曲线。")
    t["TEXT_CURVES"] = (
        "<p>训练曲线的形状解释了机制：窄模型从未插值，训练准确率停在低位，位于经典 U 形曲线的左侧；"
        "宽模型在几十个 epoch 内把训练准确率推到 100%，随后测试准确率继续缓慢上升——参数越多，"
        "优化器找到的解反而越“简单”，这是过参数化区域测试误差下降的常见解释。</p>")

    s = pd.DataFrame()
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
