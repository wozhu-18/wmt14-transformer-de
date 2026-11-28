#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""make_viz.py — 把 WMT14 英→德（手写 Transformer base）的训练 / 评测结果画成图。

两种数据来源，互不影响：
  1) --snapshot         用文件末尾内置的快照数据。都是已核对过的实测值，不依赖远程。
  2) --log / --eval     从 nmt_v3.py 的日志和 eval_*.txt 里正则解析，能画出完整曲线。
                        网络恢复后重画全套请用这个：
      python make_viz.py --log log_full3.txt log_220k.txt \
          --eval eval_avg_500.txt eval_best_500.txt --out viz

依赖：matplotlib、numpy（只用到这两个）
输出：<out>/01..06_*.png 六张单图 + 00_dashboard.png 汇总板

配色沿用项目既定方案：深蓝 #1E4FA8 / 青 #0E7C7B / 靛蓝 #4B54B8。
"""
from __future__ import annotations

import argparse
import os
import re
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# ------------------------------------------------------------------ 全局样式
C_BLUE = "#1E4FA8"
C_TEAL = "#0E7C7B"
C_INDIGO = "#4B54B8"
C_GRAY = "#8B97A8"
C_BORDER = "#D6DCE5"
C_RED = "#B03A3A"
C_TEXT = "#1A2230"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": C_BORDER,
    "axes.labelcolor": C_TEXT,
    "text.color": C_TEXT,
    "xtick.color": "#4A5568",
    "ytick.color": "#4A5568",
    "axes.titlesize": 13,
    "axes.titleweight": "medium",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": True,
    "grid.color": "#EDF1F5",
    "grid.linewidth": 0.8,
    "figure.dpi": 160,
})


def tidy(ax, ygrid_only: bool = True):
    """去掉上/右边框，只保留横向网格。"""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(C_BORDER)
    ax.spines["bottom"].set_color(C_BORDER)
    if ygrid_only:
        ax.grid(axis="y", color="#EDF1F5", linewidth=0.8)
        ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ 日志解析
RE_LOSS = re.compile(r"\[step (\d+)\] loss=([\d.]+) lr=([\d.eE+-]+)\s+gnorm=([\d.]+|nan)"
                     r"\s+tok/s=(\d+)\s+已用([\d.]+)min\s+峰值显存=([\d.]+)GB")
RE_EVAL = re.compile(r"\[step (\d+)\] >>> eval BLEU=([\d.]+)")
RE_PROBE = re.compile(r"\[step (\d+)\] \[probe\] loss\(真源\)=([\d.]+) loss\(打乱源\)=([\d.]+)"
                      r" loss\(全UNK源\)=([\d.]+) Δ=([+-][\d.]+)")
RE_ATTN = re.compile(r"\[step (\d+)\] \[attn\] enc=([\d./]+) dec=([\d./]+)")
RE_BLEU_TXT = re.compile(r"\[eval\] BLEU = ([\d.]+).*?\(n=(\d+)[^)]*\)")


def parse_logs(paths: List[str]) -> Dict[str, list]:
    d = {"loss": [], "lr": [], "gnorm": [], "tok": [], "minute": [], "vram": [],
         "dev": [], "probe": [], "attn": []}
    for p in paths:
        if not os.path.exists(p):
            print(f"[warn] 找不到 {p}，跳过")
            continue
        for line in open(p, encoding="utf-8", errors="replace"):
            if m := RE_LOSS.search(line):
                st = int(m.group(1))
                d["loss"].append((st, float(m.group(2))))
                d["lr"].append((st, float(m.group(3))))
                g = m.group(4)
                d["gnorm"].append((st, float("nan") if g == "nan" else float(g)))
                d["tok"].append((st, int(m.group(5))))
                d["minute"].append((st, float(m.group(6))))
                d["vram"].append((st, float(m.group(7))))
            elif m := RE_EVAL.search(line):
                d["dev"].append((int(m.group(1)), float(m.group(2))))
            elif m := RE_PROBE.search(line):
                d["probe"].append((int(m.group(1)), float(m.group(2)),
                                   float(m.group(5))))
            elif m := RE_ATTN.search(line):
                enc = [float(x) for x in m.group(2).split("/") if x]
                dec = [float(x) for x in m.group(3).split("/") if x]
                d["attn"].append((int(m.group(1)), enc, dec))
    return d


def parse_eval_txt(paths: List[str]) -> List[Tuple[str, float, int]]:
    out = []
    for p in paths:
        if not os.path.exists(p):
            print(f"[warn] 找不到 {p}，跳过")
            continue
        txt = open(p, encoding="utf-8", errors="replace").read()
        m = RE_BLEU_TXT.search(txt)
        if m:
            out.append((os.path.basename(p), float(m.group(1)), int(m.group(2))))
    return out


# ------------------------------------------------------------------ 快照数据
# 全部来自 2026-11-27/28 的实测日志与 eval_*.txt；口径见各注释。
SNAP = {
    "milestone": [                      # (标签, BLEU, 口径说明)
        ("20k 步 avg", 19.90, "3003 句 beam4"),
        ("100k 步 avg", 23.99, "3003 句 beam4"),
        ("220k 步 avg", 25.00, "3003 句 beam4"),
        ("220k 步 best", 25.45, "3003 句 beam4"),
        ("论文 base", 27.30, "同口径"),
    ],
    "dev": [(105000, 15.96), (110000, 18.18), (115000, 22.08), (120000, 16.76),
            (125000, 22.33), (130000, 21.64), (135000, 19.97), (140000, 19.54),
            (145000, 18.27), (150000, 22.53), (155000, 21.04), (160000, 21.44),
            (165000, 20.70), (170000, 19.95), (175000, 19.41), (180000, 22.01),
            (185000, 22.42), (190000, 22.15), (195000, 21.96), (200000, 16.50),
            (205000, 20.53), (210000, 22.61), (215000, 22.93), (220000, 21.77)],
    "final_3003": [("avg.pt", 25.00), ("best.pt", 25.45), ("avg+best 集成", 25.32)],
    "final_500": [("avg.pt", 25.01), ("best.pt", 25.81), ("soup(avg,best)", 25.35)],
    "paper": 27.30,
    "attn": {"enc": [0.66, 0.23, 0.33, 0.31, 0.53, 0.44],
             "dec": [0.33, 0.25, 0.26, 0.20, 0.21, 0.27]},   # step 220000 实测
    "len": [("REF", 18.3, 0), ("best.pt", 18.3, 10), ("avg.pt", 19.0, 12)],
    # 《Attention Is All You Need》Table 2 的 EN-DE 列（BLEU）
    # Deep-Att + PosUnk / + Ensemble 两行原表未报 EN-DE，故不列入
    "sota": [("ByteNet", 23.75),
             ("GNMT + RL", 24.60),
             ("ConvS2S", 25.16),
             ("MoE", 26.03),
             ("GNMT + RL Ensemble", 26.30),
             ("ConvS2S Ensemble", 26.36)],
    "cost": {"token_b": 49.3, "token_paper_b": 50.0, "vram": 10.9, "vram_total": 24.0,
             "hours": 7.66, "params_m": 63.08, "toks_per_s": 323},
}


# ------------------------------------------------------------------ 图 1 里程碑
def fig_milestone(data, out):
    labels = [x[0] for x in data]
    vals = [x[1] for x in data]
    colors = [C_BLUE, C_BLUE, C_BLUE, C_INDIGO, "#D9B3B3"]
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    bars = ax.barh(labels[::-1], vals[::-1], color=colors[::-1], height=0.55)
    for b, v in zip(bars, vals[::-1]):
        ax.text(v + 0.18, b.get_y() + b.get_height() / 2, f"{v:.2f}",
                va="center", ha="left", fontsize=11,
                color=C_RED if v == vals[-1] else C_TEXT)
    ax.set_xlim(15, 29.5)
    ax.set_xlabel("BLEU (newstest2014, sacrebleu 13a, beam=4)")
    ax.set_title("训练里程碑：BLEU 随训练量推进", loc="left", color=C_TEXT, pad=12)
    tidy(ax)
    ax.grid(axis="x", color="#EDF1F5")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "01_milestones.png"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 图 2 dev 曲线
def fig_dev(data, out, final_best=25.45):
    steps = [p[0] / 1000 for p in data]
    bleus = [p[1] for p in data]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    # 200 句样本的抽样噪声带：±1.5 BLEU 是二项分布下单次评测的典型波动
    ax.fill_between([min(steps), max(steps)], 22.93 - 1.5, 22.93 + 1.5,
                    color="#E8EEF7", zorder=0)
    ax.plot(steps, bleus, "-o", color=C_BLUE, lw=1.8, ms=4.5, mfc="white",
            mew=1.4, zorder=3, label="训练中 dev BLEU（200 句, beam=2）")
    imax = max(range(len(bleus)), key=lambda i: bleus[i])
    ax.annotate(f"峰值 {bleus[imax]:.2f} @{int(steps[imax])}k",
                xy=(steps[imax], bleus[imax]), xytext=(steps[imax] - 28, bleus[imax] + 1.3),
                fontsize=9.5, color=C_RED,
                arrowprops=dict(arrowstyle="-", color=C_RED, lw=0.9))
    ax.axhline(final_best, ls="--", lw=1.2, color=C_TEAL)
    ax.text(max(steps), final_best + 0.28, f"同一权重全量评测 {final_best:.2f}",
            ha="right", fontsize=9.5, color=C_TEAL)
    ax.text(min(steps) + 1, 22.93 + 1.65, "±1.5 抽样噪声带", fontsize=8.5, color=C_GRAY)
    ax.set_ylim(14, 26.5)
    ax.set_xlabel("训练步数 (k)")
    ax.set_ylabel("BLEU")
    ax.set_title("dev 曲线为什么不能用来选点：200 句的抖动就有 ±1.5",
                 loc="left", pad=12)
    tidy(ax)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "02_dev_curve.png"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 图 3 方案对比
def fig_final(d3003, d500, paper, out):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0),
                             gridspec_kw={"width_ratios": [1.15, 1]})

    ax = axes[0]
    labels = [x[0] for x in d3003]
    vals = [x[1] for x in d3003]
    bars = ax.bar(labels, vals, color=[C_BLUE, C_INDIGO, C_GRAY], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}",
                ha="center", fontsize=10.5, color=C_TEXT, fontweight="medium")
    ax.axhline(paper, ls="--", lw=1.2, color=C_RED)
    ax.text(0.02, paper + 0.15, f"论文 base {paper:.1f}", color=C_RED, fontsize=9)
    ax.set_ylim(24, 28.2)
    ax.set_ylabel("BLEU")
    ax.set_title("全量 3003 句", loc="left", pad=10)
    tidy(ax)

    ax = axes[1]
    labels = [x[0] for x in d500]
    vals = [x[1] for x in d500]
    bars = ax.bar(labels, vals, color=[C_BLUE, C_INDIGO, C_TEAL], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}",
                ha="center", fontsize=10.5, color=C_TEXT, fontweight="medium")
    ax.set_ylim(24, 28.2)   # 与左图同尺度，避免视觉上把差异放大
    ax.set_ylabel("BLEU")
    ax.set_title("前 500 句（soup 只测了这一档）", loc="left", pad=10)
    tidy(ax)

    fig.suptitle("同源 checkpoint 的三种合并方式，都没有超过单模型 best",
                 x=0.012, ha="left", fontsize=13.5, color=C_TEXT, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "03_final_compare.png"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 图 4 注意力熵
def fig_attn(attn, out):
    layers = list(range(1, len(attn["enc"]) + 1))
    x = range(len(layers))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.bar([i - w / 2 for i in x], attn["enc"], width=w, color=C_BLUE, label="编码器自注意力")
    ax.bar([i + w / 2 for i in x], attn["dec"], width=w, color=C_TEAL, label="解码器交叉注意力")
    ax.axhline(1.0, ls="-", lw=1.4, color=C_RED)
    ax.text(len(layers) - 0.45, 1.008, "1.00 = 完全均匀平均（塌缩）",
            ha="right", va="bottom", fontsize=9, color=C_RED)
    ax.axhline(0.95, ls=":", lw=1.0, color=C_GRAY)
    ax.text(0.55, 0.938, "0.95 警戒线", ha="left", va="top",
            fontsize=8.5, color=C_GRAY)
    for i, (a, b) in enumerate(zip(attn["enc"], attn["dec"])):
        ax.text(i - w / 2, a + 0.02, f"{a:.2f}", ha="center", fontsize=8, color=C_TEXT)
        ax.text(i + w / 2, b + 0.02, f"{b:.2f}", ha="center", fontsize=8, color=C_TEXT)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"第 {i} 层" for i in layers])
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("注意力熵", fontsize=10, rotation=0, labelpad=16, va="center")
    ax.yaxis.set_label_coords(-0.125, 0.5)
    ax.set_title("注意力健康度：各层都远离 1.00，没有退化成均匀平均", loc="left", pad=12)
    tidy(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "04_attention_entropy.png"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 图 5 训练成本
def fig_cost(c, out):
    fig, ax = plt.subplots(figsize=(8.6, 3.2))
    rows = [
        ("训练 token 量", c["token_b"] / c["token_paper_b"],
         f'{c["token_b"]:.1f} 亿（论文 {c["token_paper_b"]:.0f} 亿的 98.6%）'),
        ("显存峰值", c["vram"] / c["vram_total"],
         f'{c["vram"]:.1f} GB / 24 GB（45%）'),
    ]
    for i, (name, ratio, note) in enumerate(rows):
        y = 1 - i
        ax.barh(y, 1.0, color="#EDF1F5", height=0.40)
        ax.barh(y, ratio, color=C_BLUE, height=0.40)
        ax.text(-0.03, y, name, ha="right", va="center", fontsize=10.5, color=C_TEXT)
        ax.text(1.04, y, note, ha="left", va="center", fontsize=10, color=C_TEXT)
    ax.set_xlim(-0.40, 1.0)
    ax.set_ylim(-0.65, 1.65)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.grid(False)
    fig.text(0.02, 0.97,
             f'单卡 RTX 4090 · 63.08M 参数 · {c["hours"]:.1f} 小时 · {c["toks_per_s"]} tok/s',
             ha="left", va="top", fontsize=13, color=C_TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(os.path.join(out, "05_cost.png"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 图 6 长度
def fig_len(data, out):
    labels = [x[0] for x in data]
    means = [x[1] for x in data]
    over = [x[2] for x in data]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    bars = ax.bar(labels, means, color=[C_GRAY, C_BLUE, C_INDIGO], width=0.5)
    ax.axhline(means[0], ls="--", lw=1.0, color=C_GRAY, zorder=0)
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.45, f"{m:.1f} 词",
                ha="center", fontsize=9.5, color=C_TEXT)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([f"{l}\n超长句 {o}/3003" if o else f"{l}\n参照" for l, o in zip(labels, over)],
                       fontsize=9)
    ax.set_ylim(0, 21)
    ax.set_ylabel("平均输出长度（词）", rotation=0, labelpad=22, va="center", fontsize=10)
    ax.yaxis.set_label_coords(-0.175, 0.5)
    ax.set_title("输出长度与 REF 基本对齐，没有复读式膨胀", loc="left", pad=12)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "06_length.png"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ loss 曲线
def _loss_curve(ax, loss, compact: bool = False):
    """在 ax 上画 loss：原始记录细线 + 按步距平滑的均值线。

    平滑窗口用「步数」而不是「点数」，因为日志频率会变：
    gate2/20k/full3 是每 200 步一条，220k 是每 400 步一条。
    按点数平滑会让后期被过度压平，产生假的「变稳」印象。
    """
    import numpy as np

    s = np.array([p[0] for p in loss], dtype=float)
    v = np.array([p[1] for p in loss], dtype=float)
    order = np.argsort(s)
    s, v = s[order], v[order]

    ax.plot(s / 1000, v, lw=0.6, color="#C3CAD6", zorder=2,
            label=None if compact else "每条记录")
    half = 5000.0
    lo = np.searchsorted(s, s - half, "left")
    hi = np.searchsorted(s, s + half, "right")
    sm = np.array([v[a:b].mean() for a, b in zip(lo, hi)])
    ax.plot(s / 1000, sm, lw=2.0, color=C_BLUE, zorder=3,
            label=None if compact else "±5k 步滑动平均")

    for x in (20, 100):
        ax.axvline(x, color=C_GRAY, ls=":", lw=0.9, zorder=1)

    ax.annotate(f"{v[0]:.2f}", xy=(s[0] / 1000, v[0]), xytext=(7, 7),
                textcoords="offset points", fontsize=8.5, color=C_GRAY)
    ax.annotate(f"{v[-1]:.2f}", xy=(s[-1] / 1000, v[-1]), xytext=(-6, -12),
                textcoords="offset points", fontsize=8.5, color=C_BLUE,
                ha="right")

    ax.set_xlim(-4, 226)
    ax.set_ylim(2.6, 10.6)
    ax.set_xlabel("训练步数 (k)")
    tidy(ax)
    return s, v, sm


def fig_loss(loss, out):
    fig, ax = plt.subplots(figsize=(9.8, 4.2))
    _loss_curve(ax, loss, compact=False)
    ax.set_ylabel("loss（label smoothing 0.1）")
    ax.set_title("训练 loss 全程：0 → 220000 步", loc="left", pad=12)
    ax.text(101, 9.75, "续训接点", fontsize=8.5, color=C_GRAY)
    tidy(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "07_loss.png"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 汇总板
def fig_dashboard(snap, out, loss=None):
    fig = plt.figure(figsize=(13.6, 8.5))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.24,
                          top=0.842, bottom=0.072, left=0.078, right=0.985,
                          width_ratios=[1.12, 1], height_ratios=[1.06, 1])

    # ---------- 左上：与论文 Table 2 的 SOTA 对比 ----------
    ax1 = fig.add_subplot(gs[0, 0])
    best = dict((k, v) for k, v in snap["final_3003"])["best.pt"]
    rows = [(n, v, "sota") for n, v in snap["sota"]]
    rows.append(("best.pt（本次复现）", best, "ours"))
    rows.append(("Transformer base（论文）", snap["paper"], "paper"))
    rows.sort(key=lambda r: r[1])          # 升序 → barh 里最高的在最上

    names = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    cmap = {"sota": "#B7C0CE", "ours": C_BLUE, "paper": "#DEBFBF"}
    bars = ax1.barh(names, vals, color=[cmap[r[2]] for r in rows], height=0.64)
    for b, v, r in zip(bars, vals, rows):
        if r[2] == "paper":
            col, fw = C_RED, "medium"
        elif r[2] == "ours":
            col, fw = C_BLUE, "medium"
        else:
            col, fw = "#4A5568", "normal"
        ax1.text(v + 0.25, b.get_y() + b.get_height() / 2, f"{v:.2f}",
                 va="center", ha="left", fontsize=8.6, color=col, fontweight=fw)

    ax1.set_xlim(0, 28.6)
    ax1.set_ylim(-0.62, len(rows) - 0.38)
    ax1.set_xticks(range(0, 29, 4))
    ax1.set_title("BLEU", loc="left", fontsize=12.5, pad=10)
    ax1.set_xlabel("newstest2014 EN-DE · beam=4 · sacrebleu 13a", fontsize=8.4)
    ax1.tick_params(axis="y", labelsize=8.3)
    ax1.tick_params(axis="x", labelsize=8.6)
    tidy(ax1)
    ax1.grid(axis="x", color="#EDF1F5")
    ax1.grid(axis="y", visible=False)

    # ---------- 右上：注意力熵 ----------
    ax2 = fig.add_subplot(gs[0, 1])
    lay = list(range(1, 7))
    w = 0.36
    ax2.bar([i - w / 2 for i in lay], snap["attn"]["enc"], width=w,
            color=C_BLUE, label="编码器自注意力")
    ax2.bar([i + w / 2 for i in lay], snap["attn"]["dec"], width=w,
            color=C_TEAL, label="解码器交叉注意力")
    for i, (a, b) in enumerate(zip(snap["attn"]["enc"], snap["attn"]["dec"])):
        ax2.text(i + 1 - w / 2, a + 0.028, f"{a:.2f}", ha="center",
                 fontsize=7.4, color=C_TEXT)
        ax2.text(i + 1 + w / 2, b + 0.028, f"{b:.2f}", ha="center",
                 fontsize=7.4, color=C_TEAL)
    ax2.axhline(1.0, color=C_RED, lw=1.3, zorder=1)
    ax2.text(6.62, 1.015, "1.00 = 均匀平均（塌缩）", ha="right", va="bottom",
             fontsize=7.3, color=C_RED)
    ax2.axhline(0.95, ls=":", lw=1.0, color=C_GRAY, zorder=1)
    ax2.text(0.52, 0.932, "0.95 警戒", ha="left", va="top",
             fontsize=7.1, color=C_GRAY)
    ax2.set_xticks(lay)
    ax2.set_xticklabels([str(i) for i in lay], fontsize=8.5)
    ax2.set_xlim(0.45, 6.7)
    ax2.set_ylim(0, 1.17)
    ax2.set_xlabel("层", fontsize=8.5)
    ax2.set_ylabel("注意力熵", fontsize=8.2, rotation=0, labelpad=18, va="center")
    ax2.yaxis.set_label_coords(-0.132, 0.5)
    ax2.set_title("注意力熵（1.00 = 塌缩）", loc="left", fontsize=12.5, pad=10)
    tidy(ax2)
    ax2.legend(loc="upper left", frameon=False, fontsize=7.6, ncol=2,
               handlelength=1.1, columnspacing=1.2)

    # ---------- 左下：训练 loss ----------
    ax3 = fig.add_subplot(gs[1, 0])
    if loss:
        _loss_curve(ax3, loss, compact=True)
        top = int(max(p[0] for p in loss) / 1000)
        ax3.set_ylabel("loss", fontsize=9.5, rotation=0, labelpad=14, va="center")
        ax3.yaxis.set_label_coords(-0.065, 0.5)
        ax3.set_title(f"训练 loss（0 → {top}k 步）", loc="left", fontsize=12.5, pad=10)
    else:
        ax3.text(0.5, 0.5, "未提供 --log，无法绘制", ha="center", va="center",
                 fontsize=10, color=C_GRAY, transform=ax3.transAxes)
        ax3.set_xticks([])
        ax3.set_yticks([])
        ax3.set_title("训练 loss", loc="left", fontsize=12.5, pad=10)

    # ---------- 右下：输出长度 ----------
    ax4 = fig.add_subplot(gs[1, 1])
    l4 = [x[0] for x in snap["len"]]
    v4 = [x[1] for x in snap["len"]]
    o4 = [x[2] for x in snap["len"]]
    bars = ax4.bar(l4, v4, color=[C_GRAY, C_BLUE, C_INDIGO], width=0.46)
    ax4.axhline(v4[0], ls="--", lw=1.0, color=C_GRAY, zorder=0)
    for b, m in zip(bars, v4):
        ax4.text(b.get_x() + b.get_width() / 2, m + 0.35, f"{m:.1f} 词",
                 ha="center", fontsize=9.5, color=C_TEXT)
    ax4.set_xticks(range(len(l4)))
    ax4.set_xticklabels([f"{n}\n{'参照' if o == 0 else f'超长句 {o}/3003'}"
                         for n, o in zip(l4, o4)], fontsize=9)
    ax4.set_ylim(0, 21)
    ax4.set_title("输出长度（词）与 REF 对齐", loc="left", fontsize=12.5, pad=10)
    tidy(ax4)

    fig.suptitle("transformer 机器翻译：WMT14 英德数据集",
                 x=0.012, ha="left", fontsize=15.5, y=0.975)
    fig.text(0.012, 0.923,
             "63.08M 参数 · 6 层 / d_model=512 / 8 头 / Pre-LN · 220k 步 · "
             "49.3 亿 token · 单卡 RTX 4090",
             ha="left", fontsize=9.5, color=C_GRAY)
    fig.savefig(os.path.join(out, "00_dashboard.png"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="把训练/评测结果画成图")
    ap.add_argument("--log", nargs="*", default=[], help="nmt_v3.py 训练日志（可多个）")
    ap.add_argument("--eval", nargs="*", default=[], help="eval_*.txt（可多个）")
    ap.add_argument("--out", default="viz")
    ap.add_argument("--no-dashboard", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    snap = SNAP
    loss_pts = None
    if args.log:
        d = parse_logs(args.log)
        print(f"[log] loss={len(d['loss'])} 点  dev={len(d['dev'])} 点  "
              f"probe={len(d['probe'])} 点  attn={len(d['attn'])} 点")
        # dev 图沿用 100k 之后那一段（200 句 / beam=2），前 100k 的评测点太少且噪声更大
        dev_tail = [p for p in d["dev"] if p[0] >= 100000]
        if dev_tail:
            snap = dict(snap, dev=dev_tail)
        if d["attn"]:
            snap = dict(snap, attn={"enc": d["attn"][-1][1], "dec": d["attn"][-1][2]})
        if d["loss"]:
            loss_pts = d["loss"]
            fig_loss(loss_pts, args.out)
            print("[out] 07_loss.png  "
                  f"（{loss_pts[0][0]} → {loss_pts[-1][0]} 步）")

    ev = parse_eval_txt(args.eval) if args.eval else []
    if ev:
        print("[eval] " + "  ".join(f"{n}={b:.2f}(n={c})" for n, b, c in ev))

    fig_milestone(snap["milestone"], args.out)
    fig_dev(snap["dev"], args.out)
    fig_final(snap["final_3003"], snap["final_500"], snap["paper"], args.out)
    fig_attn(snap["attn"], args.out)
    fig_cost(snap["cost"], args.out)
    fig_len(snap["len"], args.out)
    if not args.no_dashboard:
        fig_dashboard(snap, args.out, loss=loss_pts)
    print(f"[done] 输出目录：{os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
