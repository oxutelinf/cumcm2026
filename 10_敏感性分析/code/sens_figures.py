# -*- coding: utf-8 -*-
"""敏感性可视化四组图,落 可视化/ png+pdf,风格与 q2_先选型 make_figures 一致。

fig1 费用响应:版本一 SAA 目标值 / 真实总费用 / oracle 下界 随 E0;
fig2 费用分解:版本一 计划购电费 | 紧急购电费 两面板随 E0;
fig3 电量响应:版本一 紧急购电量 | 弃光电量 两面板随 E0;
fig4 不确定性代价:版本一总费用对 oracle 的绝对差 | 相对差 两面板随 E0。

数据:results/sens_summary.csv(sens_collect.py 产出)。
复现:python code/sens_figures.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
OUT = PKG / "可视化"
OUT.mkdir(exist_ok=True)

BLUE, RED, GRAY = "#4C86C6", "#B5493B", "#666666"
INK, GRID = "#1a1a1a", "#d9d9d9"
E0_BASE = 6000


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#888888",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "figure.dpi": 110,
        "savefig.dpi": 300,
    })
    return plt


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"  图已落盘: 可视化/{name}.png/.pdf", flush=True)


def deco(ax, title):
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("日循环首末 SOC 约束 $E_0$ (kWh)")
    ax.axvline(E0_BASE, color=GRAY, lw=0.9, ls=":")


def main():
    plt = setup()
    df = pd.read_csv(PKG / "results" / "sens_summary.csv").sort_values("e0")
    x = df["e0"].to_numpy(float)
    stats = {}

    # ---- fig1 费用响应 ----
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(x, df["v1_saa_obj"] / 1e4, "-o", color=RED, ms=4, lw=1.4,
            label="版本一 SAA 目标值")
    ax.plot(x, df["v1_total"] / 1e4, "-s", color=BLUE, ms=4, lw=1.4,
            label="版本一 真实总费用")
    ax.plot(x, df["ora_obj"] / 1e4, "--^", color=GRAY, ms=4, lw=1.3,
            label="oracle 完美预见下界")
    deco(ax, "版本一全年费用随 $E_0$ 的响应")
    ax.set_ylabel("全年费用 (万元)")
    ax.legend(frameon=False)
    save(fig, "fig1_费用响应")

    # ---- fig2 费用分解 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    axes[0].plot(x, df["v1_plan_cost"] / 1e4, "-o", color=BLUE, ms=4, lw=1.4)
    deco(axes[0], "计划购电费")
    axes[0].set_ylabel("计划购电费 (万元)")
    axes[1].plot(x, df["v1_emerg_cost"] / 1e4, "-o", color=RED, ms=4, lw=1.4)
    deco(axes[1], "紧急购电费")
    axes[1].set_ylabel("紧急购电费 (万元)")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig2_费用分解")

    # ---- fig3 电量响应 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    axes[0].plot(x, df["v1_u_kwh"] / 1e4, "-o", color=RED, ms=4, lw=1.4)
    deco(axes[0], "紧急购电量")
    axes[0].set_ylabel("紧急购电量 (万kWh)")
    axes[1].plot(x, df["v1_w_kwh"] / 1e4, "-o", color=BLUE, ms=4, lw=1.4)
    deco(axes[1], "弃光电量")
    axes[1].set_ylabel("弃光电量 (万kWh)")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig3_电量响应")

    # ---- fig4 不确定性代价 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    axes[0].plot(x, df["v1_gap_ora"] / 1e4, "-o", color=RED, ms=4, lw=1.4)
    deco(axes[0], "不确定性代价(绝对)")
    axes[0].set_ylabel("版本一总费用 $-$ oracle (万元)")
    axes[1].plot(x, df["v1_gap_ora_pct"], "-o", color=INK, ms=4, lw=1.4)
    deco(axes[1], "不确定性代价(相对)")
    axes[1].set_ylabel("相对 oracle 下界 (%)")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig4_不确定性代价")

    # ---- figure_stats.json:文档引用的关键统计量 ----
    base = df[df["e0"] == E0_BASE].iloc[0]
    stats["e0_grid"] = [int(v) for v in x]
    stats["v1_total_spread"] = float(df["v1_total"].max() - df["v1_total"].min())
    for col, key in [("v1_saa_obj", "v1_saa"), ("v1_total", "v1_total"),
                     ("v1_plan_cost", "v1_plan"), ("v1_emerg_cost", "v1_emerg"),
                     ("v1_u_kwh", "v1_u"), ("v1_w_kwh", "v1_w"),
                     ("ora_obj", "ora")]:
        stats[key] = {int(r.e0): float(getattr(r, col)) for r in df.itertuples()
                      if not pd.isna(getattr(r, col))}
        stats[f"{key}_base"] = float(getattr(base, col))
        lo_i, hi_i = df[col].idxmin(), df[col].idxmax()
        stats[f"{key}_min"] = {"e0": float(df.loc[lo_i, "e0"]),
                               "val": float(df.loc[lo_i, col])}
        stats[f"{key}_max"] = {"e0": float(df.loc[hi_i, "e0"]),
                               "val": float(df.loc[hi_i, col])}
    with open(OUT / "figure_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    print("  统计落盘: 可视化/figure_stats.json")


if __name__ == "__main__":
    main()
