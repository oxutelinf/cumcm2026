# -*- coding: utf-8 -*-
"""胜率门控阈值敏感性折线图(S=50 五档扫描,数据源 q3_先选型/results/对照表.csv)。

复现:python 阈值敏感性折线.py   (输出 阈值敏感性折线.png/.pdf 到本目录)
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "q3_先选型" / "results" / "对照表.csv"

INK, GRID = "#1a1a1a", "#d9d9d9"
BLUE, RED = "#4C86C6", "#B5493B"   # 已过 validate_palette 六检

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "font.size": 10.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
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

df = pd.read_csv(SRC, encoding="utf-8-sig")
df = df[(df["S"] == 50) & df["方案"].str.contains(r"先选型\+门控")].sort_values("p_thres")
p = df["p_thres"].to_numpy(float)
y = df["实际结算_万"].to_numpy(float)

fig, ax = plt.subplots(figsize=(5.6, 3.4))
ax.plot(p, y, "-o", color=BLUE, lw=1.6, ms=5.5, zorder=3)

# 定档 0.85 高亮
i = int(abs(p - 0.85).argmin())
ax.plot(p[i], y[i], "o", color=RED, ms=8, zorder=4)
ax.annotate("定档 0.85", (p[i], y[i]), textcoords="offset points",
            xytext=(0, -16), ha="center", color=RED, fontsize=9.5)

for j, (xi, yi) in enumerate(zip(p, y)):
    dx = 14 if j == 0 else 0   # 首点右移,防止数字碰轴
    ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points",
                xytext=(dx, 7), ha="center", color=INK, fontsize=9)

ax.set_xlabel("阈值 $p$")
ax.set_ylabel("全年实际结算费用（万元）")
ax.set_xticks(p)
ax.set_ylim(1346.7, 1348.05)

fig.savefig(HERE / "阈值敏感性折线.png", bbox_inches="tight")
fig.savefig(HERE / "阈值敏感性折线.pdf", bbox_inches="tight")
print("已落盘:", HERE / "阈值敏感性折线.png")
