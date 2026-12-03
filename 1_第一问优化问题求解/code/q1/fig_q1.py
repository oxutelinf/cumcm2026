# -*- coding: utf-8 -*-
"""问题 1 结果图（两张分图，各讲一件事，不堆多序列多轴）

图 1 调度决策: 购电/放电正条堆叠 + 充电负条，仅决策变量（电价/负载/光伏背景见 EDA fig1）
图 2 储能状态: SOC 轨迹 + 上下限 + 6000 基准线

风格与 01_eda_figures.py 一致: 宋体+Times, 9pt, 刻度朝内, y 向浅网格,
无面板字母, 中文短标题, 仅 PNG 300dpi, 全宽 15cm。
输入: results/q1_dispatch.csv (solve_q1.py 产出)
输出: figures/{fig_q1_dispatch.png, fig_q1_soc.png}
复现: python PKG/code/q1/fig_q1.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]           # PKG/
SRC = ROOT / "results" / "q1_dispatch.csv"
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": ["Times New Roman", "SimSun", "STZhongsong", "DejaVu Serif"],
    "axes.unicode_minus": False,
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "legend.frameon": False,
})

W_FULL = 15 / 2.54

C_BUY = "#7FA3C4"   # 购电: 浅板岩蓝
C_DIS = "#B4442E"   # 放电: 砖红
C_CHA = "#9C9C9C"   # 充电: 灰
C_SOC = "#4C6E91"   # SOC: 板岩蓝

df = pd.read_csv(SRC)
n = len(df)
xc = (np.arange(n) + 0.5) / 6.0          # 段中心时刻/h
buy = df["buy_kW"].to_numpy()
dis = df["discharge_kW"].to_numpy()
cha = df["charge_kW"].to_numpy()
soc = np.concatenate([[6000.0], df["SOC_kWh"].to_numpy()])
xs = np.arange(n + 1) / 6.0               # SOC 折线横轴 0..24

# ---- 图 1: 调度决策 ----
fig, ax = plt.subplots(figsize=(W_FULL, 2.9), constrained_layout=True)
ax.bar(xc, buy, width=1 / 6 * 0.92, color=C_BUY, label="购电功率")
ax.bar(xc, dis, width=1 / 6 * 0.92, bottom=buy, color=C_DIS, label="储能放电功率")
ax.bar(xc, -cha, width=1 / 6 * 0.92, color=C_CHA, label="储能充电功率")
ax.axhline(0, color="0.4", lw=0.6)
ax.set_ylabel("功率/kW")
ax.set_xlabel("时刻/h")
ax.set_xlim(0, 24)
ax.set_xticks(range(0, 25, 2))
ax.set_ylim(-5600, 9200)
ax.set_title("微网计划购电与储能充放功率", loc="left")
ax.grid(axis="y", color="0.88", lw=0.5)
ax.set_axisbelow(True)
ax.legend(loc="upper right", ncols=1, handlelength=1.2, borderaxespad=0.2,
          labelspacing=0.35)
fig.savefig(OUT / "fig_q1_dispatch.png", dpi=300, facecolor="white")
plt.close(fig)
print(f"[saved] {OUT / 'fig_q1_dispatch.png'}")

# ---- 图 2: SOC 轨迹 ----
fig, ax = plt.subplots(figsize=(W_FULL, 2.6), constrained_layout=True)
ax.plot(xs, soc, color=C_SOC, lw=1.2)
ax.fill_between(xs, 1200, soc, color=C_SOC, alpha=0.12, lw=0)
ax.axhline(6000, color="0.55", lw=0.7, ls=(0, (4, 3)))
ax.axhline(10800, color=C_DIS, lw=0.7, ls=(0, (4, 3)))
ax.axhline(1200, color=C_DIS, lw=0.7, ls=(0, (4, 3)))
ax.text(0.35, 6350, "初始/末值 6000", fontsize=7.5, color="0.35")
ax.text(0.35, 11020, "容量上限 10800", fontsize=7.5, color=C_DIS)
ax.text(17.8, 1560, "容量下限 1200", fontsize=7.5, color=C_DIS)
ax.set_ylabel("储电量/kWh")
ax.set_xlabel("时刻/h")
ax.set_ylim(0, 12100)
ax.set_yticks([0, 3000, 6000, 9000, 12000])
ax.set_xlim(0, 24)
ax.set_xticks(range(0, 25, 2))
ax.set_title("储能荷电状态轨迹", loc="left")
ax.grid(axis="y", color="0.88", lw=0.5)
ax.set_axisbelow(True)
fig.savefig(OUT / "fig_q1_soc.png", dpi=300, facecolor="white")
plt.close(fig)
print(f"[saved] {OUT / 'fig_q1_soc.png'}")
