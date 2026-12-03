# -*- coding: utf-8 -*-
"""step4:三变量分布参数逐日演化图(参考 q2_分布/fig_mu_sigma_evolution 风格)。

每变量一张图,面板随选族自适应,画该族自己的参数:
  e_load  t 族    -> [自由度 ν, 位置参数 μ, 尺度参数 σ]
  e_price t 族    -> [自由度 ν, 位置参数 μ, 尺度参数 σ]
  r_pv    norm 族 -> [位置参数 μ(参考线 1), 尺度参数 σ]
每面板 24 条逐小时演化线(淡)+ 24 小时中位线(粗);ecdf/zero 单元无参数,
对应点留空。风格对齐 q1 图家族:白底、浅蓝/砖红、图内左上标题、双月刻度。

输出:figures/fig_evol_{load,price,pv}.png/.pdf
复现:python code/step4_figures.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import RESULTS, FIGURES, BLUE, RED, PURPLE, save_fig

# (变量, 文件名, 图题, [(列, 参数名, 单位, 颜色, 参考线, 显示上限)])
SPEC = [
    ("e_load", "fig_evol_load", "负载残差 t 族分布参数逐日演化",
     [("df", r"自由度 $\nu$", "", PURPLE, None, 100.0),
      ("mu", r"位置参数 $\mu$", "kW", BLUE, 0.0, None),
      ("sigma", r"尺度参数 $\sigma$", "kW", RED, None, None)]),
    ("e_price", "fig_evol_price", "电价残差 t 族分布参数逐日演化",
     [("df", r"自由度 $\nu$", "", PURPLE, None, 100.0),
      ("mu", r"位置参数 $\mu$", "元/kWh", BLUE, 0.0, None),
      ("sigma", r"尺度参数 $\sigma$", "元/kWh", RED, None, None)]),
    ("r_pv", "fig_evol_pv", "光伏相对残差 norm 族分布参数逐日演化",
     [("mu", r"位置参数 $\mu$", "", BLUE, 1.0, None),
      ("sigma", r"尺度参数 $\sigma$", "", RED, None, None)]),
]


def month_axis(ax):
    ticks = pd.date_range("2025-02-01", "2025-12-01", freq="2MS")
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m月"))
    ax.set_xlim(pd.Timestamp("2025-01-07"), pd.Timestamp("2026-01-03"))


def main():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                       "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    df = pd.read_csv(RESULTS / "daily_params.csv")
    df = df[df["method"] == "param"].copy()
    df["ts"] = pd.to_datetime(df["date"])
    df["month"] = df["ts"].dt.strftime("%Y-%m")

    # 月度中位参数表(论文引用口径;ν 不截尾,原值中位)
    mrows = []
    for vkey, *_ in SPEC:
        s = df[df["variable"] == vkey]
        for mo, g in s.groupby("month"):
            row = {"variable": vkey, "month": mo, "n_cells": len(g)}
            for c in ("df", "shape", "mu", "sigma"):
                if g[c].notna().any():
                    row[c] = g[c].median()
            mrows.append(row)
    mdf = pd.DataFrame(mrows)
    for c in ("df", "shape", "mu", "sigma"):
        if c in mdf:
            mdf[c] = mdf[c].round(6)
    mdf.to_csv(RESULTS / "params_monthly.csv", index=False,
               encoding="utf-8-sig")
    print(f"月度中位参数 -> results/params_monthly.csv ({len(mdf)} 行)")

    for vkey, fname, title, panels in SPEC:
        sub = df[df["variable"] == vkey]
        ncol = len(panels)
        fig, axes = plt.subplots(1, ncol,
                                 figsize=(4.6 + 3.0 * ncol, 3.9),
                                 sharex=True)
        axes = np.atleast_1d(axes)
        for ax, (col, pname, unit, color, ref, cap) in zip(axes, panels):
            piv = sub.pivot_table(index="ts", columns="hour", values=col,
                                  dropna=False)
            if cap is not None:
                # ν 无尾部证据时 MLE 收敛到 1e8 量级(近正态),显示截于 cap,
                # csv 保留原值
                piv = piv.clip(upper=cap)
            # 1 月小窗口(n=6 起)参数不收敛,尖刺出画面;量程按 2 月起
            # 的 p0.5-p99.5 截尾,断线如实保留
            v = piv.loc[piv.index >= "2025-02-01"].to_numpy().ravel()
            v = v[np.isfinite(v)]
            lo, hi = np.quantile(v, [0.005, 0.995])
            pad = 0.08 * (hi - lo if hi > lo else max(abs(hi), 1e-6))
            ax.set_ylim(lo - pad, hi + pad)
            ax.plot(piv.index, piv.to_numpy(), color=color, alpha=0.16,
                    lw=0.7, zorder=2)
            med = piv.median(axis=1)
            ax.plot(med.index, med, color=color, lw=1.9, zorder=4,
                    label="24 小时中位")
            ax.plot([], [], color=color, alpha=0.35, lw=1.2,
                    label="逐小时 (24 条)")
            if ref is not None:
                ax.axhline(ref, color="0.55", lw=0.9, ls=(0, (4, 3)),
                           zorder=1, label=f"无偏参考 ({ref:g})")
            ttl = pname + " 的逐日演化" + (
                f"(≥{cap:g} 截于 {cap:g})" if cap is not None else "")
            ax.set_title(ttl, loc="left", fontsize=12.5, pad=8)
            ax.set_ylabel(rf"{pname}/{unit}" if unit else str(pname))
            ax.grid(axis="y", color="0.88", lw=0.6, zorder=0)
            ax.tick_params(labelsize=9.5)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if col == "mu":
                ax.legend(fontsize=9, loc="upper right", frameon=False)
            elif col == "df":
                ax.legend(fontsize=9, loc="upper right", frameon=False)
        month_axis(axes[0])
        fig.suptitle(title + "(拟合第 t 天只用 t-1 日及之前残差)",
                     x=0.01, ha="left", fontsize=11, y=0.98)
        fig.supxlabel("优化日 (2025 年)", fontsize=11, y=0.02)
        fig.tight_layout(w_pad=1.6, rect=(0, 0.04, 1, 0.95))
        save_fig(fig, fname)

        # 控制台摘要(报告素材)
        print(f"\n[{vkey}] {fname}")
        for col, pname, *_ in panels:
            first = sub[sub["date"] == sub["date"].min()][col].median()
            last = sub[sub["date"] == sub["date"].max()][col].median()
            print(f"  {pname}: 首日中位 {first:.4g} -> 末日中位 {last:.4g}")
        if "df" in sub.columns and sub["df"].notna().any():
            q = sub["df"].quantile([.1, .5, .9])
            print(f"  ν 分位数 p10/中位/p90 = {q.iloc[0]:.2f}/"
                  f"{q.iloc[1]:.2f}/{q.iloc[2]:.2f}")

    print(f"\nstep4_figures 完成 -> {FIGURES}")


if __name__ == "__main__":
    main()
