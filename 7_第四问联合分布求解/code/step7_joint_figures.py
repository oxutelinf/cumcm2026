# -*- coding: utf-8 -*-
"""step7:两个联合分布的逐日参数演化图(风格对齐 fig_evol_*)。

每对一个 2x2 图:
  (a) copula 主参数:rho(gauss/t)或 theta(clayton/gumbel/frank);
  (b) copula 次参数:t 族为自由度 nu,单参数族为 Kendall tau;
  (c) 电价残差边际 t 族:自由度 nu(左)+ 尺度 sigma(右, 元/kWh);
  (d) 配对变量边际:负载 t 族 nu/σ(kW) 或 光伏 norm 族 mu(参考线1)/σ。
拟合第 t 天只用 t-1 日及之前残差(扩展窗口,段级池化)。

输出:figures/fig_joint_evol_price_load.png、fig_joint_evol_price_pv.png
复现:python code/step7_joint_figures.py(需先跑 step5/step6)
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import RESULTS, FIGURES, BLUE, RED, PURPLE, save_fig, setup_style

setup_style()

PAIR_META = {
    "price_load": ("fig_joint_evol_price_load",
                   "电价-负载残差联合分布参数逐日演化"),
    "price_pv": ("fig_joint_evol_price_pv",
                 "电价-光伏残差联合分布参数逐日演化"),
}

NU_CAP = 100.0        # 自由度无尾部证据时 MLE 收敛到 1e8+ 量级(近正态),图上截断


def month_axis(ax):
    ticks = pd.date_range("2025-02-01", "2025-12-01", freq="2MS")
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m月"))
    ax.set_xlim(pd.Timestamp("2025-01-07"), pd.Timestamp("2026-01-03"))


def _ylim_feb(series, ax, pad_frac=0.08):
    """量程按 2 月起的稳健分位(p0.5-p99.5)截尾,1 月小窗口断线如实保留。"""
    v = series[series.index >= "2025-02-01"].to_numpy()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return
    lo, hi = np.quantile(v, [0.005, 0.995])
    pad = pad_frac * (hi - lo if hi > lo else max(abs(hi), 1e-6))
    ax.set_ylim(lo - pad, hi + pad)


def _panel(ax, title, ylabel_left, color_l=BLUE, ref=None):
    ax.set_title(title, loc="left", fontsize=11.5, pad=7)
    ax.set_ylabel(ylabel_left, color=color_l)
    ax.tick_params(axis="y", labelcolor=color_l, labelsize=9.5)
    ax.grid(axis="y", color="0.88", lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if ref is not None:
        ax.axhline(ref, color="0.55", lw=0.9, ls=(0, (4, 3)), zorder=1)


def _twin(ax):
    return ax.twinx()


def _style_twin(ax2, ylabel, color):
    ax2.set_ylabel(ylabel, color=color)
    ax2.tick_params(axis="y", labelcolor=color, labelsize=9.5)
    ax2.spines["top"].set_visible(False)


def main():
    df = pd.read_csv(RESULTS / "joint_daily_params.csv")
    df["ts"] = pd.to_datetime(df["date"])
    opt = df[df["fallback"] == 0]

    for pid, (fname, title) in PAIR_META.items():
        s = opt[opt["pair"] == pid].copy()
        cop = s["cop_family"].iloc[0]
        mf1, mf2 = s["mp_family"].iloc[0], s["mo_family"].iloc[0]
        has_rho = bool(s["cop_rho"].notna().any())
        fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.2),
                                 constrained_layout=True)
        axA, axB, axC, axD = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

        # (a) copula 主参数
        if has_rho:
            axA.plot(s["ts"], s["cop_rho"], color=BLUE, lw=1.6)
            _panel(axA, f"(a) {cop}: 相依参数 ρ", "ρ", BLUE, ref=0.0)
            _ylim_feb(pd.Series(s["cop_rho"].to_numpy(), index=s["ts"]), axA)
        else:
            axA.plot(s["ts"], s["cop_theta"], color=BLUE, lw=1.6)
            _panel(axA, f"(a) {cop}: 相依参数 θ", "θ", BLUE, ref=0.0)
            _ylim_feb(pd.Series(s["cop_theta"].to_numpy(), index=s["ts"]), axA)

        # (b) copula 次参数:nu(t 族, >=100 截于 100)或 tau(单参数族)
        if s["cop_nu"].notna().any():
            nu = s["cop_nu"].clip(upper=NU_CAP)
            cap_note = "(≥100 截于 100)" if (s["cop_nu"] > NU_CAP).any() else ""
            axB.plot(s["ts"], nu, color=PURPLE, lw=1.6)
            _panel(axB, f"(b) t copula: 自由度 ν {cap_note}", "ν", PURPLE)
            _ylim_feb(pd.Series(nu.to_numpy(), index=s["ts"]), axB)
        else:
            axB.plot(s["ts"], s["tau"], color=PURPLE, lw=1.6)
            _panel(axB, "(b) Kendall τ(由 θ 闭式给出)", "τ", PURPLE, ref=0.0)
            _ylim_feb(pd.Series(s["tau"].to_numpy(), index=s["ts"]), axB)

        # (c) 电价残差边际 t 族:nu 左轴 + sigma 右轴
        nu_c = s["mp_df"].clip(upper=NU_CAP)
        cap_c = "(≥100 截于 100)" if (s["mp_df"] > NU_CAP).any() else ""
        axC.plot(s["ts"], nu_c, color=BLUE, lw=1.6, label="自由度 ν")
        _panel(axC, f"(c) 电价残差边际 {mf1}: ν 与 σ {cap_c}", "自由度 ν", BLUE)
        a2 = _twin(axC)
        a2.plot(s["ts"], s["mp_sigma"], color=RED, lw=1.6, label="尺度 σ")
        _style_twin(a2, "尺度 σ (元/kWh)", RED)
        _ylim_feb(pd.Series(nu_c.to_numpy(), index=s["ts"]), axC)
        h1, l1 = axC.get_legend_handles_labels()
        h2, l2 = a2.get_legend_handles_labels()
        axC.legend(h1 + h2, l1 + l2, fontsize=9, loc="upper right",
                   frameon=False)

        # (d) 配对变量边际
        if pid == "price_load":
            nu_d = s["mo_df"].clip(upper=NU_CAP)
            cap_d = "(≥100 截于 100)" if (s["mo_df"] > NU_CAP).any() else ""
            axD.plot(s["ts"], nu_d, color=BLUE, lw=1.6, label="自由度 ν")
            _panel(axD, f"(d) 负载残差边际 {mf2}: ν 与 σ {cap_d}",
                   "自由度 ν", BLUE)
            a2 = _twin(axD)
            a2.plot(s["ts"], s["mo_sigma"], color=RED, lw=1.6, label="尺度 σ")
            _style_twin(a2, "尺度 σ (kW)", RED)
            _ylim_feb(pd.Series(nu_d.to_numpy(), index=s["ts"]), axD)
        else:
            axD.plot(s["ts"], s["mo_mu"], color=BLUE, lw=1.6, label="位置 μ")
            _panel(axD, f"(d) 光伏相对残差边际 {mf2}: μ 与 σ",
                   "位置 μ (实际/预报)", BLUE, ref=1.0)
            a2 = _twin(axD)
            a2.plot(s["ts"], s["mo_sigma"], color=RED, lw=1.6, label="尺度 σ")
            _style_twin(a2, "尺度 σ", RED)
            _ylim_feb(pd.Series(s["mo_mu"].to_numpy(), index=s["ts"]), axD)
        h1, l1 = axD.get_legend_handles_labels()
        h2, l2 = a2.get_legend_handles_labels()
        axD.legend(h1 + h2, l1 + l2, fontsize=9, loc="upper right",
                   frameon=False)

        for ax in (axA, axB, axC, axD):
            month_axis(ax)
        axA.set_xlabel("")
        axB.set_xlabel("")
        axC.set_xlabel("")
        axD.set_xlabel("优化日 (2025 年)", fontsize=10.5)
        fig.suptitle(f"{title}(拟合第 t 天只用 t-1 日及之前残差;"
                     f"copula={cop},边际族 {mf1}/{mf2} 固定)",
                     x=0.01, ha="left", fontsize=11)
        save_fig(fig, fname)

        # 控制台摘要
        print(f"\n[{pid}] {fname} ({cop})")
        for c, nm in (("cop_rho", "ρ"), ("cop_theta", "θ"), ("cop_nu", "ν"),
                      ("tau", "τ"), ("mp_sigma", "电价σ"),
                      ("mo_sigma", "配对σ"), ("mp_df", "电价ν"),
                      ("mo_df", "配对ν"), ("mo_mu", "配对μ")):
            if c in s and s[c].notna().any():
                q = s[c].quantile([0.1, 0.5, 0.9])
                print(f"  {nm}: p10={q.iloc[0]:.4g} 中位={q.iloc[1]:.4g} "
                      f"p90={q.iloc[2]:.4g}")

    print(f"\nstep7_joint_figures 完成 -> {FIGURES}")


if __name__ == "__main__":
    main()

