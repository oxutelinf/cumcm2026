# -*- coding: utf-8 -*-
"""可视化六组图(问题4 波动电价重解问题2,版本一),落 可视化/ png+pdf。

fig0 电价环境:左=四典型日附件4 实际电价 vs 附件1 目录电价,
             右=全年 334 天日均实际电价时序 + 目录价参照线;
fig1 运行时长:左=每日求解耗时蓝柱+均值红虚线,右=耗时直方图;
fig2 可行性:左=全年执行层充放散点(上充电/下放电),右=每日计划购电量;
fig3 计划 vs 完美预见:sp 真实结算累计(计划+紧急) vs oracle 累计,
     右图累计费用,标不确定性代价;
fig4 典型日:四典型日 x (充放±, 购电+紧急) 4 行 2 列(执行层);
fig5 逐月:逐月购电量计划(蓝)与紧急(红)堆叠,红字标紧急占比。

数据:data/sp_resched_daily.csv、data/sp_resched_curves.npz、
     结果/checkpoint/{sp,oracle}/day_*.npz、结果/sp_solve_log.csv、
     附件1 目录电价、附件4 实际电价。
复现:python code/make_figures4.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json

import numpy as np
import pandas as pd

from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import q4_common as qc  # noqa: E402

OUT = ROOT / "可视化"
OUT.mkdir(exist_ok=True)

BLUE, RED, GRAY = "#4C86C6", "#B5493B", "#666666"   # 已过 validate_palette 六检
INK, GRID = "#1a1a1a", "#d9d9d9"

TYPICAL = ["2025-03-20", "2025-06-21", "2025-09-23", "2025-12-21"]
TYP_NOTE = {"2025-03-20": "春分·周四", "2025-06-21": "夏至·周六(低负载日)",
            "2025-09-23": "秋分·周二", "2025-12-21": "冬至·周日"}

MSTART = np.cumsum([0, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])  # 2月起
MLAB = [f"{m}月" for m in range(2, 13)]
MONTH = np.repeat(np.arange(2, 13), [28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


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


def style_ax(ax):
    ax.grid(axis="x", visible=False)


def month_axis(ax, n=334):
    ax.set_xlim(0, n)
    ax.set_xticks(MSTART[1:])
    ax.set_xticklabels(MLAB)


def month_axis_slots(ax, n_days=334):
    ax.set_xlim(0, n_days * 144)
    ax.set_xticks(MSTART[1:] * 144)
    ax.set_xticklabels(MLAB)


def load_all():
    cur = np.load(qc.DATA / "sp_resched_curves.npz", allow_pickle=True)
    D = {"date": [str(x) for x in cur["date"]],
         "g": np.array(cur["g"], float), "c": np.array(cur["c"], float),
         "d": np.array(cur["d"], float), "u": np.array(cur["u"], float),
         "sp": pd.read_csv(qc.DATA / "sp_resched_daily.csv"),
         "log": pd.read_csv(qc.RES / "sp_solve_log.csv"),
         "price_cat": qc.load_price()}
    pdates, Pact = qc.load_price_actual()
    ppos = {d: i for i, d in enumerate(pdates)}
    D["price_act"] = Pact[[ppos[d] for d in D["date"]]]
    for key, sub in (("spck", "sp"), ("ora", "oracle")):
        zs = [np.load(qc.CKPT / sub / f"day_{k:03d}.npz", allow_pickle=True)
              for k in range(334)]
        D[f"{key}_date"] = [str(z["date"]) for z in zs]
        D[f"{key}_g"] = np.array([np.asarray(z["Pb"], float) for z in zs])
    return D


# ---------------- fig0 电价环境 ----------------
def fig0(plt, D):
    pcat, pact = D["price_cat"], D["price_act"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8),
                                 gridspec_kw={"width_ratios": [1.35, 1]})
    t = np.arange(1, 145) * 10 / 60.0
    a1.plot(t, pcat, color=GRAY, lw=1.3, label="目录电价(附件1)")
    for ds, cc in zip(TYPICAL, [BLUE, RED, "#3E9A6C", "#8A63B8"]):
        k = D["date"].index(ds)
        a1.plot(t, pact[k], color=cc, lw=0.9, alpha=0.85,
                label=f"实际电价 {ds[5:]}")
    a1.set_xlabel("时刻 (h)")
    a1.set_ylabel("电价 (元/kWh)")
    a1.set_title("典型日实际电价 vs 目录电价")
    a1.set_xticks(range(0, 25, 4))
    a1.legend(frameon=False, ncols=2, loc="upper left")
    style_ax(a1)

    day_mean = pact.mean(axis=1)
    mu = day_mean.mean()
    a2.plot(np.arange(len(day_mean)), day_mean, color=BLUE, lw=1.1,
            zorder=3, label="日均实际电价")
    a2.axhline(mu, color=RED, ls="--", lw=1.2,
               label=f"全年均值 {mu:.3f}")
    a2.axhline(pcat.mean(), color=GRAY, ls=":", lw=1.2,
               label=f"目录均价 {pcat.mean():.3f}")
    a2.set_xlabel("优化日序(2025-02-01 起)")
    a2.set_ylabel("电价 (元/kWh)")
    a2.set_title("全年日均实际电价(波动电价环境)")
    a2.legend(frameon=False, loc="upper right")
    style_ax(a2)
    month_axis(a2)
    save(fig, "fig0_电价环境")
    return {"day_mean_avg": float(mu), "cat_avg": float(pcat.mean()),
            "day_mean_min": float(day_mean.min()),
            "day_mean_max": float(day_mean.max())}


# ---------------- fig1 运行时长 ----------------
def fig1(plt, D):
    t = D["log"]["solve_s"].to_numpy()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8),
                                 gridspec_kw={"width_ratios": [1.7, 1]})
    a1.bar(np.arange(len(t)), t, width=0.85, color=BLUE, zorder=3)
    mu = t.mean()
    a1.axhline(mu, color=RED, ls="--", lw=1.4, zorder=4)
    a1.annotate(f"均值 {mu:.3f} s", xy=(len(t) * 0.985, mu),
                xytext=(0, 5), textcoords="offset points",
                ha="right", color=RED, fontsize=10)
    a1.set_xlabel("优化日序(2025-02-01 起)")
    a1.set_ylabel("单日求解耗时 (s)")
    a1.set_title("逐日求解耗时:联合抽样+价格随行割平面 LP")
    style_ax(a1)
    month_axis(a1)

    a2.hist(t, bins=28, color=BLUE, alpha=0.85, zorder=3)
    a2.axvline(mu, color=RED, ls="--", lw=1.4, label=f"均值 {mu:.3f} s")
    a2.axvline(np.median(t), color=INK, ls=":", lw=1.2,
               label=f"中位 {np.median(t):.3f} s")
    a2.set_xlabel("单日求解耗时 (s)")
    a2.set_ylabel("天数")
    a2.set_title("耗时分布")
    a2.legend(frameon=False)
    style_ax(a2)
    save(fig, "fig1_运行时长")
    return {"mean": mu, "median": float(np.median(t)),
            "min": float(t.min()), "max": float(t.max()),
            "total": float(t.sum())}


# ---------------- fig2 可行性 ----------------
def fig2(plt, D):
    c, d, g = D["c"], D["d"], D["g"]
    e_day = g.sum(axis=1) * qc.DT
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8),
                                 gridspec_kw={"width_ratios": [1.5, 1]})
    x = np.arange(144 * len(c))
    a1.scatter(x, c.ravel(), s=0.4, color=BLUE, alpha=0.35, lw=0,
               rasterized=True, zorder=3)
    a1.scatter(x, -d.ravel(), s=0.4, color=RED, alpha=0.35, lw=0,
               rasterized=True, zorder=3)
    a1.axhline(0, color=INK, lw=0.8)
    a1.axhline(qc.PMAX, color=GRAY, lw=0.8, ls=":")
    a1.axhline(-qc.PMAX, color=GRAY, lw=0.8, ls=":")
    a1.annotate(f"充电上限 +{qc.PMAX:.0f} kW", xy=(10, qc.PMAX), xytext=(0, 4),
                textcoords="offset points", color=GRAY, fontsize=9)
    a1.annotate(f"放电上限 −{qc.PMAX:.0f} kW", xy=(10, -qc.PMAX),
                xytext=(0, -12), textcoords="offset points", color=GRAY,
                fontsize=9)
    a1.set_ylim(-qc.PMAX * 1.25, qc.PMAX * 1.25)
    a1.set_xlabel("优化日序(144 段/天)")
    a1.set_ylabel("储能功率 (kW)  上充电/下放电")
    a1.set_title("全年执行层充放散点(334×144 段)")
    style_ax(a1)
    month_axis_slots(a1)

    a2.bar(np.arange(len(e_day)), e_day / 1e3, width=0.85, color=BLUE,
           zorder=3)
    a2.set_xlabel("优化日序")
    a2.set_ylabel("计划购电量 (千kWh)")
    a2.set_title(f"全年每日计划购电量(合计 {e_day.sum()/1e4:.1f} 万kWh)")
    style_ax(a2)
    month_axis(a2)
    save(fig, "fig2_可行性")
    return {"e_total": float(e_day.sum()), "c_max": float(c.max()),
            "d_max": float(d.max()), "e_day_min": float(e_day.min()),
            "e_day_max": float(e_day.max())}


# ---------------- fig3 计划 vs 完美预见 ----------------
def fig3(plt, D):
    pact = D["price_act"]
    g1, go = D["g"], D["ora_g"]
    e1, eo = g1.sum(axis=1) * qc.DT, go.sum(axis=1) * qc.DT
    c1 = np.cumsum(D["sp"]["total"].to_numpy()) / 1e4          # sp 真实结算
    co = np.cumsum((go * pact).sum(axis=1) * qc.DT) / 1e4      # oracle 理想
    gap = c1[-1] - co[-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8),
                                 gridspec_kw={"width_ratios": [1.5, 1]})
    a1.bar(np.arange(len(e1)), e1 / 1e3, width=0.85, color=BLUE, zorder=3,
           label="sp 计划购电(联合分布蒙特卡洛)")
    a1.plot(np.arange(len(eo)), eo / 1e3, color=GRAY, lw=1.3, zorder=4,
            label="完美预见(oracle 下界)")
    a1.set_xlabel("优化日序")
    a1.set_ylabel("每日购电量 (千kWh)")
    a1.set_title("每日购电量:计划 vs 完美预见下界")
    a1.legend(frameon=False, loc="upper left")
    style_ax(a1)
    month_axis(a1)

    a2.plot(np.arange(len(c1)), c1, color=BLUE, lw=1.6,
            label=f"sp 真实结算累计 {c1[-1]:.1f} 万")
    a2.plot(np.arange(len(co)), co, color=GRAY, lw=1.4, ls="--",
            label=f"完美预见累计 {co[-1]:.1f} 万")
    a2.annotate(f"不确定性代价\n+{gap:.1f} 万 (+{gap/co[-1]*100:.1f}%)",
                xy=(len(c1) * 0.70, (c1[-1] + co[-1]) / 2), color=INK,
                fontsize=10, ha="left",
                bbox=dict(boxstyle="round,pad=0.3", fc="white",
                          ec="#bbbbbb", lw=0.8))
    a2.set_xlabel("优化日序")
    a2.set_ylabel("累计费用 (万元)")
    a2.set_title("累计费用对比(sp 含紧急购电)")
    a2.legend(frameon=False, loc="upper left")
    style_ax(a2)
    month_axis(a2)
    save(fig, "fig3_完美预见对比")
    return {"sp_wan": float(c1[-1]), "oracle_wan": float(co[-1]),
            "gap_wan": float(gap), "gap_pct": float(gap / co[-1] * 100)}


# ---------------- fig4 典型日 ----------------
def fig4(plt, D):
    idx = {d: i for i, d in enumerate(D["date"])}
    fig, axes = plt.subplots(4, 2, figsize=(11, 10), sharex=True)
    for r, ds in enumerate(TYPICAL):
        k = idx[ds]
        c, d, g, u = D["c"][k], D["d"][k], D["g"][k], D["u"][k]
        t = np.arange(1, 145) * 10 / 60.0
        a1, a2 = axes[r]
        a1.fill_between(t, 0, c, color=BLUE, alpha=0.55, lw=0, step="post",
                        label="充电")
        a1.fill_between(t, 0, -d, color=RED, alpha=0.55, lw=0, step="post",
                        label="放电")
        a1.axhline(0, color=INK, lw=0.8)
        a1.set_ylim(-qc.PMAX * 1.18, qc.PMAX * 1.18)
        a1.set_ylabel("充放功率 (kW)")
        a1.set_title(f"{ds} {TYP_NOTE[ds]}", loc="left", fontsize=10.5)
        if r == 0:
            a1.legend(frameon=True, framealpha=0.85, edgecolor="none",
                      loc="upper left", ncols=2)
        a1.grid(axis="x", visible=False)

        a2.fill_between(t, 0, u, color=RED, alpha=0.5, lw=0, step="post",
                        label=f"紧急购电 {u.sum()*qc.DT:,.0f} kWh")
        a2.plot(t, g, color=BLUE, lw=1.1, drawstyle="steps-post",
                label="计划购电")
        a2.set_ylabel("购电功率 (kW)")
        if r == 0 or u.sum() > 0:
            a2.legend(frameon=True, framealpha=0.85, edgecolor="none",
                      loc="upper left")
        a2.grid(axis="x", visible=False)
        if r == 3:
            for a in (a1, a2):
                a.set_xlabel("时刻 (h)")
                a.set_xticks(range(0, 25, 4))
    fig.align_ylabels(axes[:, 0])
    save(fig, "fig4_典型日")
    u_typ = {ds: float(D["u"][idx[ds]].sum() * qc.DT) for ds in TYPICAL}
    return {"u": u_typ}


# ---------------- fig5 逐月 ----------------
def fig5(plt, D):
    g, u = D["g"], D["u"]
    e_plan = g.sum(axis=1) * qc.DT
    e_em = u.sum(axis=1) * qc.DT
    mp = np.array([e_plan[MONTH == m].sum() for m in range(2, 13)])
    me = np.array([e_em[MONTH == m].sum() for m in range(2, 13)])
    x = np.arange(11)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x, mp / 1e4, width=0.62, color=BLUE, zorder=3, label="计划购电")
    ax.bar(x, me / 1e4, width=0.62, bottom=mp / 1e4, color=RED, zorder=4,
           label="紧急购电(5 倍价)")
    for xi, vp, ve in zip(x, mp, me):
        ax.annotate(f"{vp/1e4:.0f}", xy=(xi, vp / 1e4 / 2), ha="center",
                    va="center", color="white", fontsize=9, zorder=5)
        ax.annotate(f"+{ve/1e4:.2f}\n({ve/vp*100:.2f}%)",
                    xy=(xi, (vp + ve) / 1e4), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom",
                    linespacing=1.1, fontsize=8.5, color=RED, zorder=5)
    ax.set_ylabel("购电量 (万kWh)")
    ax.set_title("逐月购电量:计划与紧急堆叠,红字为紧急电量及占计划比")
    ax.set_ylim(0, (mp + me).max() / 1e4 * 1.14)
    ax.set_xticks(x)
    ax.set_xticklabels(MLAB)
    ax.set_xlabel("月份(2025 年)")
    ax.legend(frameon=False, loc="upper left")
    style_ax(ax)
    save(fig, "fig5_逐月购电")
    return {"plan": mp, "emerg": me}


def main():
    plt = setup()
    D = load_all()
    print("数据装载完成,开始出图")
    s0 = fig0(plt, D)
    s1 = fig1(plt, D)
    s2 = fig2(plt, D)
    s3 = fig3(plt, D)
    s4 = fig4(plt, D)
    s5 = fig5(plt, D)
    stats = {"fig0": s0, "fig1": s1, "fig2": s2, "fig3": s3,
             "fig4": {"u": s4["u"]},
             "fig5": {"plan_wankwh": s5["plan"].tolist(),
                      "emerg_wankwh": s5["emerg"].tolist()}}
    with open(OUT / "figure_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    print("全部完成 -> 可视化/figure_stats.json")


if __name__ == "__main__":
    main()
