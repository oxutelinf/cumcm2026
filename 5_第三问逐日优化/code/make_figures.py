# -*- coding: utf-8 -*-
"""可视化五组图(问题三:先选型+胜率门控,定版 run g1.00_S300_P85_rt)。

fig1 运行时长:左=逐日滚动求解耗时蓝柱+均值红虚线,右=耗时直方图(均值/中位);
fig2 可行性:左=全年执行层充放散点(上充电/下放电/中 0),右=全年每日生效购电量;
fig3 理论最优对比:生效购电 vs oracle 完美预见(真实值入优化的逐日下界),
     左=每日购电量,右=累计费用(实际结算 vs 理论最优,不确定性代价);
fig4 典型日:四典型日 x (充放±, 购电+紧急) 4 行 2 列,标题标注当日门控换块;
fig5 逐月:单轴双柱叠放,计划购电量(蓝)+紧急购电量(红,柱顶标注电量与占比)。

数据:results/p3gate_roll_log_g1.00_S300_P85_rt.csv、
     results/checkpoint/roll_gate_g1.00_S300_P85_rt/day_*.npz、
     问题2随机规划/结果/checkpoint/oracle/day_*.npz、附件1 电价。
复现:python code/make_figures.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SP_DIR = ROOT / "问题2随机规划"
sys.path.insert(0, str(SP_DIR))

import sp_common as sc  # noqa: E402

OUT = ROOT / "可视化"
OUT.mkdir(exist_ok=True)

TAG = "g1.00_S300_P85_rt"
RRES = ROOT / "results"
RCKPT = RRES / "checkpoint" / f"roll_gate_{TAG}"
DT = sc.DT
BLUE, RED, GRAY = "#4C86C6", "#B5493B", "#666666"   # 已过 validate_palette 六检
INK, GRID = "#1a1a1a", "#d9d9d9"

TYPICAL = ["2025-03-20", "2025-06-21", "2025-09-23", "2025-12-21"]
TYP_NOTE = {"2025-03-20": "周四", "2025-06-21": "周六(低负载日)",
            "2025-09-23": "周二", "2025-12-21": "周日"}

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


def load_all():
    """装载定版滚动逐日 log、曲线与 oracle。返回 dict。"""
    log = pd.read_csv(RRES / f"p3gate_roll_log_{TAG}.csv").drop_duplicates("day")
    n = len(log)
    D = {"log": log, "price": sc.load_price()}
    zs = [np.load(RCKPT / f"day_{k:03d}.npz", allow_pickle=True)
          for k in range(n)]
    D["date"] = [str(z["date"]) for z in zs]
    for key in ("g", "a_fin", "c", "d", "u"):
        D[key] = np.array([np.asarray(z[key], float) for z in zs])
    os = [np.load(sc.CKPT / "oracle" / f"day_{k:03d}.npz", allow_pickle=True)
          for k in range(n)]
    D["ora_g"] = np.array([np.asarray(z["Pb"], float) for z in os])
    return D


def month_axis(ax, n=334):
    ax.set_xlim(0, n)
    ax.set_xticks(MSTART[1:])
    ax.set_xticklabels(MLAB)


def month_axis_slots(ax, n_days=334):
    """槽位坐标(144 段/天)的月份轴。"""
    ax.set_xlim(0, n_days * 144)
    ax.set_xticks(MSTART[1:] * 144)
    ax.set_xticklabels(MLAB)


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
    a1.set_title("逐日滚动求解耗时:情景抽样+调整层 LP+门控擂台+执行模拟")
    style_ax(a1)
    month_axis(a1)

    a2.hist(t, bins=28, color=BLUE, alpha=0.85, zorder=3)
    a2.axvline(mu, color=RED, ls="--", lw=1.4,
               label=f"均值 {mu:.3f} s")
    a2.axvline(np.median(t), color=INK, ls=":", lw=1.2,
               label=f"中位 {np.median(t):.3f} s")
    a2.set_xlabel("单日求解耗时 (s)")
    a2.set_ylabel("天数")
    a2.set_title("耗时分布")
    a2.legend(frameon=False)
    style_ax(a2)
    save(fig, "fig1_运行时长")
    return {"mean": float(mu), "median": float(np.median(t)),
            "min": float(t.min()), "max": float(t.max()),
            "total": float(t.sum())}


# ---------------- fig2 可行性 ----------------
def fig2(plt, D):
    c, d, a = D["c"], D["d"], D["a_fin"]
    e_day = a.sum(axis=1) * DT               # 每日生效购电量 kWh
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8),
                                 gridspec_kw={"width_ratios": [1.5, 1]})
    x = np.arange(144 * len(c))
    a1.scatter(x, c.ravel(), s=0.6, color=BLUE, alpha=0.35, lw=0,
               rasterized=True, zorder=3)
    a1.scatter(x, -d.ravel(), s=0.6, color=RED, alpha=0.35, lw=0,
               rasterized=True, zorder=3)
    a1.axhline(0, color=INK, lw=0.8)
    a1.axhline(sc.PMAX, color=GRAY, lw=0.8, ls=":")
    a1.axhline(-sc.PMAX, color=GRAY, lw=0.8, ls=":")
    a1.annotate(f"充电上限 +{sc.PMAX:.0f} kW", xy=(10, sc.PMAX), xytext=(0, 4),
                textcoords="offset points", color=GRAY, fontsize=9)
    a1.annotate(f"放电上限 −{sc.PMAX:.0f} kW", xy=(10, -sc.PMAX),
                xytext=(0, -12), textcoords="offset points", color=GRAY,
                fontsize=9)
    a1.set_ylim(-sc.PMAX * 1.25, sc.PMAX * 1.25)
    a1.set_xlabel("优化日序(144 段/天)")
    a1.set_ylabel("储能功率 (kW)  上充电/下放电")
    a1.set_title("全年执行层充放曲线(实时贪心,334×144 段)")
    style_ax(a1)
    month_axis_slots(a1)

    a2.bar(np.arange(len(e_day)), e_day / 1e3, width=0.85, color=BLUE,
           zorder=3)
    a2.set_xlabel("优化日序")
    a2.set_ylabel("生效购电量 (万kWh)")
    a2.set_title(f"全年每日生效购电量(合计 {e_day.sum()/1e4:.1f} 万kWh)")
    style_ax(a2)
    month_axis(a2)
    save(fig, "fig2_可行性")
    return {"e_total": float(e_day.sum()), "c_max": float(c.max()),
            "d_max": float(d.max()), "e_day_min": float(e_day.min()),
            "e_day_max": float(e_day.max())}


# ---------------- fig3 理论最优对比 ----------------
def fig3(plt, D):
    price = D["price"]
    a, go, total = D["a_fin"], D["ora_g"], D["log"]["total"].to_numpy()
    ea, eo = a.sum(axis=1) * DT, go.sum(axis=1) * DT
    ora_cost = (go * price[None, :]).sum(axis=1) * DT
    ca = np.cumsum(total) / 1e4
    co = np.cumsum(ora_cost) / 1e4
    gap = ca[-1] - co[-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8),
                                 gridspec_kw={"width_ratios": [1.5, 1]})
    a1.bar(np.arange(len(ea)), ea / 1e3, width=0.85, color=BLUE, zorder=3,
           label="本模型生效购电(调整后)")
    a1.plot(np.arange(len(eo)), eo / 1e3, color=GRAY, lw=1.3, zorder=4,
            label="理论最优(完美预见)")
    a1.set_xlabel("优化日序")
    a1.set_ylabel("每日购电量 (万kWh)")
    a1.set_title("每日购电量:本模型 vs 完美预见下界")
    a1.set_ylim(0, 108)
    a1.legend(frameon=False, loc="upper left")
    style_ax(a1)
    month_axis(a1)

    a2.plot(np.arange(len(ca)), ca, color=BLUE, lw=1.6,
            label=f"本模型实际结算累计 {ca[-1]:.1f} 万")
    a2.plot(np.arange(len(co)), co, color=GRAY, lw=1.4, ls="--",
            label=f"理论最优累计 {co[-1]:.1f} 万")
    a2.annotate(f"不确定性代价\n+{gap:.1f} 万 (+{gap/co[-1]*100:.1f}%)",
                xy=(len(ca) * 0.70, 620), color=INK,
                fontsize=10, ha="left",
                bbox=dict(boxstyle="round,pad=0.3", fc="white",
                          ec="#bbbbbb", lw=0.8))
    a2.set_xlabel("优化日序")
    a2.set_ylabel("累计费用 (万元)")
    a2.set_title("累计费用对比(结算 vs 理论最优)")
    a2.legend(frameon=False, loc="upper left")
    style_ax(a2)
    month_axis(a2)
    save(fig, "fig3_理论最优对比")
    return {"model_wan": float(ca[-1]), "oracle_wan": float(co[-1]),
            "gap_wan": float(gap), "gap_pct": float(gap / co[-1] * 100)}


# ---------------- fig4 典型日 ----------------
def fig4(plt, D):
    idx = {d: i for i, d in enumerate(D["date"])}
    log = D["log"].set_index("day")
    fig, axes = plt.subplots(4, 2, figsize=(11, 10), sharex=True)
    stats = {}
    for r, ds in enumerate(TYPICAL):
        k = idx[ds]
        c, d, a, u = D["c"][k], D["d"][k], D["a_fin"][k], D["u"][k]
        w = D["log"].iloc[k]["w_energy"]
        sw = log.loc[k, ["sw6", "sw12", "sw18"]].astype(int).to_numpy()
        gate = "".join(map(str, sw))
        t = np.arange(1, 145) * 10 / 60.0
        a1, a2 = axes[r]
        a1.fill_between(t, 0, c, color=BLUE, alpha=0.55, lw=0, step="post",
                        label="充电")
        a1.fill_between(t, 0, -d, color=RED, alpha=0.55, lw=0, step="post",
                        label="放电")
        a1.axhline(0, color=INK, lw=0.8)
        a1.set_ylim(-sc.PMAX * 1.18, sc.PMAX * 1.18)
        a1.set_ylabel("充放功率 (kW)")
        a1.set_title(f"{ds} {TYP_NOTE[ds]}  门控换块 {gate}(6/12/18)",
                     loc="left", fontsize=10.5)
        if r == 0:
            a1.legend(frameon=True, framealpha=0.85, edgecolor="none",
                      loc="upper left", ncols=2)
        a1.grid(axis="x", visible=False)

        a2.fill_between(t, 0, u, color=RED, alpha=0.5, lw=0, step="post",
                        label=f"紧急购电 {u.sum()*DT:,.0f} kWh")
        a2.plot(t, a, color=BLUE, lw=1.1, drawstyle="steps-post",
                label="生效购电")
        a2.set_ylabel("购电功率 (kW)")
        if r == 0 or u.sum() > 0:
            a2.legend(frameon=True, framealpha=0.85, edgecolor="none",
                      loc="upper left")
        a2.grid(axis="x", visible=False)
        if r == 3:
            for a_ in (a1, a2):
                a_.set_xlabel("时刻 (h)")
                a_.set_xticks(range(0, 25, 4))
        stats[ds] = {"u_kwh": float(u.sum() * DT), "w_kwh": float(w),
                     "c_kwh": float(c.sum() * DT), "d_kwh": float(d.sum() * DT),
                     "gate": gate}
    fig.align_ylabels(axes[:, 0])
    save(fig, "fig4_典型日")
    return stats


# ---------------- fig5 逐月 ----------------
def fig5(plt, D):
    g, u = D["g"], D["u"]
    e_plan = g.sum(axis=1) * DT               # 每日计划购电 kWh
    e_em = u.sum(axis=1) * DT
    mp = np.array([e_plan[MONTH == m].sum() for m in range(2, 13)])
    me = np.array([e_em[MONTH == m].sum() for m in range(2, 13)])
    x = np.arange(11)
    fig, a1 = plt.subplots(figsize=(9, 4.8))
    # 两柱叠放:计划购电(蓝)为柱身,紧急购电(红)叠于其上
    a1.bar(x, mp / 1e4, width=0.62, color=BLUE, zorder=3, label="计划购电量")
    a1.bar(x, me / 1e4, bottom=mp / 1e4, width=0.62, color=RED, zorder=3,
           label="紧急购电量")
    for xi, v in zip(x, mp):
        a1.annotate(f"{v/1e4:.0f}", xy=(xi, v / 1e4), xytext=(0, -13),
                    textcoords="offset points", ha="center", fontsize=9,
                    color="white")
    for xi, v, p in zip(x, me, mp):
        if v > 0:
            a1.annotate(f"+{v/1e4:.2f} ({v/p*100:.2f}%)",
                        xy=(xi, (v + p) / 1e4),
                        xytext=(0, 4 if xi % 2 == 0 else 27),
                        textcoords="offset points", ha="center", fontsize=8.5,
                        color=RED)
    a1.set_ylabel("购电量 (万kWh)")
    a1.set_title("逐月购电量:计划(蓝,0 点计划 g)+ 紧急(红,5 倍价,柱顶标注)")
    a1.set_ylim(0, (mp + me).max() / 1e4 * 1.17)
    a1.legend(frameon=False, loc="upper left")
    a1.set_xticks(x)
    a1.set_xticklabels(MLAB)
    a1.set_xlabel("月份(2025 年)")
    style_ax(a1)
    save(fig, "fig5_逐月购电")
    return {"plan": mp, "emerg": me}


def main():
    plt = setup()
    D = load_all()
    print("数据装载完成,开始出图")
    s1 = fig1(plt, D)
    s2 = fig2(plt, D)
    s3 = fig3(plt, D)
    s4 = fig4(plt, D)
    s5 = fig5(plt, D)
    stats = {"fig1": s1, "fig2": s2, "fig3": s3, "fig4": s4,
             "fig5": {"plan_wankwh": s5["plan"].tolist(),
                      "emerg_wankwh": s5["emerg"].tolist()}}
    with open(OUT / "figure_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    print("全部完成 -> 可视化/figure_stats.json")


if __name__ == "__main__":
    main()
