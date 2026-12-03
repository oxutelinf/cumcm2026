# -*- coding: utf-8 -*-
"""可视化五组图(先选型版问题二),落 可视化/ png+pdf。

fig1 运行时长:左=每日求解耗时蓝柱+均值红虚线,右=耗时直方图(均值/中位);
fig2 可行性:左=全年充放功率散点(上充电/下放电/中 0),右=全年每日计划购电量;
fig3 理论最优对比:版本一计划购电(日循环) vs oracle 完美预见(同构对照),
     左=每日购电量,右=累计购电费(不确定性代价);
fig4 典型日:四典型日 x (充放±, 购电+紧急) 4 行 2 列(版本二执行层);
fig5 逐月:逐月购电单图,计划(蓝)与紧急(红)堆叠,红字标紧急占比。

数据:data/hybrid_daily.csv、data/sp_resched_daily.csv、
     结果/checkpoint/{rp_hybrid,sp,oracle}/day_*.npz、附件1 电价。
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
sys.path.insert(0, str(HERE))

import sp_common as sc  # noqa: E402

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


def load_all():
    """装载两版本计划/执行曲线与 oracle。返回 dict。"""
    hyb = pd.read_csv(sc.DATA / "hybrid_daily.csv")
    sp = pd.read_csv(sc.DATA / "sp_resched_daily.csv")
    n = 334
    D = {"hyb": hyb, "sp": sp, "price": sc.load_price()}
    for key, sub in (("v2", "rp_hybrid"), ("v1", "sp"), ("ora", "oracle")):
        zs = [np.load(sc.CKPT / sub / f"day_{k:03d}.npz", allow_pickle=True)
              for k in range(n)]
        D[f"{key}_date"] = [str(z["date"]) for z in zs]
        D[f"{key}_g"] = np.array([np.asarray(z["g" if key == "v2" else "Pb"],
                                             float) for z in zs])
        if key == "v2":
            D["v2_soc0"] = np.array([float(z["soc0"]) for z in zs])
        if key == "v2":
            D["v2_c"] = np.array([np.asarray(z["c_op"], float) for z in zs])
            D["v2_d"] = np.array([np.asarray(z["d_op"], float) for z in zs])
            D["v2_u"] = np.array([np.asarray(z["u"], float) for z in zs])
            D["v2_w"] = np.array([np.asarray(z["w"], float) for z in zs])
        if key == "v1":
            cur = np.load(sc.DATA / "sp_resched_curves.npz", allow_pickle=True)
            D["v1_c"] = np.array(cur["c"], float)
            D["v1_d"] = np.array(cur["d"], float)
            D["v1_u"] = np.array(cur["u"], float)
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
    t = D["hyb"]["solve_s"].to_numpy()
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
    a1.set_title("版本二逐日求解耗时:情景抽样+计划层 LP+结算层 LP")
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
    fig.suptitle("")
    save(fig, "fig1_运行时长")
    return {"mean": mu, "median": float(np.median(t)),
            "min": float(t.min()), "max": float(t.max()),
            "total": float(t.sum())}


# ---------------- fig2 可行性 ----------------
def fig2(plt, D):
    c, d, g = D["v2_c"], D["v2_d"], D["v2_g"]
    e_day = g.sum(axis=1) * sc.DT               # 每日计划购电量 kWh
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8),
                                 gridspec_kw={"width_ratios": [1.5, 1]})
    x = np.arange(144 * len(c))
    a1.scatter(x, c.ravel(), s=0.4, color=BLUE, alpha=0.35, lw=0,
               rasterized=True, zorder=3)
    a1.scatter(x, -d.ravel(), s=0.4, color=RED, alpha=0.35, lw=0,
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
    a1.set_title("全年执行层充放散点(版本二,334×144 段)")
    style_ax(a1)
    month_axis_slots(a1)

    a2.bar(np.arange(len(e_day)), e_day / 1e4, width=0.85, color=BLUE,
           zorder=3)
    a2.set_xlabel("优化日序")
    a2.set_ylabel("计划购电量 (万kWh)")
    a2.set_title(f"全年每日计划购电量(合计 {e_day.sum()/1e4:.1f} 万kWh)")
    style_ax(a2)
    month_axis(a2)
    save(fig, "fig2_可行性")
    return {"e_total": float(e_day.sum()), "c_max": float(c.max()),
            "d_max": float(d.max()), "e_day_min": float(e_day.min()),
            "e_day_max": float(e_day.max())}


# ---------------- fig3 理论最优对比 ----------------
def fig3(plt, D):
    price = D["price"]
    g1, go = D["v1_g"], D["ora_g"]
    e1, eo = g1.sum(axis=1) * sc.DT, go.sum(axis=1) * sc.DT
    day_cost = lambda G: (G * price[None, :]).sum(axis=1) * sc.DT
    c1 = np.cumsum(day_cost(g1)) / 1e4
    co = np.cumsum(day_cost(go)) / 1e4
    gap = c1[-1] - co[-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8),
                                 gridspec_kw={"width_ratios": [1.5, 1]})
    a1.bar(np.arange(len(e1)), e1 / 1e4, width=0.85, color=BLUE, zorder=3,
           label="版本一计划购电(日循环)")
    a1.plot(np.arange(len(eo)), eo / 1e4, color=GRAY, lw=1.3, zorder=4,
            label="理论最优(完美预见,同构)")
    a1.set_xlabel("优化日序")
    a1.set_ylabel("每日购电量 (万kWh)")
    a1.set_title("每日购电量:计划 vs 完美预见下界")
    a1.legend(frameon=False, loc="upper left")
    style_ax(a1)
    month_axis(a1)

    a2.plot(np.arange(len(c1)), c1, color=BLUE, lw=1.6,
            label=f"计划累计 {c1[-1]:.1f} 万")
    a2.plot(np.arange(len(co)), co, color=GRAY, lw=1.4, ls="--",
            label=f"理论最优累计 {co[-1]:.1f} 万")
    a2.annotate(f"不确定性代价\n+{gap:.1f} 万 (+{gap/co[-1]*100:.1f}%)",
                xy=(len(c1) * 0.72, (c1[-1] + co[-1]) / 2), color=INK,
                fontsize=10, ha="left",
                bbox=dict(boxstyle="round,pad=0.3", fc="white",
                          ec="#bbbbbb", lw=0.8))
    a2.set_xlabel("优化日序")
    a2.set_ylabel("累计购电费 (万元)")
    a2.set_title("累计购电费对比")
    a2.legend(frameon=False, loc="upper left")
    style_ax(a2)
    month_axis(a2)
    save(fig, "fig3_理论最优对比")
    return {"plan_wan": float(c1[-1]), "oracle_wan": float(co[-1]),
            "gap_wan": float(gap), "gap_pct": float(gap / co[-1] * 100)}


# ---------------- fig4 典型日 ----------------
def fig4(plt, D):
    idx = {d: i for i, d in enumerate(D["v2_date"])}
    price = D["price"]
    fig, axes = plt.subplots(4, 2, figsize=(11, 10), sharex=True)
    for r, ds in enumerate(TYPICAL):
        k = idx[ds]
        c, d, g, u = (D["v2_c"][k], D["v2_d"][k], D["v2_g"][k], D["v2_u"][k])
        t = np.arange(1, 145) * 10 / 60.0
        a1, a2 = axes[r]
        a1.fill_between(t, 0, c, color=BLUE, alpha=0.55, lw=0, step="post",
                        label="充电")
        a1.fill_between(t, 0, -d, color=RED, alpha=0.55, lw=0, step="post",
                        label="放电")
        a1.axhline(0, color=INK, lw=0.8)
        a1.set_ylim(-sc.PMAX * 1.18, sc.PMAX * 1.18)
        a1.set_ylabel("充放功率 (kW)")
        a1.set_title(f"{ds} {TYP_NOTE[ds]}", loc="left", fontsize=10.5)
        if r == 0:
            a1.legend(frameon=True, framealpha=0.85, edgecolor="none",
                      loc="upper left", ncols=2)
        a1.grid(axis="x", visible=False)

        a2.fill_between(t, 0, u, color=RED, alpha=0.5, lw=0, step="post",
                        label=f"紧急购电 {u.sum()*sc.DT:,.0f} kWh")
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
    u_typ = {ds: float(D["v2_u"][idx[ds]].sum() * sc.DT) for ds in TYPICAL}
    w_typ = {ds: float(D["v2_w"][idx[ds]].sum() * sc.DT) for ds in TYPICAL}
    return {"u": u_typ, "w": w_typ}


# ---------------- fig5 逐月 ----------------
def fig5(plt, D):
    g, u = D["v2_g"], D["v2_u"]
    e_plan = g.sum(axis=1) * sc.DT               # 每日计划购电 kWh
    e_em = u.sum(axis=1) * sc.DT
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
