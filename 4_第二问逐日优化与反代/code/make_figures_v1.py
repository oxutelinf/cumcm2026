# -*- coding: utf-8 -*-
"""论文用五图(版本一口径),落 可视化/ *_v1 png+pdf。

与 make_figures.py 同款式,数据源换成版本一:
  fig1 计划层逐日求解耗时(结果/sp_solve_log.csv)
  fig2 执行层全年充放散点 + 每日计划购电量(data/sp_resched_curves.npz)
  fig3 计划 vs 完美预见(checkpoint/oracle)
  fig4 四典型日执行层充放+购电(版本一)
  fig5 逐月计划/紧急购电堆叠(版本一)
复现:python code/make_figures_v1.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

HERE = __import__("pathlib").Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sp_common as sc          # noqa: E402
import make_figures as mf       # noqa: E402  复用款式/色板/月份轴/保存

plt = mf.setup()
DT = sc.DT


def load_v1():
    cur = np.load(sc.DATA / "sp_resched_curves.npz", allow_pickle=True)
    D = {
        "date": [str(x) for x in cur["date"]],
        "g": np.asarray(cur["g"], float),
        "c": np.asarray(cur["c"], float),
        "d": np.asarray(cur["d"], float),
        "u": np.asarray(cur["u"], float),
        "price": sc.load_price(),
        "log": pd.read_csv(sc.RES / "sp_solve_log.csv"),
    }
    go = [np.asarray(np.load(sc.CKPT / "oracle" / f"day_{k:03d}.npz",
                             allow_pickle=True)["Pb"], float) for k in range(334)]
    D["ora_g"] = np.array(go)
    return D


# ---------------- fig1 计划层耗时 ----------------
def fig1(D):
    t = D["log"]["solve_s"].to_numpy()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8),
                                 gridspec_kw={"width_ratios": [1.7, 1]})
    a1.bar(np.arange(len(t)), t, width=0.85, color=mf.BLUE, zorder=3)
    mu = t.mean()
    a1.axhline(mu, color=mf.RED, ls="--", lw=1.4, zorder=4)
    a1.annotate(f"均值 {mu:.3f} s", xy=(len(t) * 0.985, mu),
                xytext=(0, 5), textcoords="offset points",
                ha="right", color=mf.RED, fontsize=10)
    a1.set_xlabel("优化日序(2025-02-01 起)")
    a1.set_ylabel("单日求解耗时 (s)")
    a1.set_title("逐日计划层求解耗时:情景抽样+割平面 LP")
    mf.style_ax(a1)
    mf.month_axis(a1)

    a2.hist(t, bins=28, color=mf.BLUE, alpha=0.85, zorder=3)
    a2.axvline(mu, color=mf.RED, ls="--", lw=1.4, label=f"均值 {mu:.3f} s")
    a2.axvline(np.median(t), color=mf.INK, ls=":", lw=1.2,
               label=f"中位 {np.median(t):.3f} s")
    a2.set_xlabel("单日求解耗时 (s)")
    a2.set_ylabel("天数")
    a2.set_title("耗时分布")
    a2.legend(frameon=False)
    mf.style_ax(a2)
    mf.save(fig, "fig1_运行时长_v1")
    return {"mean": float(mu), "median": float(np.median(t)),
            "max": float(t.max()), "total": float(t.sum())}


# ---------------- fig2 可行性 ----------------
def fig2(D):
    c, d, g = D["c"], D["d"], D["g"]
    e_day = g.sum(axis=1) * DT
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8),
                                 gridspec_kw={"width_ratios": [1.5, 1]})
    x = np.arange(144 * len(c))
    a1.scatter(x, c.ravel(), s=0.4, color=mf.BLUE, alpha=0.35, lw=0,
               rasterized=True, zorder=3)
    a1.scatter(x, -d.ravel(), s=0.4, color=mf.RED, alpha=0.35, lw=0,
               rasterized=True, zorder=3)
    a1.axhline(0, color=mf.INK, lw=0.8)
    a1.axhline(sc.PMAX, color=mf.GRAY, lw=0.8, ls=":")
    a1.axhline(-sc.PMAX, color=mf.GRAY, lw=0.8, ls=":")
    a1.annotate(f"充电上限 +{sc.PMAX:.0f} kW", xy=(10, sc.PMAX), xytext=(0, 4),
                textcoords="offset points", color=mf.GRAY, fontsize=9)
    a1.annotate(f"放电上限 −{sc.PMAX:.0f} kW", xy=(10, -sc.PMAX),
                xytext=(0, -12), textcoords="offset points", color=mf.GRAY,
                fontsize=9)
    a1.set_ylim(-sc.PMAX * 1.25, sc.PMAX * 1.25)
    a1.set_xlabel("优化日序(144 段/天)")
    a1.set_ylabel("储能功率 (kW)  上充电/下放电")
    a1.set_title("全年执行层充放散点(334×144 段)")
    mf.style_ax(a1)
    mf.month_axis_slots(a1)

    a2.bar(np.arange(len(e_day)), e_day / 1e4, width=0.85, color=mf.BLUE,
           zorder=3)
    a2.set_xlabel("优化日序")
    a2.set_ylabel("计划购电量 (万kWh)")
    a2.set_title(f"全年每日计划购电量(合计 {e_day.sum()/1e4:.1f} 万kWh)")
    mf.style_ax(a2)
    mf.month_axis(a2)
    mf.save(fig, "fig2_可行性_v1")
    return {"e_total": float(e_day.sum()), "e_day_min": float(e_day.min()),
            "e_day_max": float(e_day.max())}


# ---------------- fig3 理论最优对比 ----------------
def fig3(D):
    price = D["price"]
    g1, go = D["g"], D["ora_g"]
    e1, eo = g1.sum(axis=1) * DT, go.sum(axis=1) * DT
    day_cost = lambda G: (G * price[None, :]).sum(axis=1) * DT
    c1 = np.cumsum(day_cost(g1)) / 1e4
    co = np.cumsum(day_cost(go)) / 1e4
    gap = c1[-1] - co[-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8),
                                 gridspec_kw={"width_ratios": [1.5, 1]})
    a1.bar(np.arange(len(e1)), e1 / 1e4, width=0.85, color=mf.BLUE, zorder=3,
           label="计划购电")
    a1.plot(np.arange(len(eo)), eo / 1e4, color=mf.GRAY, lw=1.3, zorder=4,
            label="理论最优(完美预见)")
    a1.set_xlabel("优化日序")
    a1.set_ylabel("每日购电量 (万kWh)")
    a1.set_title("每日购电量:计划 vs 完美预见下界")
    a1.legend(frameon=False, loc="upper left")
    mf.style_ax(a1)
    mf.month_axis(a1)

    a2.plot(np.arange(len(c1)), c1, color=mf.BLUE, lw=1.6,
            label=f"计划累计 {c1[-1]:.1f} 万")
    a2.plot(np.arange(len(co)), co, color=mf.GRAY, lw=1.4, ls="--",
            label=f"理论最优累计 {co[-1]:.1f} 万")
    a2.annotate(f"不确定性代价\n+{gap:.1f} 万 (+{gap/co[-1]*100:.1f}%)",
                xy=(len(c1) * 0.72, (c1[-1] + co[-1]) / 2), color=mf.INK,
                fontsize=10, ha="left",
                bbox=dict(boxstyle="round,pad=0.3", fc="white",
                          ec="#bbbbbb", lw=0.8))
    a2.set_xlabel("优化日序")
    a2.set_ylabel("累计购电费 (万元)")
    a2.set_title("累计购电费对比")
    a2.legend(frameon=False, loc="upper left")
    mf.style_ax(a2)
    mf.month_axis(a2)
    mf.save(fig, "fig3_理论最优对比_v1")
    return {"plan_wan": float(c1[-1]), "oracle_wan": float(co[-1]),
            "gap_wan": float(gap), "gap_pct": float(gap / co[-1] * 100)}


# ---------------- fig4 典型日(版本一执行层) ----------------
def fig4(D):
    idx = {ds: k for k, ds in enumerate(D["date"])}
    fig, axes = plt.subplots(4, 2, figsize=(11, 10), sharex=True)
    for r, ds in enumerate(mf.TYPICAL):
        k = idx[ds]
        c, d, g, u = D["c"][k], D["d"][k], D["g"][k], D["u"][k]
        t = np.arange(1, 145) * 10 / 60.0
        a1, a2 = axes[r]
        a1.fill_between(t, 0, c, color=mf.BLUE, alpha=0.55, lw=0,
                        step="post", label="充电")
        a1.fill_between(t, 0, -d, color=mf.RED, alpha=0.55, lw=0,
                        step="post", label="放电")
        a1.axhline(0, color=mf.INK, lw=0.8)
        a1.set_ylim(-sc.PMAX * 1.18, sc.PMAX * 1.18)
        a1.set_ylabel("充放功率 (kW)")
        a1.set_title(f"{ds} {mf.TYP_NOTE[ds]}", loc="left", fontsize=10.5)
        if r == 0:
            a1.legend(frameon=True, framealpha=0.85, edgecolor="none",
                      loc="upper left", ncols=2)
        a1.grid(axis="x", visible=False)

        a2.fill_between(t, 0, u, color=mf.RED, alpha=0.5, lw=0, step="post",
                        label=f"紧急购电 {u.sum()*DT:,.0f} kWh")
        a2.plot(t, g, color=mf.BLUE, lw=1.1, drawstyle="steps-post",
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
    mf.save(fig, "fig4_典型日_v1")
    return {ds: float(D["u"][idx[ds]].sum() * DT) for ds in mf.TYPICAL}


# ---------------- fig5 逐月(版本一) ----------------
def fig5(D):
    g, u = D["g"], D["u"]
    e_plan = g.sum(axis=1) * DT
    e_em = u.sum(axis=1) * DT
    mp = np.array([e_plan[mf.MONTH == m].sum() for m in range(2, 13)])
    me = np.array([e_em[mf.MONTH == m].sum() for m in range(2, 13)])
    x = np.arange(11)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x, mp / 1e4, width=0.62, color=mf.BLUE, zorder=3, label="计划购电")
    ax.bar(x, me / 1e4, width=0.62, bottom=mp / 1e4, color=mf.RED, zorder=4,
           label="紧急购电(5 倍价)")
    for xi, vp, ve in zip(x, mp, me):
        ax.annotate(f"{vp/1e4:.0f}", xy=(xi, vp / 1e4 / 2), ha="center",
                    va="center", color="white", fontsize=9, zorder=5)
        ax.annotate(f"+{ve/1e4:.2f}\n({ve/vp*100:.2f}%)",
                    xy=(xi, (vp + ve) / 1e4), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom",
                    linespacing=1.1, fontsize=8.5, color=mf.RED, zorder=5)
    ax.set_ylabel("购电量 (万kWh)")
    ax.set_title("逐月购电量:计划与紧急堆叠,红字为紧急电量及占计划比")
    ax.set_ylim(0, (mp + me).max() / 1e4 * 1.14)
    ax.set_xticks(x)
    ax.set_xticklabels(mf.MLAB)
    ax.set_xlabel("月份(2025 年)")
    ax.legend(frameon=False, loc="upper left")
    mf.style_ax(ax)
    mf.save(fig, "fig5_逐月购电_v1")
    return {"plan": mp, "emerg": me}


def main():
    D = load_v1()
    print("数据装载完成,开始出图(版本一)")
    s = {}
    s["fig1"] = fig1(D)
    s["fig2"] = fig2(D)
    s["fig3"] = fig3(D)
    s["fig4"] = fig4(D)
    s["fig5"] = fig5(D)
    import json
    out = {"fig4_u_kwh": s["fig4"],
           "fig5": {"plan_wankwh": s["fig5"]["plan"].tolist(),
                    "emerg_wankwh": s["fig5"]["emerg"].tolist()}}
    for k in ("fig1", "fig2", "fig3"):
        out[k] = s[k]
    with open(mf.OUT / "figure_stats_v1.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("全部完成 -> 可视化/figure_stats_v1.json")


if __name__ == "__main__":
    main()
