# -*- coding: utf-8 -*-
"""step5:两个联合分布的首月选型(电价-负载、电价-光伏)。

输入:results/resid_slot_{price,load,pv}.csv(357 天 x 144 段,单变量包 step2 产出);
     results/family_selected.json(首月边际族: e_price->t, e_load->t, r_pv->norm)。
选型窗口:第一个月 2025-01-09..01-31(23 天,与单变量包一致)。
  pair1 (e_price, e_load): 全 144 段配对,n=3312;
  pair2 (e_price, r_pv):   仅光伏活跃段配对(段预报>=50kW),n≈1415。
边际:族全年固定,在各配对样本上 MLE(附全族 AIC 明细佐证);
copula:候选 {indep, gauss, t, clayton, gumbel, frank} 按参数化伪观测 MLE + AIC 选型。

产出:results/joint_family_selection.csv(边际+copula 全族 AIC 明细),
     results/joint_family_selected.json(两个联合分布的完整设定与抽样说明),
     figures/fig_joint_sel_price_load.png、fig_joint_sel_price_pv.png。
复现:python code/step5_joint_select.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json

import numpy as np
import pandas as pd
from scipy import stats as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, FIGURES, VARS, setup_style
import common_joint as cj

setup_style()

FIRST_MONTH = ("2025-01-09", "2025-01-31")
PAIRS = [("price_load", "电价残差-负载残差", "e_price", "e_load"),
         ("price_pv", "电价残差-光伏相对残差", "e_price", "r_pv")]


def margin_aic(x, fams):
    """样本在族集上的 MLE+AIC 明细(佐证边际选型)。"""
    rows = []
    for fam in fams:
        try:
            args, ll = cj.fit_margin(fam, x)
            rows.append({"family": fam, "k": len(args), "loglik": ll,
                         "AIC": 2 * len(args) - 2 * ll,
                         "args": [round(float(v), 6) for v in args]})
        except Exception:
            rows.append({"family": fam, "k": np.nan, "loglik": np.nan,
                         "AIC": np.inf, "args": []})
    tdf = pd.DataFrame(rows)
    tdf["dAIC"] = tdf["AIC"] - tdf["AIC"].min()
    return tdf.sort_values("AIC").reset_index(drop=True)


def copula_aic(u, v):
    """伪观测上 6 个候选 copula 的 MLE+AIC 明细。"""
    rows = []
    for fam in cj.COP_CANDS:
        try:
            params, ll = cj.fit_copula(fam, u, v)
            k = len(params)
            tau = cj.kendall_tau_of(fam, params) if k else 0.0
            lam_l, lam_u = cj.tail_dep(fam, params) if k else (0.0, 0.0)
            rows.append({"family": fam, "k": k, "loglik": ll,
                         "AIC": 2 * k - 2 * ll, "params": params,
                         "tau": tau, "lam_lower": lam_l, "lam_upper": lam_u})
        except Exception as e:
            rows.append({"family": fam, "k": np.nan, "loglik": np.nan,
                         "AIC": np.inf, "params": {}, "tau": np.nan,
                         "lam_lower": np.nan, "lam_upper": np.nan,
                         "err": str(e)})
    tdf = pd.DataFrame(rows)
    tdf["dAIC"] = tdf["AIC"] - tdf["AIC"].min()
    return tdf.sort_values("AIC").reset_index(drop=True)


def pair_sample(slot, v1, v2, msk):
    """窗口内两变量配对样本(展平对齐;任一 nan 段剔除)。"""
    x = slot[v1][msk].reshape(-1)
    y = slot[v2][msk].reshape(-1)
    m = np.isfinite(x) & np.isfinite(y)
    return x[m], y[m], int(m.sum())


def _sel_figure(pid, plabel, v1, v2, margs, u, v, x, y, best, tau_emp, n):
    """首月选型图:(a) 伪观测+当选 copula 密度等高线;(b) 原始残差联合分布。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6),
                             constrained_layout=True)
    ax = axes[0]
    hb = ax.hexbin(u, v, gridsize=45, mincnt=1, cmap="viridis",
                   linewidths=0, norm=matplotlib.colors.LogNorm())
    cb = fig.colorbar(hb, ax=ax, shrink=0.85)
    cb.set_label("样本数(对数)", fontsize=9)
    gg = np.linspace(0.004, 0.996, 160)
    UU, VV = np.meshgrid(gg, gg)
    with np.errstate(all="ignore"):
        lvd = cj._LOGC[best["family"]](UU, VV, **best["params"]) / np.log(10)
    ax.contour(UU, VV, lvd, levels=np.arange(-6, 1), colors="white",
               linewidths=0.9)
    ax.set_xlabel(r"伪观测 $u=\hat F_x(x)$")
    ax.set_ylabel(rf"伪观测 $v=\hat F_y(y)$")
    ax.set_title(f"(a) 伪观测与当选 {cj.COP_NAME[best['family']]} 密度等高线",
                 loc="left", fontsize=10.5)

    ax = axes[1]
    hb = ax.hexbin(x, y, gridsize=45, mincnt=1, cmap="viridis",
                   linewidths=0, norm=matplotlib.colors.LogNorm())
    cb = fig.colorbar(hb, ax=ax, shrink=0.85)
    cb.set_label("样本数(对数)", fontsize=9)
    pear = float(st.pearsonr(x, y)[0])
    unit2 = VARS[v2][1]
    ax.set_xlabel("电价残差 e_price (元/kWh)")
    ax.set_ylabel(f"{VARS[v2][0]} ({unit2})")
    txt = (f"copula: {cj.COP_NAME[best['family']]}\n"
           f"参数: {json.dumps(best['params'])}\n"
           f"Kendall tau={best['tau']:.3f} (经验 {tau_emp:.3f})\n"
           f"Pearson r={pear:.3f}\n"
           f"尾依赖 λL={best['lam_lower']:.3f}, λU={best['lam_upper']:.3f}")
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", fontsize=8.6,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.6",
                      alpha=0.92))
    ax.set_title("(b) 原始残差联合分布", loc="left", fontsize=10.5)
    fig.suptitle(f"联合分布选型: {plabel}(首月 2025-01-09~01-31, n={n};"
                 f"边际族 {margs[v1]}/{margs[v2]} 固定,仅重估参数)",
                 fontsize=11.5, x=0.01, ha="left")
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"fig_joint_sel_{pid}.png")
    plt.close(fig)
    print(f"  图已落盘: figures/fig_joint_sel_{pid}.png", flush=True)


def main():
    slot = {k: pd.read_csv(RESULTS / f"resid_slot_{n}.csv", index_col=0)
            .to_numpy(float)
            for k, n in (("e_price", "price"), ("e_load", "load"),
                         ("r_pv", "pv"))}
    dts = pd.read_csv(RESULTS / "resid_slot_price.csv",
                      index_col=0).index.to_numpy()
    with open(RESULTS / "family_selected.json", encoding="utf-8") as f:
        famsel = json.load(f)
    margs = {k: famsel[k]["family"] for k in ("e_price", "e_load", "r_pv")}
    msk = (dts >= FIRST_MONTH[0]) & (dts <= FIRST_MONTH[1])
    assert msk.sum() == 23, msk.sum()

    spec, sel_rows = {}, []
    for pid, plabel, v1, v2 in PAIRS:
        x, y, n = pair_sample(slot, v1, v2, msk)
        print(f"\n[{pid}] {plabel}  首月样本 n={n}")
        # ---- 边际(族固定,附全族 AIC 佐证) ----
        mf1 = margin_aic(x, VARS[v1][2])
        mf2 = margin_aic(y, VARS[v2][2])
        a1, _ = cj.fit_margin(margs[v1], x)
        a2, _ = cj.fit_margin(margs[v2], y)
        for tag, vkey, tdf, args in (("边际:x", v1, mf1, a1),
                                     ("边际:y", v2, mf2, a2)):
            best = tdf.iloc[0]
            for _, r in tdf.iterrows():
                sel_rows.append({"pair": pid, "component": tag,
                                 "variable": vkey, "family": r["family"],
                                 "k": r["k"],
                                 "loglik": round(r["loglik"], 2) if np.isfinite(
                                     r["loglik"]) else np.nan,
                                 "AIC": round(r["AIC"], 2),
                                 "dAIC": round(r["dAIC"], 2),
                                 "params": str(r["args"]),
                                 "selected": int(r["family"] == best["family"])})
            print(f"  {tag}({vkey}) 当选 {best['family']} "
                  f"args={best['args']} (dAIC_2nd={tdf.iloc[1]['dAIC']:.1f})")

        # ---- copula 选型 ----
        u = cj.pseudo_obs(x, margs[v1], a1)
        v = cj.pseudo_obs(y, margs[v2], a2)
        cdf = copula_aic(u, v)
        best = cdf.iloc[0]
        for _, r in cdf.iterrows():
            sel_rows.append({"pair": pid, "component": "copula",
                             "variable": f"({v1},{v2})",
                             "family": r["family"], "k": r["k"],
                             "loglik": round(r["loglik"], 2) if np.isfinite(
                                 r["loglik"]) else np.nan,
                             "AIC": round(r["AIC"], 2),
                             "dAIC": round(r["dAIC"], 2),
                             "params": json.dumps(r["params"]),
                             "tau": round(r["tau"], 4) if np.isfinite(
                                 r["tau"]) else np.nan,
                             "selected": int(r["family"] == best["family"])})
        print(cdf[["family", "k", "AIC", "dAIC", "tau",
                   "lam_lower", "lam_upper"]].round(4).to_string(index=False))
        print(f"  copula 当选 {best['family']} params={best['params']}")
        tau_emp = float(st.kendalltau(x, y)[0])
        print(f"  经验 Kendall tau={tau_emp:.4f}; 尾依赖 "
              f"lam_L={best['lam_lower']:.4f}, lam_U={best['lam_upper']:.4f}")

        spec[pid] = {
            "label": plabel, "n_first_month": int(n),
            "margin_x": {"variable": v1, "family": margs[v1],
                         "args": [float(t) for t in a1]},
            "margin_y": {"variable": v2, "family": margs[v2],
                         "args": [float(t) for t in a2]},
            "copula": {"family": str(best["family"]),
                       "params": {k: float(v) for k, v in
                                  best["params"].items()},
                       "loglik": float(best["loglik"]),
                       "AIC": float(best["AIC"]), "tau": float(best["tau"]),
                       "lam_lower": float(best["lam_lower"]),
                       "lam_upper": float(best["lam_upper"])},
            "tau_empirical": tau_emp}
        _sel_figure(pid, plabel, v1, v2, margs, u, v, x, y, best, tau_emp, n)

    pd.DataFrame(sel_rows).to_csv(RESULTS / "joint_family_selection.csv",
                                  index=False, encoding="utf-8-sig")
    spec["_meta"] = {
        "首月": f"{FIRST_MONTH[0]}..{FIRST_MONTH[1]}",
        "copula候选": list(cj.COP_CANDS),
        "边际族来源": "单变量包首月选型(family_selected.json),全年固定",
        "口径": "段级残差全池化;pair2 仅光伏活跃段;伪观测=参数化边际 CDF;"
                "copula AIC 选型一次定死,逐日只重估参数(见 step6)",
        "日期覆盖": f"{dts[0]}..{dts[-1]}"}
    with open(RESULTS / "joint_family_selected.json", "w",
              encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, indent=1)
    print("\nstep5_joint_select 完成: 联合选型",
          {p: spec[p]["copula"]["family"] for p, _, _, _ in PAIRS})


if __name__ == "__main__":
    main()


