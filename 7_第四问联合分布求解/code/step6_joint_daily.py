# -*- coding: utf-8 -*-
"""step6:两个联合分布的逐日因果拟合(扩展窗口,顺序执行+暖启动)。

对预报覆盖内每个拟合日 t(2025-01-10..12-31,扩展窗口;另补 2025-01-09 回退行):
  pair1 (e_price, e_load): 只用 t-1 日及之前的全部 144 段配对样本;
  pair2 (e_price, r_pv):   只用 t-1 日及之前的光伏活跃段配对样本。
边际族与 copula 族由 step5 首月选型一次定死,逐日只重估参数。
实现说明:本机多进程在低内存下偶发 scipy 导入崩溃(见 _spawn_test),故用顺序
执行;暖启动(用前一日参数作初值)+子样本上限(边际 12000,copula 8000,
种子 42)控制耗时,约 15-20 分钟。

产出:results/joint_daily_params.csv(每天 x 两对联合分布的完整参数长表,
     求解问题4时按日期+pair 直接取行),results/joint_daily_fits.npz(缓存)。
复现:python code/step6_joint_daily.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
import time

import numpy as np
import pandas as pd

from common import RESULTS, FAM_PARAMS
import common_joint as cj

PAIRS = [("price_load", "电价残差-负载残差", "e_price", "e_load"),
         ("price_pv", "电价残差-光伏相对残差", "e_price", "r_pv")]
FALLBACK_WINDOW = 23        # 首个记录日无更早历史,回退用首月选型窗(1/9-1/31)

_SLOT, _DTS, _WARM = None, None, {}


def _fit_pair(mrows, v1, v2, mfam1, mfam2, copfam, pid):
    """给定历史行掩码,拟合一个联合分布,返回参数 dict(展平列)。"""
    x = _SLOT[v1][mrows].reshape(-1)
    y = _SLOT[v2][mrows].reshape(-1)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    out = {"n_samples": int(x.size)}
    a1, _ = cj.fit_margin(mfam1, x)
    a2, _ = cj.fit_margin(mfam2, y)
    for pre, fam, args in (("mp", mfam1, a1), ("mo", mfam2, a2)):
        out[f"{pre}_family"] = fam
        vals = dict(zip(FAM_PARAMS[fam], args))
        out[f"{pre}_df"] = vals.get("df", np.nan)
        out[f"{pre}_mu"] = vals.get("mu", np.nan)
        out[f"{pre}_sigma"] = vals.get("sigma", np.nan)
    u = cj.pseudo_obs(x, mfam1, a1)
    v = cj.pseudo_obs(y, mfam2, a2)
    params, ll = cj.fit_copula(copfam, u, v, warm=_WARM.get(pid))
    if params:
        _WARM[pid] = dict(params)
    out["cop_family"] = copfam
    out["cop_rho"] = params.get("rho", np.nan)
    out["cop_nu"] = params.get("nu", np.nan)
    out["cop_theta"] = params.get("theta", np.nan)
    out["tau"] = cj.kendall_tau_of(copfam, params) if params else 0.0
    lam_l, lam_u = cj.tail_dep(copfam, params) if params else (0.0, 0.0)
    out["lam_lower"], out["lam_upper"] = lam_l, lam_u
    out["loglik"] = ll
    out["aic"] = 2 * len(params) - 2 * ll
    out["n_cop"] = int(min(len(u), cj.COP_CAP))
    return out


def main():
    t0 = time.time()
    global _SLOT, _DTS
    with open(RESULTS / "joint_family_selected.json", encoding="utf-8") as f:
        spec = json.load(f)
    _SLOT = {k: pd.read_csv(RESULTS / f"resid_slot_{n}.csv", index_col=0)
             .to_numpy(float)
             for k, n in (("e_price", "price"), ("e_load", "load"),
                          ("r_pv", "pv"))}
    _DTS = pd.read_csv(RESULTS / "resid_slot_price.csv",
                       index_col=0).index.to_numpy()
    n_days = len(_DTS)
    print("联合设定: " + ", ".join(
        f"{p}:{spec[p]['copula']['family']}" for p, _, _, _ in PAIRS), flush=True)
    print(f"拟合日 {_DTS[0]}..{_DTS[-1]} 共 {n_days} 天"
          f"(首日回退用首月选型窗),顺序执行", flush=True)

    rows, n_fail = [], 0
    for j in range(n_days):
        fb = 0
        j_end = j if j > 0 else FALLBACK_WINDOW
        if j == 0:
            fb = 1        # 首个记录日无更早历史:回退用首月选型窗,如实标记
        mrows = np.zeros(n_days, bool)
        mrows[:j_end] = True
        for pid, plabel, v1, v2 in PAIRS:
            sp = spec[pid]
            base = {"date": _DTS[j], "pair": pid, "pair_label": plabel,
                    "win_start": _DTS[0], "win_end": _DTS[j_end - 1],
                    "n_days": int(j_end), "fallback": fb}
            try:
                r = _fit_pair(mrows, v1, v2, sp["margin_x"]["family"],
                              sp["margin_y"]["family"],
                              sp["copula"]["family"], pid)
            except Exception as e:                       # 单元失败不中断
                n_fail += 1
                r = {"n_samples": np.nan, "mp_family": sp["margin_x"]["family"],
                     "mo_family": sp["margin_y"]["family"],
                     "cop_family": sp["copula"]["family"], "fail": str(e)[:80]}
            base.update(r)
            rows.append(base)
        if (j + 1) % 30 == 0 or j + 1 == n_days:
            print(f"  拟合 {j+1}/{n_days} 天 ({time.time()-t0:.0f}s)",
                  flush=True)

    df = pd.DataFrame(rows)
    order = {"price_load": 0, "price_pv": 1}
    df["_o"] = df["pair"].map(order)
    df = df.sort_values(["date", "_o"]).drop(columns="_o").reset_index(
        drop=True)
    num = [c for c in df.columns if c not in
           ("date", "pair", "pair_label", "win_start", "win_end",
            "mp_family", "mo_family", "cop_family", "fail")]
    df[num] = df[num].round(6)
    df.to_csv(RESULTS / "joint_daily_params.csv", index=False,
              encoding="utf-8-sig")
    np.savez(RESULTS / "joint_daily_fits.npz",
             rows=np.array(rows, dtype=object))
    print(f"完成 -> joint_daily_params.csv + joint_daily_fits.npz "
          f"({len(df)} 行, {time.time()-t0:.0f}s, 单元失败 {n_fail})")

    # ---- 摘要(优化期 2/1-12/31) ----
    opt = df[(df["date"] >= "2025-02-01") & (df["fallback"] == 0)]
    for pid, plabel, _, _ in PAIRS:
        s = opt[opt["pair"] == pid]
        cf = s["cop_family"].iloc[0]
        print(f"\n[{pid}] {plabel} copula={cf}")
        for c in ("cop_rho", "cop_theta", "cop_nu", "tau", "mp_sigma",
                  "mo_sigma", "mp_df", "mo_df"):
            if c in s and s[c].notna().any():
                q = s[c].quantile([0.1, 0.5, 0.9])
                print(f"  {c}: p10={q.iloc[0]:.4g} 中位={q.iloc[1]:.4g} "
                      f"p90={q.iloc[2]:.4g}")


if __name__ == "__main__":
    main()
