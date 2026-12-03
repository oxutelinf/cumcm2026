# -*- coding: utf-8 -*-
"""step2:构造三变量段级残差落表 + 第一个月残差 AIC 分布选型。

残差(357 天 x 144 段,2025-01-09..12-31,e = 实际 − 预报):
  e_load  实际负载 − RF 负载预报 (kW)
  e_price 实际电价 − RF 电价预报 (元/kWh)
  r_pv    实际/RF 光伏预报,段预报 >=50 kW 活跃段,下限 1e-3,其余 nan

选型:第一个月 = 预报覆盖首月 2025-01-09..01-31(23 天,全部残差样本)。
每变量在其族集上做 MLE + AIC(加性 {norm,laplace,logistic,t};
光伏 {gamma,weibull_min,lognorm,norm} 前三族 floc=0),另附:
  逐小时组(24 组,各 23 天 x 6 段)的 AIC 胜出计数,检验族选取的日内稳健性;
  池化样本对当选族的 KS 统计量(参数已估计,p 值仅参考)。
族一经选定全年固定,step3 逐日只重估参数。

产出:results/resid_slot_{load,pv,price}.csv(每天的预测残差,宽表),
      resid_daily_summary.csv,family_selection.csv,family_selected.json。
复现:python code/step2_resid_select.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json

import numpy as np
import pandas as pd
from scipy import stats as st

from common import (RESULTS, VARS, fit_fixed, resid_slots)

FIRST_MONTH = ("2025-01-09", "2025-01-31")


def aic_table(x, fams):
    """池化样本在族集上的 MLE + AIC 表。"""
    rows = []
    for fam in fams:
        try:
            args, ll = fit_fixed(fam, x)
            k = len(args)
            rows.append({"family": fam, "k": k, "loglik": ll,
                         "AIC": 2 * k - 2 * ll,
                         "args": [round(float(v), 6) for v in args]})
        except Exception:
            rows.append({"family": fam, "k": np.nan, "loglik": np.nan,
                         "AIC": np.inf, "args": []})
    tdf = pd.DataFrame(rows)
    tdf["dAIC"] = tdf["AIC"] - tdf["AIC"].min()
    return tdf.sort_values("AIC").reset_index(drop=True)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    dts, e_load, r_pv, e_price = resid_slots()
    months = {v: A for v, A in
              zip(("e_load", "r_pv", "e_price"), (e_load, r_pv, e_price))}

    # ---- 每天的预测残差:三张段级宽表 ----
    tcols = [f"t{i}" for i in range(1, 145)]
    for vkey, A in months.items():
        w = pd.DataFrame(np.round(A, 6), index=dts, columns=tcols)
        w.index.name = "date"
        name = {"e_load": "load", "r_pv": "pv", "e_price": "price"}[vkey]
        w.to_csv(RESULTS / f"resid_slot_{name}.csv", encoding="utf-8-sig")
        print(f"残差落表 results/resid_slot_{name}.csv {A.shape}")

    # ---- 残差日度摘要 ----
    rows = []
    for vkey, A in months.items():
        for i, d in enumerate(dts):
            x = A[i]
            x = x[np.isfinite(x)]
            rows.append({"variable": vkey, "date": d, "n": int(x.size),
                         "bias": float(x.mean()) if x.size else np.nan,
                         "std": float(x.std(ddof=1)) if x.size > 1 else np.nan,
                         "MAE": float(np.abs(x).mean()) if x.size else np.nan})
    pd.DataFrame(rows).round(6).to_csv(
        RESULTS / "resid_daily_summary.csv", index=False, encoding="utf-8-sig")

    # ---- 第一个月池化样本 ----
    msel = (dts >= FIRST_MONTH[0]) & (dts <= FIRST_MONTH[1])
    assert msel.sum() == 23, f"首月窗口异常: {msel.sum()} 天"
    print(f"\n首月样本 {FIRST_MONTH[0]}..{FIRST_MONTH[1]} 共 {msel.sum()} 天")

    sel, sel_rows = {}, []
    for vkey, (nm, unit, fams) in VARS.items():
        A = months[vkey][msel]
        x = A.ravel()
        x = x[np.isfinite(x)]
        tdf = aic_table(x, fams)
        best = tdf.iloc[0]
        sel[vkey] = {"family": str(best["family"]),
                     "args": [float(v) for v in best["args"]],
                     "n": int(x.size)}

        # 逐小时组 AIC 胜出计数(6 段 x 23 天池化)
        wins = {f: 0 for f in fams}
        for h in range(24):
            xh = A[:, h * 6:(h + 1) * 6].ravel()
            xh = xh[np.isfinite(xh)]
            if xh.size >= 10:
                wh = aic_table(xh, fams).iloc[0]["family"]
                wins[str(wh)] += 1
        tdf["hour_wins"] = tdf["family"].map(wins)

        frozen = getattr(st, str(best["family"]))(
            *[float(v) for v in best["args"]])       # 冻结分布绕开
        ks = st.kstest(x, frozen.cdf)                # scipy 1.18 kstest args 路径缺陷
        for _, r in tdf.iterrows():
            sel_rows.append({"variable": vkey, "name": nm,
                             "family": r["family"], "k": r["k"],
                             "loglik": round(r["loglik"], 2) if np.isfinite(
                                 r["loglik"]) else np.nan,
                             "AIC": round(r["AIC"], 2),
                             "dAIC": round(r["dAIC"], 2),
                             "hour_wins_24": int(r["hour_wins"]),
                             "args": str(r["args"])})
        print(f"\n[{vkey}] {nm} ({unit}) n={x.size}")
        print(tdf[["family", "k", "AIC", "dAIC", "hour_wins"]]
              .round(2).to_string(index=False))
        print(f"  当选 {best['family']} args={best['args']}, "
              f"KS stat={ks.statistic:.4f} (参数已估计,p 值仅参考)")

    pd.DataFrame(sel_rows).to_csv(
        RESULTS / "family_selection.csv", index=False, encoding="utf-8-sig")
    sel["_meta"] = {"首月": f"{FIRST_MONTH[0]}..{FIRST_MONTH[1]}",
                    "口径": "段级残差池化;加性残差四族 AIC,"
                            "光伏前三族 floc=0;族全年固定",
                    "日期覆盖": f"{dts[0]}..{dts[-1]}"}
    with open(RESULTS / "family_selected.json", "w", encoding="utf-8") as f:
        json.dump(sel, f, ensure_ascii=False, indent=1)
    print("\nstep2_resid_select 完成: 选型",
          {k: v["family"] for k, v in sel.items() if k != "_meta"})


if __name__ == "__main__":
    main()
