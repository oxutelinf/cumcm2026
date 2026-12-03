# -*- coding: utf-8 -*-
"""step3:逐日因果拟合三变量残差分布参数(多进程并行)。

对预报覆盖内第 t 天(2025-01-10..12-31 共 356 个拟合日),只用日历上
严格早于 t 的日子(即 t-1 及之前)的残差,按 step2 选定的族重估参数;
拟合单元 = (日, 小时),样本 = 该小时 6 段 x 全部过去日(walk_fits 同法)。
窗口随 t 扩展:负载/电价每单元 6(t-1-8) 段样本,光伏仅活跃段。

产出:results/daily_fits.npz(356 个逐日 dict,单元 schema 与
      walk_fits.npz 一致:param{family,args,lo,hi,n}/ecdf{samples}/zero),
      results/daily_params.csv(每天每变量每小时的函数参数,长表)。
复现:python code/step3_daily_fits.py   (24 进程,约 1-3 分钟)
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from common import ROOT, RESULTS, FAM_PARAMS, fit_cell, resid_slots

N_WORKERS = 24

_G = {}


def _init(E, fams):
    """每工作进程载入一次残差矩阵与选型结果。"""
    _G["E"] = E
    _G["fams"] = fams


def _fit_day(j):
    """拟合扩展窗口第 j 日(0 基),只用位置 < j 的残差行。"""
    E, fams = _G["E"], _G["fams"]
    d = {"date": E["dates"][j]}
    for vkey in ("e_load", "r_pv", "e_price"):
        A, fam = E[vkey], fams[vkey]
        cells = []
        for h in range(24):
            x = A[:j, h * 6:(h + 1) * 6].ravel()
            x = x[np.isfinite(x)]
            try:
                cells.append(fit_cell(vkey, fam, x))
            except Exception:
                cells.append({"method": "fail", "n": int(x.size)})
        d[vkey] = cells
    return j, d


def cell_row(vkey, j, date, h, c):
    """单元 dict -> 参数长表一行(列对齐 FAM_PARAMS 命名)。"""
    row = {"variable": vkey, "day": j - 1, "date": date, "hour": h + 1,
           "method": c["method"], "family": c.get("family", ""),
           "df": np.nan, "shape": np.nan, "mu": np.nan, "sigma": np.nan,
           "n": c.get("n", np.nan), "lo": c.get("lo", np.nan),
           "hi": c.get("hi", np.nan)}
    if c["method"] == "param":
        vals = dict(zip(FAM_PARAMS[c["family"]], c["args"]))
        for k in ("df", "shape", "mu", "sigma"):
            if k in vals:
                row[k] = vals[k]
    return row


def main():
    t0 = time.time()
    dts, e_load, r_pv, e_price = resid_slots()
    with open(RESULTS / "family_selected.json", encoding="utf-8") as f:
        fams = {k: v["family"] for k, v in json.load(f).items()
                if k != "_meta"}
    print(f"选型族: {fams};拟合日 2025-01-10..{dts[-1]} 共 {len(dts) - 1} 天, "
          f"{N_WORKERS} 进程", flush=True)

    E = {"dates": list(dts), "e_load": e_load, "r_pv": r_pv,
         "e_price": e_price}
    days = np.empty(len(dts) - 1, dtype=object)
    rows, n_fail, n_ecdf, n_zero = [], 0, 0, 0
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init,
                             initargs=(E, fams)) as ex:
        futs = [ex.submit(_fit_day, j) for j in range(1, len(dts))]
        for k, fut in enumerate(as_completed(futs), 1):
            j, d = fut.result()
            days[j - 1] = d
            for vkey in ("e_load", "r_pv", "e_price"):
                for h, c in enumerate(d[vkey]):
                    rows.append(cell_row(vkey, j, d["date"], h, c))
                    n_fail += c["method"] == "fail"
                    n_ecdf += c["method"] == "ecdf"
                    n_zero += c["method"] == "zero"
            if k % 50 == 0 or k == len(futs):
                print(f"  拟合 {k}/{len(futs)} 天 ({time.time() - t0:.0f}s)",
                      flush=True)

    np.savez(RESULTS / "daily_fits.npz", days=days)
    df = pd.DataFrame(rows)
    for c in ("df", "shape", "mu", "sigma", "lo", "hi"):
        df[c] = df[c].round(6)
    df.to_csv(RESULTS / "daily_params.csv", index=False,
              encoding="utf-8-sig")

    print(f"完成 -> daily_fits.npz + daily_params.csv "
          f"({len(df)} 行, {time.time() - t0:.0f}s)")
    print(f"  单元方法计数: param={ (df['method']=='param').sum() }, "
          f"ecdf={n_ecdf}, zero={n_zero}, fail={n_fail}")
    for vkey in ("e_load", "r_pv", "e_price"):
        sub = df[(df["variable"] == vkey) & (df["method"] == "param")]
        last = sub[sub["date"] == dts[-1]]
        print(f"  [{vkey}] {fams[vkey]} 族 末日中位: "
              + ", ".join(f"{k}={last[k].median():.4g}"
                          for k in ("df", "shape", "mu", "sigma")
                          if last[k].notna().any()))


if __name__ == "__main__":
    main()
