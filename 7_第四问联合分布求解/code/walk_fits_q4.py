# -*- coding: utf-8 -*-
"""问题4 步骤2:联合分布逐日扩展窗口因果拟合缓存 walk_fits_q4.npz。

对优化期第 k 天(di=31..364,2025-02-01..12-31),只用日历上严格早于该日、
且三点预报覆盖(di>=8,2025-01-09 起)的历史日样本拟合(与 问题2随机规划/
walk_fits.py 的因果纪律一致)。电价点预报来自 q4_step1_price_fcst.py 的
逐日重训滚动预测,负载/光伏点预报来自 step0_rf_ext 的扩展预报。

逐日缓存 schema(days[pos],pos=0..333):
  date       日期
  fL         负载日因子边际族 {family,args,lo,hi}
  gP         光伏能量日因子边际族(同上)
  fc         电价日因子条件结构 {beta:[b0,bL,bP], resid:{family,args,lo,hi}}
  loadblk    负载时段残差 r^L 按 24 小时块的边际族 list
  pv         光伏段相对误差族(与 walk_fits.py pv_q2 同法:param/ecdf/zero)
  priceblk   电价时段残差条件回归 list[24]{beta:[a,gL,gP], resid:{...}},
             仅活跃段(FP>=50kW)样本;全休眠块退化为仅截距(beta 后两项为 0)
  ecblk      电价时段误差 e^c 按 24 小时块的边际族(naive 独立基线抽样用)

分布族集 {norm,laplace,logistic,t} AIC 选型(与 walk_fits.fit_load 同法),
参数族/经验分布协议与 walk_fits.fit_pv_q2 同法。
产出:results/walk_fits_q4.npz(object 数组,334 逐日 dict)。
复现:python code/walk_fits_q4.py   (SEED 无关,纯拟合)
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

HERE = Path(__file__).resolve().parent
Q4 = HERE.parent
_cand = [Q4 / "data", Q4.parent / "data"]
ATT = next(p for p in _cand if (p / "附件2.xlsx").exists())
RES = Q4 / "results"

PV_THRES = 50.0
FAMS = ("norm", "laplace", "logistic", "t")
FIXED_PV = {"gamma": {"floc": 0}, "weibull_min": {"floc": 0},
            "lognorm": {"floc": 0}}


def log(msg):
    print(msg, flush=True)


def fit_family(e):
    """四族 AIC 选型 + 历史极差(截断用),与 walk_fits.fit_load 同法。"""
    best = None
    for fam in FAMS:
        try:
            res = getattr(st, fam).fit(e)
            ll = getattr(st, fam).logpdf(e, *res).sum()
            aic = 2 * len(res) - 2 * ll
            if best is None or aic < best[1]:
                best = (fam, aic, tuple(float(x) for x in res))
        except Exception:
            continue
    assert best is not None, "四族拟合全部失败"
    return {"family": best[0], "args": list(best[2]),
            "lo": float(e.min()), "hi": float(e.max())}


def fit_ols(y, Xcols):
    """OLS + 残差族;Xcols (n,k) 已含截距列。"""
    beta, *_ = np.linalg.lstsq(Xcols, y, rcond=None)
    resid = y - Xcols @ beta
    return {"beta": [float(v) for v in beta],
            "resid": fit_family(resid)}


def fit_pv_q2(r):
    """光伏相对误差:n>=30 参数族/ecdf/zero,与 walk_fits.fit_pv_q2 同法。"""
    if r.size >= 30:
        best = None
        for fam in ("gamma", "weibull_min", "lognorm", "norm"):
            try:
                res = getattr(st, fam).fit(r, **FIXED_PV.get(fam, {}))
                ll = getattr(st, fam).logpdf(r, *res).sum()
                aic = 2 * len(res) - 2 * ll
                if best is None or aic < best[1]:
                    best = (fam, aic, tuple(float(x) for x in res))
            except Exception:
                continue
        if best is not None:
            return {"method": "param", "family": best[0], "args": list(best[2])}
    if r.size > 0:
        return {"method": "ecdf",
                "samples": [round(float(v), 6) for v in np.sort(r)]}
    return {"method": "zero", "n": 0}


def load_all_inputs():
    """-> dates(365,), L/P/C(365,144), FLx/FPx/FCx(357,144) 与行对齐映射。"""
    ld = pd.read_excel(ATT / "附件2.xlsx", sheet_name="小区负载")
    pv = pd.read_excel(ATT / "附件2.xlsx", sheet_name="光伏发电实际功率")
    pr = pd.read_excel(ATT / "附件4.xlsx")
    dates = pd.to_datetime(ld.iloc[:, 0]).dt.strftime("%Y-%m-%d").to_numpy()
    assert (pd.to_datetime(pv.iloc[:, 0]).dt.strftime("%Y-%m-%d").to_numpy()
            == dates).all()
    assert (pd.to_datetime(pr.iloc[:, 0]).dt.strftime("%Y-%m-%d").to_numpy()
            == dates).all()
    L = ld.iloc[:, 1:].to_numpy(float)
    P = pv.iloc[:, 1:].to_numpy(float)
    C = pr.iloc[:, 1:].to_numpy(float)

    exts = {}
    for nm, fn in (("FL", "q2_pred_rf_ext_load.csv"),
                   ("FP", "q2_pred_rf_ext_pv.csv"),
                   ("FC", "q4_forecasts_price_ext.csv")):
        df = pd.read_csv(RES / fn, index_col=0)
        d = pd.to_datetime(df.index.astype(str)).strftime("%Y-%m-%d")
        exts[nm] = (d.to_numpy(), df.to_numpy(float))
    d0 = exts["FL"][0]
    for nm in ("FP", "FC"):
        assert (exts[nm][0] == d0).all(), f"{nm} 覆盖日期与负载扩展预报不一致"
    return dates, L, P, C, exts


def main():
    t0 = time.time()
    dates, L, P, C, exts = load_all_inputs()
    ex = {d: i for i, d in enumerate(exts["FL"][0])}
    FLx, FPx, FCx = exts["FL"][1], exts["FP"][1], exts["FC"][1]
    log(f"输入:实际 (365,144),扩展预报 {FLx.shape[0]} 天 "
        f"({exts['FL'][0][0]}..{exts['FL'][0][-1]})")

    out = np.empty(334, dtype=object)
    for pos, di in enumerate(range(31, 365)):
        cal = np.array([i for i in range(di) if str(dates[i]) in ex])
        ext = np.array([ex[str(dates[i])] for i in cal])

        eL = L[cal] - FLx[ext]                     # (n,144) 负载误差
        eP = P[cal] - FPx[ext]
        eC = C[cal] - FCx[ext]
        fL_h = eL.mean(1)
        fC_h = eC.mean(1)
        m_act = FPx[ext] >= PV_THRES               # (n,144) 活跃掩码
        num = np.where(m_act, P[cal], 0.0).sum(1)
        den = np.where(m_act, FPx[ext], 0.0).sum(1)
        ok = den > 1e-6
        gP_h = np.full(cal.size, np.nan)
        gP_h[ok] = num[ok] / den[ok] - 1.0

        d = {"date": str(dates[di])}
        d["fL"] = fit_family(fL_h)
        d["gP"] = fit_family(gP_h[ok])
        vm = ok & np.isfinite(gP_h)                # 回归用三量齐全的行
        X = np.column_stack([np.ones(vm.sum()), fL_h[vm], gP_h[vm]])
        d["fc"] = fit_ols(fC_h[vm], X)

        rL = eL - fL_h[:, None]
        rC = eC - fC_h[:, None]
        d["loadblk"] = [fit_family(rL[:, h * 6:(h + 1) * 6].ravel())
                        for h in range(24)]
        d["pv"] = []
        for h in range(24):
            cols = slice(h * 6, (h + 1) * 6)
            fp = FPx[ext][:, cols]
            m = fp >= PV_THRES
            r = P[cal][:, cols][m] / np.maximum(fp[m], 1e-9)
            r = np.maximum(r, 1e-3)
            d["pv"].append(fit_pv_q2(r))

        d["priceblk"] = []
        d["ecblk"] = []
        for h in range(24):
            cols = slice(h * 6, (h + 1) * 6)
            mm = m_act[:, cols]
            nact = int(mm.sum())
            if nact >= 30:
                Xb = np.column_stack([np.ones(nact),
                                      rL[:, cols][mm], eP[:, cols][mm]])
                d["priceblk"].append(fit_ols(rC[:, cols][mm], Xb))
            else:                                   # 夜间/低光伏块:仅截距
                yy = rC[:, cols].ravel()
                d["priceblk"].append(
                    {"beta": [float(yy.mean()), 0.0, 0.0],
                     "resid": fit_family(yy - yy.mean())})
            d["ecblk"].append(fit_family(eC[:, cols].ravel()))

        out[pos] = d
        if (pos + 1) % 50 == 0:
            log(f"  walk_q4 拟合 {pos + 1}/334 天 ({time.time() - t0:.0f}s)")

    np.savez(RES / "walk_fits_q4.npz", days=out)
    log(f"完成 334 天缓存 -> {RES / 'walk_fits_q4.npz'} ({time.time() - t0:.0f}s)")
    for pos in (0, 100, 333):
        dd = out[pos]
        b = dd["fc"]["beta"]
        log(f"  day{pos} {dd['date']}: fc=b0{b[0]:+.4f} bL{b[1]:+.2e} "
            f"bP{b[2]:+.3f} resid[{dd['fc']['resid']['family']}"
            f" scale={dd['fc']['resid']['args'][-1]:.4f}"
            f"] fL[{dd['fL']['family']}] 块12 priceblk beta="
            f"{[round(v, 6) for v in dd['priceblk'][12]['beta']]}")


if __name__ == "__main__":
    main()
