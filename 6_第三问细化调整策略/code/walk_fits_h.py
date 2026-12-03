# -*- coding: utf-8 -*-
"""步骤1h(先选型版):逐小时插值播报单元的因果拟合缓存 walk_fits_h.npz。

对每个优化日 k(日历日 di=31+k,2025-02-01 起),为非官方发布时刻
t∈{1..5,7..11,13..17}(t∈{6,12,18} 官方、t∈{19..23} 委托 18 点,均不建)
构造 (t,目标小时 h>=t) 单元,信息集只含严格早于 di 的样本。与
q3_播报时间/code/walk_fits_h.py(逐日 AIC 选型)的差异——先选型:

- 近端委托单元(h<k1 且 k0∈{6,12,18})解析自本包 先选型 walk 缓存
  (问题2随机规划/结果/walk_fits.npz:pv_kj 族 gamma 首月定死、参数
  逐日重估),选源与样本口径逐条不变;
- 插值单元(gkind=int)与 0 点新建单元(k0=0)的相对误差分布族不再
  逐日 AIC:首月 2025-01-01..01-31 池化样本(全部插值播报单元的
  f3h 比值 + 0 点播报 h=1..5 的 f3 比值,活跃段 g>=50kW,截尾[0,2.5])
  在 {gamma,lognorm}(floc=0) 上 AIC 一次定族,逐日只重估参数;
  blendh/off0-blend 拟合沿用定族(与 q3_先选型 pv_kj 先选型同构);
- 选源协议不变(ml/f3h/blendh 共同活跃样本 MAE,并列取 ml,n<30 回退 ml;
  off0 用 f3/blend)。

产出:results/walk_fits_h.npz(object 数组,334 个逐日 dict),每日
{"date", "cells": {f"{t}_{h}": cell}};cell 结构与 q3_播报时间 完全一致:
  {"source": "ml"|"f3"|"blend"|"f3h"|"blendh", "n": int,
   "gkind": "off"|"int", "ep": k0(gkind=off 时),
   "kj_key": 官方缓存 pv_kj 键(委托官方 f3 源)或 "fit": 拟合 dict}。
选型结果落 results/family_selected_pv_kj_h.json。
消费方 q3_common.make_scen_raw。
复现:python code/walk_fits_h.py [--limit N]
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import q3_common as qc                              # noqa: E402

ROOT = qc.ROOT
PKG_RES = ROOT / "问题2随机规划" / "结果"            # 先选型 walk 缓存所在
FAMS_H = ("gamma", "lognorm")                        # 点值相对误差族集(q3_先选型 同)
FIRST_MONTH = ("2025-01-01", "2025-01-31")           # 选型首月(附件3 全年可得)


def fit_kj_fixed(fam, r):
    """固定族(floc=0)拟合,失败/空样本回退 ecdf/zero(q3_先选型 fit_kj_fixed 同法)。"""
    if r.size == 0:
        return {"method": "zero", "n": 0}
    if fam is not None:
        try:
            args = getattr(st, fam).fit(r, floc=0)
            ll = float(np.sum(getattr(st, fam).logpdf(r, *args)))
            if np.isfinite(ll):
                return {"method": "param", "family": fam,
                        "args": [float(v) for v in args]}
        except Exception:
            pass
    return {"method": "ecdf",
            "samples": [round(float(v), 6) for v in np.sort(r)]}


def pick_source(ml_ext, g_ext, act_ext, n, f3_name, blend_name):
    """三源选源:共同活跃样本 MAE 最小,并列取 ml,n<30 回退 ml(定版同法)。"""
    if n < 30:
        return "ml"
    mae = {"ml": float(np.abs(ml_ext - act_ext).mean()),
           f3_name: float(np.abs(g_ext - act_ext).mean()),
           blend_name: float(np.abs(0.5 * (ml_ext + g_ext) - act_ext).mean())}
    return min(("ml", f3_name, blend_name),
               key=lambda s: (mae[s], 0 if s == "ml" else 1))


def select_family_h(F3, act_h):
    """插值单元族选型:首月池化样本在 FAMS_H 上 AIC(floc=0),一次定死。

    池化口径:全部插值单元 (t,h) 的插值播报比值 + 0 点播报 h=1..5 比值
    (活跃段 g>=PV_THRES,截尾 [0,R_MAX]),与 q3_先选型 select_kj_family
    (官方 (ep,j) 池化)同构;选出的族同时用于 f3h/blendh/off0-f3/off0-blend。
    """
    past = np.arange(31)                             # 日历 1/1..1/31
    xs = []
    for di in past:
        for t in range(1, 18):
            if t % 6 == 0:
                continue
            k0 = 6 * (t // 6)
            k1 = k0 + 6
            lam = (t - k0) / 6.0
            for h in range(k1, 24):                  # 插值播报覆盖段
                g = (1 - lam) * F3[di, k0 // 6, h - k0] \
                    + lam * F3[di, k1 // 6, h - k1]
                if g >= qc.PV_THRES:
                    xs.append(min(act_h[di, h] / g, qc.R_MAX))
        for h in range(1, 6):                        # 0 点播报近端目标
            g = F3[di, 0, h]
            if g >= qc.PV_THRES:
                xs.append(min(act_h[di, h] / g, qc.R_MAX))
    x = np.array(xs)
    rows, best = [], None
    for fam in FAMS_H:
        try:
            args = getattr(st, fam).fit(x, floc=0)
            ll = float(np.sum(getattr(st, fam).logpdf(x, *args)))
            aic = 4.0 - 2.0 * ll
            rows.append({"family": fam, "k": 2, "loglik": round(ll, 2),
                         "AIC": round(aic, 2), "n": int(x.size)})
            if np.isfinite(aic) and (best is None or aic < best[1]):
                best = (fam, aic)
        except Exception:
            rows.append({"family": fam, "k": 2, "loglik": np.nan,
                         "AIC": np.inf, "n": int(x.size)})
    assert best is not None, "插值单元首月选型全部失败"
    return best[0], rows, x


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="仅拟合前 N 天(试跑)")
    args = ap.parse_args()

    t0 = time.time()
    adates, _, _ = qc.sc.load_actuals()
    f3dates, F3 = qc.load_pv_fcst3()
    assert (f3dates == adates).all(), "附件3 与附件2 日期不一致"
    act_h = qc.hourly_pv_actual()
    hcols = qc.sc.hour_cols()
    walk = list(np.load(PKG_RES / "walk_fits.npz", allow_pickle=True)["days"])

    FLx = pd.read_csv(qc.RES / "q2_pred_rf_ext_load.csv", index_col=0)
    FPx = pd.read_csv(qc.RES / "q2_pred_rf_ext_pv.csv", index_col=0)
    ex = {str(d)[:10]: i for i, d in enumerate(FLx.index)}
    FP_h = np.stack([FPx.to_numpy(float)[:, c].mean(axis=1)
                     for c in hcols], axis=1)          # (357,24)

    # ---- 族首月选型(一次定死) ----
    fam_h, h_rows, h_x = select_family_h(F3, act_h)
    out_sel = {"pv_kj_h": {"family": fam_h, "n": int(h_x.size)},
               "_meta": {"首月": f"{FIRST_MONTH[0]}..{FIRST_MONTH[1]}",
                         "口径": "插值播报单元 f3h 比值 + 0 点播报 f3 比值池化;"
                                 "{gamma,lognorm}(floc=0) AIC,族全年固定;"
                                 "blendh/off0-blend 沿用定族",
                         "对齐": "q3_先选型 walk_fits.py pv_kj 先选型同构"}}
    qc.RES.mkdir(parents=True, exist_ok=True)
    (qc.RES / "family_selected_pv_kj_h.json").write_text(
        json.dumps(out_sel, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"插值单元首月选型: {h_rows} -> 定族 {fam_h}", flush=True)

    days = list(range(31, 365))                      # 优化期 2/1..12/31
    if args.limit:
        days = days[: args.limit]
    out = np.empty(len(days), dtype=object)
    n_int, n_new_off, n_ecdf_h = 0, 0, 0
    for pos, di in enumerate(days):
        date = str(adates[di])[:10]
        past = np.arange(di)                    # kj 拟合:全部过去日历行
        cal = np.array([i for i in range(di) if str(adates[i])[:10] in ex])
        ext = np.array([ex[str(adates[i])[:10]] for i in cal])
        cells = {}
        off0_cache = {}                         # 0 点新建单元按 h 复用(同日同 h 输入相同)

        def make_off0(h, ml_ext, act_ext, cal_):
            """k0=0 委托单元:官方 walk 缓存无 0 点,按同法新建(固定族)。

            0 点播报对目标小时 h 的整点值 = F3[rows, 0, h](提前 h+1 小时)。"""
            nonlocal n_new_off, n_ecdf_h
            n_new_off += 1
            g3_ext = F3[cal_, 0, h].astype(float)
            g3_past = F3[past, 0, h].astype(float)
            m = (ml_ext >= qc.PV_THRES) & (g3_ext >= qc.PV_THRES)
            n_ = int(m.sum())
            src = pick_source(ml_ext[m], g3_ext[m], act_ext[m], n_,
                              "f3", "blend")
            cell = {"source": src, "n": n_, "gkind": "off", "ep": 0}
            if src == "blend":
                b = 0.5 * (ml_ext + g3_ext) >= qc.PV_THRES
                fit = fit_kj_fixed(fam_h, np.clip(
                    act_ext[b] / (0.5 * (ml_ext + g3_ext))[b], 0.0, qc.R_MAX))
            elif src == "f3":
                mp = g3_past >= qc.PV_THRES
                fit = fit_kj_fixed(fam_h, np.clip(
                    act_h[past, h][mp] / g3_past[mp], 0.0, qc.R_MAX))
            else:
                fit = None
            n_ecdf_h += fit is not None and fit["method"] == "ecdf"
            if fit is not None:
                cell["fit"] = fit
            return cell

        for t in range(1, 24):
            if t % 6 == 0 or t >= 19:
                continue                        # 官方时刻/委托 18 点,不建
            k0 = 6 * (t // 6)
            k1 = k0 + 6
            for h in range(t, 24):
                ml_ext = FP_h[ext, h]
                act_ext = act_h[cal, h]
                if h < k1:                      # 近端:委托官方 k0
                    if k0 == 0:                 # 0 点单元官方缓存没有,新建
                        cell = off0_cache.get(h)
                        if cell is None:
                            cell = make_off0(h, ml_ext, act_ext, cal)
                            off0_cache[h] = cell
                    else:                       # k0∈{6,12,18}:解析先选型缓存
                        ocell = walk[pos]["smap"][f"{k0}_{h}"]
                        cell = {"source": ocell["source"], "n": ocell["n"],
                                "gkind": "off", "ep": k0}
                        if ocell["source"] == "blend":
                            cell["fit"] = ocell["fit"]
                        elif ocell["source"] == "f3":
                            cell["kj_key"] = f"{k0}_{h - k0 + 1}"
                else:                           # 远端:插值播报单元(固定族)
                    n_int += 1
                    g_int_ext = interp_vec(F3, cal, t, h)
                    g_int_past = interp_vec(F3, past, t, h)
                    blend_ext = 0.5 * (ml_ext + g_int_ext)
                    m = (ml_ext >= qc.PV_THRES) & (g_int_ext >= qc.PV_THRES)
                    n = int(m.sum())
                    src = pick_source(ml_ext[m], g_int_ext[m],
                                      act_ext[m], n, "f3h", "blendh")
                    cell = {"source": src, "n": n, "gkind": "int"}
                    if src == "f3h":
                        mp = g_int_past >= qc.PV_THRES
                        fit = fit_kj_fixed(fam_h, np.clip(
                            act_h[past, h][mp] / g_int_past[mp],
                            0.0, qc.R_MAX))
                    elif src == "blendh":
                        b = blend_ext >= qc.PV_THRES
                        fit = fit_kj_fixed(fam_h, np.clip(
                            act_ext[b] / blend_ext[b], 0.0, qc.R_MAX))
                    else:
                        fit = None
                    n_ecdf_h += fit is not None and fit["method"] == "ecdf"
                    if fit is not None:
                        cell["fit"] = fit
                cells[f"{t}_{h}"] = cell
        out[pos] = {"date": date, "cells": cells}
        if (pos + 1) % 50 == 0:
            print(f"  walk_h 拟合 {pos + 1}/{len(days)} 天 "
                  f"({time.time() - t0:.0f}s)", flush=True)

    np.savez(qc.RES / "walk_fits_h.npz", days=out)
    k0d = out[0]
    ncell = len(k0d["cells"])
    srcs = [c["source"] for c in k0d["cells"].values()]
    print(f"完成 {len(days)} 天缓存 -> {qc.RES / 'walk_fits_h.npz'} "
          f"({time.time() - t0:.0f}s)")
    print(f"  首日 {k0d['date']}: 单元数 {ncell}(期望 225 = 近端 15 新建 "
          f"+ 近端 30 委托 + 插值 180),源分布 ml/f3|f3h/blend|blendh = "
          f"{srcs.count('ml')}/"
          f"{srcs.count('f3') + srcs.count('f3h')}/"
          f"{srcs.count('blend') + srcs.count('blendh')}")
    print(f"  全程:插值单元累计 {n_int},0 点新建单元累计 {n_new_off},"
          f"固定族 ecdf 回退累计 {n_ecdf_h}")


def interp_vec(F3, rows, t, h):
    """插值播报多日版本:rows(历史日历行)对目标小时 h 的插值值 (len(rows),)。"""
    k0 = 6 * (t // 6)
    k1 = k0 + 6
    lam = (t - k0) / 6.0
    return (1 - lam) * F3[rows, k0 // 6, h - k0] \
        + lam * F3[rows, k1 // 6, h - k1]


if __name__ == "__main__":
    main()
