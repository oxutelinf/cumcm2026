# -*- coding: utf-8 -*-
"""步骤1w(先选型改造):逐日误差分布缓存 walk_fits.npz,族首月定死、参数逐日重估。

与 q3 定版 walk_fits.py(逐日四族 AIC 选型 + 参数拟合)的差异——先选型:
- 负载/光伏RF源 误差分布直接消费 残差及分布 包的逐日重训产出
  results/daily_fits.npz(e_load/r_pv;族 2025-01-09..01-31 首月 AIC 一次定死
  e_load→t、r_pv→norm,参数逐日扩展窗口重估,拟合单元/因果窗口/下限口径与
  定版逐条一致),按日期对齐映射,本脚本不再重复拟合;
- 附件3 两路(f3 整点预报/blend 混合)相对误差分布沿用定版样本口径
  (全部过去日历日、截尾[0,2.5]、(时点,提前期) 分组),但族不再逐日 AIC:
  首月 2025-01-01..01-31 池化样本在 {gamma,lognorm}(floc=0) 上 AIC 定族一次,
  逐日只重估参数;选型结果落 results/family_selected_pv_kj.json;
- 选源 smap 三源 MAE 规则不变(源选择与分布族无关)。

产出:结果/walk_fits.npz(object 数组,334 个逐日 dict,索引=优化日序 0..333
即 fdates 行序),每日 {date, load[24], pv[24], pv_kj{(ep,j)}, smap{(ep,h)}},
schema 与定版 walk_fits.npz 完全一致,消费方 step2_solve.sample_day /
q3_common.make_scen_raw 无需改动。
复现:python 问题2随机规划/walk_fits.py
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
ROOT = HERE.parent                                   # q3_先选型/
sys.path.insert(0, str(HERE))                        # sp_common(同目录)
sys.path.insert(0, str(ROOT / "code"))               # q3_common

import sp_common as sc                               # noqa: E402
import q3_common as qc                               # noqa: E402

PKG_RES = ROOT / "results"                           # 残差及分布 产出(包内)
FAMS_KJ = ("gamma", "lognorm")                       # pv_kj 族集(定版同)
FIRST_MONTH = ("2025-01-01", "2025-01-31")           # pv_kj 选型首月(附件3 全年可得)


def load_all():
    """读缓存 -> list[334] 逐日 dict(优化日序,即 fdates 行序)。

    缺文件时报错提示先运行本脚本。
    """
    p = sc.RES / "walk_fits.npz"
    if not p.exists():
        raise FileNotFoundError(
            f"{p} 不存在,先运行: python 问题2随机规划/walk_fits.py")
    return list(np.load(p, allow_pickle=True)["days"])


def fit_kj_fixed(fam, r):
    """固定族(floc=0)拟合,失败/空样本回退:ecdf / zero(定版 fit_kj 同回退)。"""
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


def select_kj_family(F3, act_h):
    """pv_kj 族选型:首月池化样本(全部 (ep,j) 组活跃段)在 FAMS_KJ 上 AIC。"""
    past = np.arange(31)                             # 日历 1/1..1/31
    xs = []
    for ep in (6, 12, 18):
        for h in range(ep, 24):
            j = h - ep + 1
            g3 = F3[past, ep // 6, j - 1]
            m = g3 >= qc.PV_THRES
            xs.append(np.clip(act_h[past, h][m] / g3[m], 0.0, qc.R_MAX))
    x = np.concatenate(xs)
    rows, best = [], None
    for fam in FAMS_KJ:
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
    assert best is not None, "pv_kj 首月选型全部失败"
    return best[0], rows, x


def main():
    t0 = time.time()
    adates, _, _ = sc.load_actuals()                 # 全年日历 (365,)
    f3dates, F3 = qc.load_pv_fcst3()
    assert (f3dates == adates).all(), "附件3 与附件2 日期不一致"
    act_h = qc.hourly_pv_actual()                    # (365,24) 小时均值
    hcols = sc.hour_cols()

    # ---- 残差及分布 逐日重训产出(先选型:族定死,参数逐日) ----
    z = np.load(PKG_RES / "daily_fits.npz", allow_pickle=True)["days"]
    dfits = {str(d["date"]): d for d in z}
    fam_sel = json.loads((PKG_RES / "family_selected.json").read_text(
        encoding="utf-8"))
    print(f"daily_fits.npz {len(dfits)} 天 "
          f"({min(dfits)}..{max(dfits)}),选型族 "
          f"e_load={fam_sel['e_load']['family']}, "
          f"r_pv={fam_sel['r_pv']['family']}", flush=True)

    # ---- ext 日索引与 ML 预报小时均值(选源用,与定版 walk_fits 同法) ----
    FLx = pd.read_csv(PKG_RES / "q2_pred_rf_ext_load.csv", index_col=0)
    FPx = pd.read_csv(PKG_RES / "q2_pred_rf_ext_pv.csv", index_col=0)
    ex = {str(d)[:10]: i for i, d in enumerate(FLx.index)}
    FP_h = np.stack([FPx.to_numpy(float)[:, c].mean(axis=1)
                     for c in hcols], axis=1)        # (357,24)

    # ---- pv_kj 族首月选型(一次定死) ----
    fam_kj, kj_rows, kj_x = select_kj_family(F3, act_h)
    out_sel = {"pv_kj": {"family": fam_kj, "n": int(kj_x.size)},
               "_meta": {"首月": f"{FIRST_MONTH[0]}..{FIRST_MONTH[1]}",
                         "口径": "附件3 两路相对误差池化;"
                                 "{gamma,lognorm}(floc=0) AIC,族全年固定",
                         "对齐": "残差及分布/results/family_selected.json "
                                 "同期先选型"}}
    (PKG_RES / "family_selected_pv_kj.json").write_text(
        json.dumps(out_sel, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"pv_kj 首月选型: {kj_rows} -> 定族 {fam_kj}", flush=True)

    days = list(range(31, 365))                      # 优化期 2/1..12/31
    out = np.empty(len(days), dtype=object)
    n_blend, n_ecdf_kj = 0, 0
    for pos, di in enumerate(days):
        date = str(adates[di])[:10]
        assert date in dfits, f"优化日 {date} 不在 daily_fits.npz"
        d = {"date": date}
        d["load"] = list(dfits[date]["e_load"])      # 直接映射(不重复拟合)
        d["pv"] = list(dfits[date]["r_pv"])
        # 严格过去的历史行(与定版同口径)
        cal = np.array([i for i in range(di) if str(adates[i])[:10] in ex])
        ext = np.array([ex[str(adates[i])[:10]] for i in cal])
        past = np.arange(di)                         # 全部过去日历行(光伏Q3)
        # 光伏 Q3:(时点,目标小时) 组,固定族重估
        kj = {}
        for ep in (6, 12, 18):
            for h in range(ep, 24):
                j = h - ep + 1
                g3 = F3[past, ep // 6, j - 1]
                m = g3 >= qc.PV_THRES
                r = np.clip(act_h[past, h][m] / g3[m], 0.0, qc.R_MAX)
                fit = fit_kj_fixed(fam_kj, r)
                n_ecdf_kj += fit["method"] == "ecdf"
                kj[f"{ep}_{j}"] = fit
        d["pv_kj"] = kj
        # 选源(时点,目标小时):ext 日上三源 MAE(定版同法,与族无关)
        smap = {}
        for ep in (6, 12, 18):
            for h in range(ep, 24):
                j = h - ep + 1
                g3 = F3[cal, ep // 6, j - 1]
                fp = FP_h[ext, h]
                act = act_h[cal, h]
                blend = 0.5 * (fp + g3)
                m = (fp >= sc.PV_THRES) & (g3 >= sc.PV_THRES)
                n = int(m.sum())
                if n < 30:
                    source = "ml"
                else:
                    mae = {"ml": float(np.abs(fp[m] - act[m]).mean()),
                           "f3": float(np.abs(g3[m] - act[m]).mean()),
                           "blend": float(np.abs(blend[m] - act[m]).mean())}
                    source = min(("ml", "f3", "blend"),
                                 key=lambda s: (mae[s], 0 if s == "ml" else 1))
                cell = {"source": source, "n": n}
                if source == "blend":
                    b = blend >= sc.PV_THRES
                    cell["fit"] = fit_kj_fixed(fam_kj,
                                               np.clip(act[b] / blend[b],
                                                       0.0, qc.R_MAX))
                    n_blend += 1
                smap[f"{ep}_{h}"] = cell
        d["smap"] = smap
        out[pos] = d
        if (pos + 1) % 50 == 0:
            print(f"  walk 缓存 {pos + 1}/{len(days)} 天 "
                  f"({time.time() - t0:.0f}s)", flush=True)

    sc.RES.mkdir(parents=True, exist_ok=True)
    np.savez(sc.RES / "walk_fits.npz", days=out)
    k0 = out[0]
    print(f"完成 {len(days)} 天缓存 -> {sc.RES / 'walk_fits.npz'} "
          f"({time.time() - t0:.0f}s)")
    print(f"  首日 {k0['date']}: load 族 "
          f"{[f['family'] for f in k0['load'][:4]]}..., "
          f"pv 方法 {[f['method'] for f in k0['pv'][:6]]}..., "
          f"选源 blend 胜出累计 {n_blend}, pv_kj ecdf 累计 {n_ecdf_kj}")
    klast = out[-1]
    print(f"  末日 {klast['date']}: 选源 "
          f"{ {ep: [klast['smap'][f'{ep}_{h}']['source']
                    for h in range(ep, 24)].count('blend')
                for ep in (6, 12, 18)} } 个 blend/时点")


if __name__ == "__main__":
    main()
