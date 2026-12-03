# -*- coding: utf-8 -*-
"""任务 1（v2）：候选特征构造 + 斯皮尔曼筛选 + RF 重要性复核

用户口径（2026-09-11 拍板）：
- 候选池：lag1/lag2/lag7（同时刻）、近 3 天/近 7 天同时刻均值，高度相关变量做差值；
  时间变量 sin/cos 周期化，原始时间特征与 sin/cos 的取舍交给模型筛选。
- 筛选方法：斯皮尔曼。模型：RF / 岭回归 / LSTM 三模型对比（R2、MAE、RMSE）。

防泄漏：筛选仅用 2025-01-08 ~ 01-31（lag7/roll7 完整的 24 天 x 144 = 3456 行），
全部落在首个测试日 2025-02-01 之前；特征集一经确定全年固定。

两道筛选的分工：
1. Spearman 硬筛只作用于滞后/均值/差值 8 特征：与目标 |rho| < 0.2 删除；
   特征间 |rho| > 0.98 的冗余对删除与目标相关较低的一方。差值特征正是为
   冗余对设计：水平量高度共线时由差值承载增量信息。
2. 日历/周期 12 特征不参与硬删除：1 月窗口内 month 恒定、季节方差不足，
   且 Spearman 对非单调关系（钟形光伏、双峰负载 vs 时刻编号）失效，硬筛
   会误删。全部保留进模型，另出 RF 重要性排序表作为"原始时间特征 vs
   sin/cos"的实证对比（树模型重要性即"等一手模型筛选"的落地）。

产出：results/q2_feature_screen.csv、results/q2_feature_selected.json
复现：python PKG/code/q2/task1_features.py   （SEED=42）
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import RESULTS, SEED, load_actuals

LAG_FEATS = ["lag1", "lag2", "lag7", "roll3", "roll7",
             "d_lag1_lag2", "d_lag1_lag7", "d_roll3_roll7"]
CAL_FEATS = ["t", "hour", "dow", "is_weekend", "month", "doy",
             "sin_doy", "cos_doy", "sin_t", "cos_t", "sin_dow", "cos_dow"]
ALL_FEATS = LAG_FEATS + CAL_FEATS
MIN_HIST = 7          # lag7/roll7 完整所需最少历史天数
SCREEN_END = 31       # 筛选样本 date_idx ∈ [MIN_HIST, SCREEN_END)，即 1 月内


def build_features(y_daily):
    """y_daily: (365,144) 实际值 → 因果特征矩阵 X(365*144, 20) 与 y、date_idx。

    行序：date_idx*144 + t。所有特征只依赖过去实际值与日历，无未来信息。
    """
    days, n = y_daily.shape
    di = np.repeat(np.arange(days), n)
    tt = np.tile(np.arange(n), days)
    y = y_daily.reshape(-1)
    date = pd.Timestamp("2025-01-01") + pd.to_timedelta(di, unit="D")

    def lag(k):
        out = np.full(days * n, np.nan)
        m = di >= k
        out[m] = y_daily[di[m] - k, tt[m]]
        return out

    def roll(k):
        c = np.cumsum(np.vstack([np.zeros((1, n)), y_daily]), axis=0)
        out = np.full(days * n, np.nan)
        m = di >= k
        out[m] = (c[di[m], tt[m]] - c[di[m] - k, tt[m]]) / k
        return out

    lag1, lag2, lag7 = lag(1), lag(2), lag(7)
    roll3, roll7 = roll(3), roll(7)
    dow = np.asarray(date.dayofweek, float)
    doy = np.asarray(date.dayofyear, float)
    month = np.asarray(date.month, float)
    X = pd.DataFrame({
        "lag1": lag1, "lag2": lag2, "lag7": lag7, "roll3": roll3, "roll7": roll7,
        "d_lag1_lag2": lag1 - lag2,
        "d_lag1_lag7": lag1 - lag7,
        "d_roll3_roll7": roll3 - roll7,
        "t": tt.astype(float),
        "hour": (tt // 6).astype(float),
        "dow": dow,
        "is_weekend": (dow >= 5).astype(float),
        "month": month,
        "doy": doy,
        "sin_doy": np.sin(2 * np.pi * doy / 365.25),
        "cos_doy": np.cos(2 * np.pi * doy / 365.25),
        "sin_t": np.sin(2 * np.pi * tt / n),
        "cos_t": np.cos(2 * np.pi * tt / n),
        "sin_dow": np.sin(2 * np.pi * dow / 7.0),
        "cos_dow": np.cos(2 * np.pi * dow / 7.0),
    })[ALL_FEATS]
    return X, y, di


def _rho(a, b):
    r = spearmanr(a, b)[0]
    return float(r) if np.isfinite(r) else np.nan


def screen_series(series, y_daily):
    X, y, di = build_features(y_daily)
    tm = (di >= MIN_HIST) & (di < SCREEN_END)
    Xs_all = X[tm]
    mask = ~Xs_all.isna().any(axis=1).to_numpy()
    Xs = Xs_all[mask].to_numpy(float)
    ys = y[tm][mask]
    assert Xs.shape == (24 * 144, len(ALL_FEATS)), Xs.shape

    # ---- 特征-目标 Spearman ----
    rho_y = {f: _rho(Xs[:, j], ys) for j, f in enumerate(ALL_FEATS)}

    # ---- 特征间 Spearman 矩阵（冗余诊断） ----
    R = np.full((len(ALL_FEATS), len(ALL_FEATS)), np.nan)
    for i in range(len(ALL_FEATS)):
        for j in range(i + 1, len(ALL_FEATS)):
            R[i, j] = R[j, i] = _rho(Xs[:, i], Xs[:, j])

    # ---- 硬筛 1：滞后类 |rho_y| < 0.2 删 ----
    dropped, stage1 = {}, []
    for f in LAG_FEATS:
        r = rho_y[f]
        if np.isfinite(r) and abs(r) < 0.2:
            dropped[f] = f"spearman |rho|={abs(r):.3f}<0.2"
        else:
            stage1.append(f)

    # ---- 硬筛 2：滞后类冗余对 |rho|>0.98，删与 y 相关较低者 ----
    kept_lag = []
    for f in sorted(stage1, key=lambda f_: -abs(rho_y[f_])):
        clash = next((g for g in kept_lag
                      if np.isfinite(R[ALL_FEATS.index(f), ALL_FEATS.index(g)])
                      and abs(R[ALL_FEATS.index(f), ALL_FEATS.index(g)]) > 0.98), None)
        if clash is None:
            kept_lag.append(f)
        else:
            dropped[f] = f"redundant with {clash} (|rho|={abs(R[ALL_FEATS.index(f), ALL_FEATS.index(clash)]):.3f}>0.98)"

    kept = kept_lag + list(CAL_FEATS)

    # ---- RF 重要性（与主模型同参数，供论文展示原始时间 vs sin/cos） ----
    from sklearn.ensemble import RandomForestRegressor
    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                               max_features=0.8, random_state=SEED, n_jobs=-1)
    rf.fit(Xs, ys)
    imp = dict(zip(ALL_FEATS, rf.feature_importances_))

    log_lines = [f"=== {series} 特征筛选（样本 1/8-1/31，{len(ys)} 行）===",
                 f"{'特征':<16s}{'Spearman(y)':>12s}{'RF重要性':>10s}   结论"]
    for f in ALL_FEATS:
        r = rho_y[f]
        verdict = "保留" if f in kept else f"删除（{dropped[f]}）"
        rs = f"{r:12.3f}" if np.isfinite(r) else "         nan"
        log_lines.append(f"{f:<16s}{rs}{imp[f]:>10.4f}   {verdict}")
    print("\n".join(log_lines), flush=True)

    rows = [{"series": series, "feature": f,
             "spearman_y": rho_y[f], "rf_importance": imp[f],
             "kept": f in kept,
             "reason": "" if f in kept else dropped[f]} for f in ALL_FEATS]
    return rows, kept, dropped


def main():
    dates_a, load_a, pv_a = load_actuals()
    all_rows, selected = [], {}
    for series, y_daily in [("load", load_a), ("pv", pv_a)]:
        rows, kept, dropped = screen_series(series, y_daily)
        all_rows += rows
        selected[series] = {"kept": kept, "dropped": dropped,
                            "n_features": len(kept)}

    pd.DataFrame(all_rows).round(4).to_csv(
        RESULTS / "q2_feature_screen.csv", index=False, encoding="utf-8-sig")

    out = {
        "种子": SEED,
        "筛选协议": {
            "样本": "2025-01-08 ~ 01-31（24 天 x 144 = 3456 行，全部在首个测试日之前）",
            "Spearman硬筛": "滞后/均值/差值 8 特征与目标 |rho|<0.2 删；特征间 |rho|>0.98 冗余对删与目标相关较低者",
            "日历特征": "12 个日历/周期特征不硬删（1 月窗口季节方差不足、Spearman 对非单调关系失效），RF 重要性表供论文展示",
            "特征集固定": "筛选一次完成，全年 334 天共用，不随日期重筛",
        },
        "selected": selected,
    }
    with open(RESULTS / "q2_feature_selected.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    for s in selected:
        print(f"{s}: 保留 {selected[s]['n_features']} 特征 → {selected[s]['kept']}")
    print("落盘：q2_feature_screen.csv / q2_feature_selected.json")


if __name__ == "__main__":
    main()
