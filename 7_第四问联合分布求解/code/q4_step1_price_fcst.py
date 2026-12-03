# -*- coding: utf-8 -*-
"""问题4 步骤1:波动电价的机器学习滚动预测(移植国赛2 q4_step1,扩展到 1 月)。

与国赛2 版(《问题4_波动电价_设计记录.md》口径)的差异:
  1. 预测覆盖扩展到 2025-01-09 起(di>=8,与负载/光伏 RF 扩展预报同覆盖),
     供 walk_fits_q4 在优化期头几天用"严格过去"的日电价预报拟合日因子历史;
     训练掩膜保持 valid & di<=d-1 & di>=7,筛选窗口保持 1/8-1/31,与国赛2 逐条一致;
  2. 去掉终选模型逐小时误差的全局 t 族拟合:该拟合用全年样本属软泄露,
     国赛4 的电价误差结构改由 walk_fits_q4 逐日因果拟合(日因子+时段条件);
  3. 数据自包含:附件4 从 q4/data 读取,产出写 q4/results。

管线(镜像问题2 负载管线,SEED=42):
  特征   20 特征(lag1/2/7、roll3/7、差值、日历+sin/cos),全部因果;
  筛选   滞后 8 特征 Spearman 硬筛(|rho|<0.2 删、冗余对>0.98 去低相关方);
  模型   RF(200)/Ridge/持续性 逐日重训滚动预测,MAE 在优化期 2/1-12/31 终选。

产出:results/q4_feature_screen.csv、q4_feature_selected.json、
      q4_pred_{rf,ridge}_price.csv(334 天,与国赛2 同窗可比)、
      q4_forecasts_price_ext.csv(终选模型,357 天 1/9-12/31,walk_fits_q4 消费)、
      q4_model_eval.csv、q4_price_eda.json
复现:python code/q4_step1_price_fcst.py   (SEED=42)
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
Q4 = HERE.parent
_cand = [Q4 / "data", Q4.parent / "data"]
ATT = next(p for p in _cand if (p / "附件4.xlsx").exists())
RESULTS = Q4 / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

SEED = 42
LAG_FEATS = ["lag1", "lag2", "lag7", "roll3", "roll7",
             "d_lag1_lag2", "d_lag1_lag7", "d_roll3_roll7"]
CAL_FEATS = ["t", "hour", "dow", "is_weekend", "month", "doy",
             "sin_doy", "cos_doy", "sin_t", "cos_t", "sin_dow", "cos_dow"]
ALL_FEATS = LAG_FEATS + CAL_FEATS
MIN_HIST = 7            # 训练/筛选最早样本日(与国赛2 一致)
MIN_COV = 8             # 预测覆盖起点 di(2025-01-09,与负载扩展预报对齐)
SCREEN_END = 31

T0 = time.time()
def log(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


def _tod_key(c):
    if isinstance(c, str):
        assert c.replace("+1", "").strip() == "0:00", c
        return 86400
    return c.hour * 3600 + c.minute * 60 + getattr(c, "second", 0)


def load_price_actual():
    df = pd.read_excel(ATT / "附件4.xlsx")
    cols = list(df.columns[1:])
    order = np.argsort([_tod_key(c) for c in cols])
    cols = [cols[i] for i in order]
    dates = pd.to_datetime(df.iloc[:, 0]).dt.strftime("%Y-%m-%d").to_numpy()
    P = df[cols].to_numpy(float)
    assert np.isfinite(P).all(), "附件4 存在缺失电价"
    return dates, P


def build_features(y_daily):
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


def screen(y_daily):
    from scipy.stats import spearmanr
    X, y, di = build_features(y_daily)
    tm = (di >= MIN_HIST) & (di < SCREEN_END)
    rows = []
    for f in LAG_FEATS:
        r = spearmanr(X.loc[tm, f], y[tm])[0]
        rows.append({"feature": f, "spearman": float(r)})
    keep = [f for f in LAG_FEATS if abs(
        next(r["spearman"] for r in rows if r["feature"] == f)) >= 0.2]
    drop = set()
    for i in range(len(keep)):
        for j in range(i + 1, len(keep)):
            ri = spearmanr(X.loc[tm, keep[i]], y[tm])[0]
            rj = spearmanr(X.loc[tm, keep[j]], y[tm])[0]
            rc = spearmanr(X.loc[tm, keep[i]], X.loc[tm, keep[j]])[0]
            if abs(rc) > 0.98:
                drop.add(keep[i] if abs(ri) < abs(rj) else keep[j])
    sel = keep + CAL_FEATS
    pd.DataFrame(rows).to_csv(RESULTS / "q4_feature_screen.csv",
                              index=False, encoding="utf-8-sig")
    with open(RESULTS / "q4_feature_selected.json", "w", encoding="utf-8") as f:
        json.dump({"lag_kept": keep, "lag_dropped_lowcorr":
                   [f for f in LAG_FEATS if f not in keep],
                   "lag_dropped_redundant": sorted(drop),
                   "cal_kept": CAL_FEATS,
                   "selected": [f for f in sel if f not in drop]},
                  f, ensure_ascii=False, indent=1)
    log(f"筛选:滞后保留 {keep} 冗余删 {sorted(drop)} 日历全保留")
    return [f for f in sel if f not in drop]


def metrics(y_true, y_hat):
    e = y_hat - y_true
    return {"MAE": float(np.abs(e).mean()),
            "RMSE": float(np.sqrt((e ** 2).mean())),
            "bias": float(e.mean())}


def run_table_daily(model_name, Xd, y_all, di, valid, test_days):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    def make():
        if model_name == "rf":
            return RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                         max_features=0.8, random_state=SEED,
                                         n_jobs=-1)
        if model_name == "ridge":
            return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        raise ValueError(model_name)

    n = 144
    preds = {}
    for k, d in enumerate(test_days):
        tm = valid & (di <= d - 1) & (di >= MIN_HIST)
        m = make()
        m.fit(Xd[tm], y_all[tm])
        preds[d] = m.predict(Xd[d * n:(d + 1) * n])
        if (k + 1) % 100 == 0:
            log(f"  {model_name} {k+1}/{len(test_days)} 天")
    return preds


def run_persistence(y_daily, test_days):
    return {d: y_daily[d - 1].copy() for d in test_days}


def main():
    dates, P = load_price_actual()
    log(f"附件4 电价: {len(dates)} 天 {dates[0]}..{dates[-1]}  "
        f"范围 {P.min():.4f}-{P.max():.4f} 元/kWh")

    hshape = P.mean(axis=0)
    eda = {"price_min": float(P.min()), "price_max": float(P.max()),
           "daily_mean_min": float(P.mean(1).min()),
           "daily_mean_max": float(P.mean(1).max()),
           "daily_mean_std": float(P.mean(1).std()),
           "hourly_mean": [float(v) for v in hshape.reshape(24, 6).mean(1)],
           "neg_price_days": int((P < 0).any(axis=1).sum())}
    with open(RESULTS / "q4_price_eda.json", "w", encoding="utf-8") as f:
        json.dump(eda, f, ensure_ascii=False, indent=1)

    sel = screen(P)
    X, y, di = build_features(P)
    Xd = X[sel].to_numpy(float)
    valid = np.isfinite(Xd).all(axis=1)
    days = P.shape[0]
    test_days = list(range(MIN_COV, days))       # 2025-01-09 起 357 天全覆盖
    opt_days = [d for d in test_days if d >= 31]  # 优化期 2/1-12/31 334 天

    table = []
    fcst = {}
    for name in ("rf", "ridge", "persist"):
        if name == "persist":
            preds = run_persistence(P, test_days)
        else:
            log(f"训练 {name} ...")
            preds = run_table_daily(name, Xd, y, di, valid, test_days)
        m = metrics(np.vstack([P[d] for d in opt_days]),
                    np.vstack([preds[d] for d in opt_days]))
        table.append({"model": name, **m})
        fcst[name] = preds
        log(f"  {name}: 优化期 MAE={m['MAE']:.4f} RMSE={m['RMSE']:.4f} "
            f"bias={m['bias']:+.4f}")

    best = min(table, key=lambda r: r["MAE"])["model"]
    log(f"终选模型(MAE,优化期): {best}")
    for name in ("rf", "ridge"):
        o = np.vstack([fcst[name][d] for d in opt_days])
        pd.DataFrame({"date": [dates[d] for d in opt_days],
                      **{f"t{j+1}": o[:, j] for j in range(144)}}).to_csv(
            RESULTS / f"q4_pred_{name}_price.csv", index=False,
            encoding="utf-8-sig")
    o = np.vstack([fcst[best][d] for d in test_days])
    pd.DataFrame({"date": [dates[d] for d in test_days],
                  **{f"t{j+1}": o[:, j] for j in range(144)}}).to_csv(
        RESULTS / "q4_forecasts_price_ext.csv", index=False,
        encoding="utf-8-sig")
    pd.DataFrame(table).to_csv(RESULTS / "q4_model_eval.csv", index=False,
                               encoding="utf-8-sig")
    print(json.dumps(table, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
