# -*- coding: utf-8 -*-
"""任务 2（v2）：RF / 岭回归 / LSTM 三模型滚动预测，全年预测表 + 三指标评估

用户口径（2026-09-11 拍板）：
- 训练集 = 第 1 ~ t-1 天实际值，预测第 t 天；逐日滚动得到全年预测表（2-12 月
  共 334 天），与真实值对比，指标 R2 / MAE / RMSE。
- RF 与岭回归严格逐日重训（每日 0 点订计划前重训一次，334 次）。
- LSTM 逐日重训成本不可行（torch CPU 单次数分钟 x 334 次），用户拍板周重训
  （每 7 天一次共 48 次），论文如实注明节奏差异；LSTM 为端到端序列模型，
  输入近 2 日 288 点曲线 + 目标日星期 sin/cos 通道，不消费特征表。
- 终选 = 三模型中 MAE 最小者（以 MAE 为主指标的口径沿 v1 论证：R2/RMSE
  偏爱误差集中爆发的模型）；持续性基线仅作参照，不参与终选。

信息集纪律：预测第 d 天只用截至 d-1 日实际值；特征全部因果预构造（task1_features）；
LSTM 训练窗口 y[:R] 同样只含过去。SEED=42 全程固定。

产出：results/q2_model_eval.csv、q2_pred_{model}_{series}.csv（6 张全年预测表）、
      q2_forecasts_{load,pv}.csv（终选，与优化层衔接）、q2_forecast_summary.json
复现：python PKG/code/q2/task2_forecast.py   （SEED=42）
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import time
import json
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from common import RESULTS, TEST_DATES, TYPICAL_DATES, SEED, load_actuals
from task1_features import build_features, MIN_HIST

T0 = time.time()
def log(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


def r2(y_true, y_hat):
    ss_res = float(((y_hat - y_true) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot


def metrics(y_true, y_hat):
    e = y_hat - y_true
    return {"MAE": float(np.abs(e).mean()),
            "RMSE": float(np.sqrt((e ** 2).mean())),
            "bias": float(e.mean())}


# ---------------- 表格模型：逐日重训 ----------------
def run_table_daily(model_name, Xd, y_all, di, valid, test_days):
    """逐日重训：第 d 天用 date_idx <= d-1 的完整特征行训练，预测第 d 天 144 段。"""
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
        if (k + 1) % 50 == 0:
            log(f"  {model_name} {k+1}/{len(test_days)} 天")
    return preds


# ---------------- LSTM：周重训（48 次） ----------------
def weekly_refits(test_days):
    first = test_days[0]
    return list(range(first, test_days[-1] + 1, 7))


def run_lstm_weekly(y_daily, test_days):
    """端到端序列模型：输入近 2 日 288 点 + 目标日星期 sin/cos 常量通道，
    输出次日 144 点；每 7 天重训（48 次），训练窗口 y[:R] 只含过去。"""
    import os
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader

    torch.set_num_threads(max(1, os.cpu_count() - 2))
    n = 144

    class Net(nn.Module):
        def __init__(self, h=64):
            super().__init__()
            self.lstm = nn.LSTM(3, h, batch_first=True)
            self.head = nn.Linear(h, 144)

        def forward(self, x):                       # x: (B, 288, 3)
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    def dow_feat(day_idx):
        date = pd.Timestamp("2025-01-01") + pd.Timedelta(days=int(day_idx))
        return (np.sin(2 * np.pi * date.dayofweek / 7.0),
                np.cos(2 * np.pi * date.dayofweek / 7.0))

    preds = {}
    for R in weekly_refits(test_days):
        cover = [d for d in test_days if R <= d < R + 7]
        torch.manual_seed(SEED)
        scale = float(np.quantile(y_daily[:R], 0.999)) + 1e-9
        ys = y_daily[:R] / scale
        ids = np.arange(2, R)
        sinc = np.array([dow_feat(i)[0] for i in ids])[:, None]
        cosc = np.array([dow_feat(i)[1] for i in ids])[:, None]
        Xw = np.empty((len(ids), 2 * n, 3), dtype=np.float32)
        Xw[:, :, 0] = np.concatenate([ys[ids - 2], ys[ids - 1]], axis=1)
        Xw[:, :, 1] = sinc
        Xw[:, :, 2] = cosc
        Yw = ys[ids]
        m_val = max(1, int(0.2 * len(ids)))          # 末 20% 时序作验证
        ds_tr = TensorDataset(torch.tensor(Xw[:-m_val]), torch.tensor(Yw[:-m_val]))
        dl = DataLoader(ds_tr, batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
        xv = torch.tensor(Xw[-m_val:]); yv = torch.tensor(Yw[-m_val:])
        net = Net()
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        best, wait, best_state = np.inf, 0, None
        for ep in range(40):
            net.train()
            for xb, yb in dl:
                opt.zero_grad()
                loss = (net(xb) - yb).abs().mean()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                vl = float((net(xv) - yv).abs().mean())
            if vl < best - 1e-5:
                best, wait = vl, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                wait += 1
                if wait >= 6:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            for d in cover:
                xc = y_daily[d - 2:d] / scale
                s, c = dow_feat(d)
                x = torch.empty(1, 2 * n, 3, dtype=torch.float32)
                x[0, :, 0] = torch.tensor(xc.reshape(-1))
                x[0, :, 1] = s
                x[0, :, 2] = c
                preds[d] = net(x)[0].numpy() * scale
        log(f"  lstm refit R={R} 覆盖 {len(cover)} 天（{len(ids)} 窗口, epoch {ep+1}, val {best:.4f}）")
    return preds


# ---------------- 主流程 ----------------
def main():
    dates_a, load_a, pv_a = load_actuals()
    row_of = {s: i for i, s in enumerate(dates_a.strftime("%Y-%m-%d"))}
    test_days = sorted(row_of[d.strftime("%Y-%m-%d")] for d in TEST_DATES)

    with open(RESULTS / "q2_feature_selected.json", encoding="utf-8") as f:
        sel = json.load(f)["selected"]

    eval_rows, pred_mats, final_pred, final_cfg = [], {}, {}, {}
    for series, y_daily in [("load", load_a), ("pv", pv_a)]:
        log(f"=== {series} ===")
        X, y_all, di = build_features(y_daily)
        kept = sel[series]["kept"]
        Xd = X[kept].to_numpy(float)
        valid = ~np.isnan(Xd).any(axis=1)
        truth = y_daily[test_days]

        # 持续性基线（参照）
        preds_p = {d: y_daily[d - 1] for d in test_days}

        model_preds = {}
        for name in ["rf", "ridge"]:
            log(f"-- {name} 逐日重训（334 次）--")
            model_preds[name] = run_table_daily(name, Xd, y_all, di, valid, test_days)
        log("-- lstm 周重训（48 次）--")
        model_preds["lstm"] = run_lstm_weekly(y_daily, test_days)

        for name, preds in [("persistence", preds_p)] + list(model_preds.items()):
            mat = np.stack([preds[d] for d in test_days])
            m = metrics(truth, mat)
            eval_rows.append({"series": series, "model": name,
                              "features": kept if name in ("rf", "ridge") else "-",
                              "cadence": "daily" if name in ("rf", "ridge")
                              else ("weekly" if name == "lstm" else "-"),
                              "R2": r2(truth.reshape(-1), mat.reshape(-1)), **m})
            log(f"  {name}: MAE={m['MAE']:.1f} RMSE={m['RMSE']:.1f} R2={eval_rows[-1]['R2']:.4f}")
            pred_mats[(series, name)] = mat
            pd.DataFrame(mat, index=TEST_DATES.strftime("%Y-%m-%d")).to_csv(
                RESULTS / f"q2_pred_{name}_{series}.csv", encoding="utf-8-sig")

        # 终选 = 三模型中 MAE 最小（persistence 仅参照）
        trained = [r for r in eval_rows if r["series"] == series
                   and r["model"] in ("rf", "ridge", "lstm")]
        best = min(trained, key=lambda r: r["MAE"])
        final_pred[series] = pred_mats[(series, best["model"])]
        final_cfg[series] = {"model": best["model"], "features": best["features"],
                             "cadence": best["cadence"], "MAE": best["MAE"]}
        log(f"  {series} 终选：{final_cfg[series]}")

    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(RESULTS / "q2_model_eval.csv", index=False,
                   encoding="utf-8-sig", float_format="%.4f")
    for series in ["load", "pv"]:
        pd.DataFrame(final_pred[series], index=TEST_DATES.strftime("%Y-%m-%d")).to_csv(
            RESULTS / f"q2_forecasts_{series}.csv", encoding="utf-8-sig")

    net_err = ((final_pred["load"] - final_pred["pv"])
               - (load_a[test_days] - pv_a[test_days]))
    summary = {
        "种子": SEED,
        "信息集纪律": "预测第 d 天仅用截至 d-1 日实际值 + 日历特征；RF/Ridge 逐日重训，LSTM 周重训（成本考虑，用户拍板）",
        "特征筛选": "task1_features：Spearman 硬筛滞后类 + 冗余对剔除，日历类保留（RF 重要性表见 q2_feature_screen.csv）",
        "终选配置": final_cfg,
        "终选指标": {s: metrics(load_a[test_days] if s == "load" else pv_a[test_days],
                              final_pred[s]) for s in ["load", "pv"]},
        "净负载误差": {"MAE": float(np.abs(net_err).mean()),
                       "RMSE": float(np.sqrt((net_err ** 2).mean()))},
        "典型日MAE": {
            d: {s: float(np.abs(final_pred[s][TEST_DATES == d]
                                - (load_a if s == "load" else pv_a)[test_days][TEST_DATES == d]).mean())
                for s in ["load", "pv"]} for d in TYPICAL_DATES
        },
    }
    with open(RESULTS / "q2_forecast_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=float)
    log(f"全部落盘完成，总用时 {time.time()-T0:.0f}s")


if __name__ == "__main__":
    main()
