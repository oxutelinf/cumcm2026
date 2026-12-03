# -*- coding: utf-8 -*-
"""步骤0(因果化改造):RF 逐日重训扩展到 1 月,提供历史残差源。

背景:优化期 334 天(2-12 月)的误差分布要改成扩展窗口逐日拟合(只用
目标日之前的信息),但原 RF 只预测了 2-12 月,2 月初没有残差历史。
本脚本用与 task2_forecast.run_table_daily 完全相同的实现
(同特征筛选表、同 RF 参数、同种子),把逐日重训向前扩展到 di=8(1 月 9 日,
lag7 特征完整所需最早预测日),产出 1 月的因果预报,仅供残差历史使用。

一致性保证:di>=31(2-12 月)训练集与原跑完全相同(= valid & di<=d-1),
预测与参照结果 q2_pred_rf_{series}.csv 一致到 1e-6(kW;n_jobs 并行
求和顺序的浮点噪声量级),脚本内自校验。

产出:results/q2_pred_rf_ext_{load,pv}.csv
     (索引 2025-01-09..12-31,357 天;2-12 月与原文件逐位一致)
复现:python code/step0_rf_ext.py   (SEED=42; 参照完整仓库文件，本包内自校验段跳过)
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT3 = HERE.parents[0]                        # 条目根目录
PROJECT = HERE.parents[1]                      # 包顶层目录
ROOT2 = PROJECT / "国赛2"                       # 参照结果(只读)
OLDQ2 = PROJECT / "国赛" / "code" / "q2"        # 原实现(只读 import)
sys.path.insert(0, str(OLDQ2))

from common import load_actuals, SEED          # noqa: E402  国赛 原实现
from task1_features import build_features      # noqa: E402
from task2_forecast import run_table_daily     # noqa: E402

T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


def kept_features(series):
    """原 task2 主跑所用 kept 特征(q2_feature_selected.json)。

    注意:必须读 selected.json 并保持其顺序——screen.csv 的 kept 集合相同
    但顺序不同,列序改变 RF max_features 的随机子集映射,预测会漂移。
    """
    with open(OLDQ2.parents[1] / "results" / "q2_feature_selected.json",
              encoding="utf-8") as f:
        sel = json.load(f)["selected"]
    return list(sel[series]["kept"])


def main():
    ext_days = list(range(8, 365))             # di=8(1/9)..364(12/31)
    dates_ext = pd.date_range("2025-01-01", periods=365, freq="D")[ext_days]
    out_dir = ROOT3 / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    adates, Lreal, Preal = load_actuals()
    for series, y_daily in [("load", Lreal), ("pv", Preal)]:
        log(f"=== {series} ===")
        X, y_all, di = build_features(y_daily)
        kept = kept_features(series)
        Xd = X[kept].to_numpy(float)
        valid = ~np.isnan(Xd).any(axis=1)
        log(f"kept {len(kept)} 特征: {kept}")

        preds = run_table_daily("rf", Xd, y_all, di, valid, ext_days)
        mat = np.stack([preds[d] for d in ext_days])

        # ---- 一致性校验:di>=31 段与国赛2 终选文件逐位一致 ----
        ref = pd.read_csv(ROOT2 / "results" / f"q2_pred_rf_{series}.csv",
                          index_col=0)
        new_dates = [str(d)[:10] for d in dates_ext]
        mine = pd.DataFrame(mat, index=new_dates)
        common_d = [d for d in ref.index if d in mine.index]
        diff = np.max(np.abs(mine.loc[common_d].to_numpy(float)
                             - ref.loc[common_d].to_numpy(float)))
        # n_jobs=-1 并行树求和顺序带来 ~1e-12 级浮点噪声,1e-6(kW) 内视为一致
        assert diff < 1e-6, f"{series} 2-12 月预测与原跑不一致: max|d|={diff}"
        log(f"{series} 与国赛2 q2_pred_rf 一致(max|d|={diff:.1e},"
            f"{len(common_d)} 天)")

        mine.to_csv(out_dir / f"q2_pred_rf_ext_{series}.csv",
                    encoding="utf-8-sig")
        log(f"{series} 已保存 ext 预测 {mat.shape}(1 月 23 天为新增)")

    # 终选文件副本(=RF,供 国赛3 sp_common.load_forecasts 使用)
    for s in ["load", "pv"]:
        src = pd.read_csv(ROOT2 / "results" / f"q2_forecasts_{s}.csv", index_col=0)
        src.to_csv(out_dir / f"q2_forecasts_{s}.csv", encoding="utf-8-sig")
    log("q2_forecasts_{load,pv} 副本完成(=RF 终选)")
    log("全部完成")


if __name__ == "__main__":
    main()
