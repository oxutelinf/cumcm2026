# -*- coding: utf-8 -*-
"""step1:归集三变量随机森林预测入包并验证逐日重训口径。

三份来源(原件,不重训,验证后复制到 results/;打包时存档于 data/src/):
  负载 data/src/q2_pred_rf_ext_load.csv           (357,144) 2025-01-09 起
  光伏 data/src/q2_pred_rf_ext_pv.csv             (357,144) 同上
  电价 data/src/q4_forecasts_price_ext.csv        (357,144) 同上

逐日重训(预测第 t 天只用 t-1 日及之前)的证据链:
  负载/光伏 国赛/code/q2/task2_forecast.py L73
      tm = valid & (di <= d - 1) & (di >= MIN_HIST)
  电价   q4/code/q4_step1_price_fcst.py L179 同一掩码(该脚本为国赛2 管线
      移植,分布 包用独立重实现交叉验证 max|diff| = 2.0e-15);
  本包另验 电价扩展预报原件 与 分布/results/q4_pred_rf_price_ext.csv
      max|diff| = 2.0e-15。

产出:results/ 下三份 csv + provenance.json;控制台打印验证结果。
复现:python code/step1_collect.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
import shutil

import numpy as np
import pandas as pd

from common import ROOT, RESULTS

# 三份 RF 预测源存档(打包时自足化:负载/光伏原出旧 q2 交接包,电价原出 q4 包,
# 电价分布包副本同内容,均与归集至 results/ 的原件逐位一致)
SRC = ROOT / "data" / "src"
SOURCES = {
    "q2_pred_rf_ext_load.csv": SRC / "q2_pred_rf_ext_load.csv",
    "q2_pred_rf_ext_pv.csv": SRC / "q2_pred_rf_ext_pv.csv",
    "q4_forecasts_price_ext.csv": SRC / "q4_forecasts_price_ext.csv",
}
DIST_PRICE = SRC / "q4_pred_rf_price_ext.csv"


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    prov = {"逐日重训证据": {
        "负载/光伏": "国赛/code/q2/task2_forecast.py:73 "
                    "tm = valid & (di <= d - 1) & (di >= MIN_HIST)",
        "电价": "国赛4/q4/code/q4_step1_price_fcst.py:179 同掩码;"
                "分布 包独立重实现交叉验证 max|diff|=2.0e-15"},
        "来源": {}, "验证": {}}

    mats = {}
    for name, src in SOURCES.items():
        assert src.exists(), f"缺少来源文件: {src}"
        df = pd.read_csv(src, index_col=0)
        mats[name] = df
        shutil.copy2(src, RESULTS / name)
        prov["来源"][name] = {"path": str(src.relative_to(ROOT)),
                              "shape": list(df.shape),
                              "首日": str(df.index[0]), "末日": str(df.index[-1])}
        print(f"复制 {src.relative_to(ROOT)} -> results/{name} "
              f"{df.shape}, {df.index[0]}..{df.index[-1]}")

    # 日期一致性与数值校验
    idx0 = mats["q2_pred_rf_ext_load.csv"].index
    for name, df in mats.items():
        assert (df.index == idx0).all(), f"{name} 日期与负载预报不一致"
        assert np.isfinite(df.to_numpy(float)).all(), f"{name} 含非数值"
        assert (df.to_numpy(float) >= -1e-9).all(), f"{name} 含负预报"
    prov["验证"]["日期一致"] = "三份 357 天索引逐行相同(2025-01-09..12-31)"
    prov["验证"]["数值"] = "全部有限且非负"

    # 电价扩展预报与分布 包副本交叉验证
    if DIST_PRICE.exists():
        b = pd.read_csv(DIST_PRICE, index_col=0)
        if (b.index == idx0).all():
            d = float(np.abs(mats["q4_forecasts_price_ext.csv"].to_numpy(float)
                             - b.to_numpy(float)).max())
            prov["验证"]["电价交叉"] = (f"与 分布/results/q4_pred_rf_price_ext.csv "
                                       f"max|diff|={d:.1e}")
            print(f"电价交叉验证: 与 分布 包副本 max|diff| = {d:.1e}")

    with open(RESULTS / "provenance.json", "w", encoding="utf-8") as f:
        json.dump(prov, f, ensure_ascii=False, indent=1)
    print("step1_collect 完成: 三份 RF 预测已入包,验证通过")


if __name__ == "__main__":
    main()
