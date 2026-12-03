# -*- coding: utf-8 -*-
"""按附件5模板填写 result3_30h.xlsx(纯填表,不重跑任何优化)。

q3/result3_30h.xlsx 版本二(6h 协议,30h 混合计划层): 30h 计划层(rp_hybrid,
尾窗复制 0-6h 预报、末段 SOC 自由)+ 胜率门控调整层 + 贪心执行
  定版 checkpoint: roll_gate_rp_hybrid_g1.00_S300_P85_rt (S=300, 阈值 0.85, γ=1.00)
计划层 checkpoint 复用 q2_先选型 30h 运行的 rp_hybrid(问题2随机规划/结果/下)。
对账: results/p3gate_roll_log_rp_hybrid_g1.00_S300_P85_rt.csv 的 total 列
(=13368649.19 元)。
填表函数直接复用 fill_result3.py,本脚本只改 checkpoint、对账源与输出名。
复现:python code/fill_result3_30h.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # q3_先选型/
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "问题2随机规划"))

import sp_common as sc  # noqa: E402
import fill_result3 as F  # noqa: E402

DT, NT, KAPPA = sc.DT, sc.NT, sc.KAPPA
TAG = "roll_gate_rp_hybrid_g1.00_S300_P85_rt"
CKPT = F.ROLL / TAG

if __name__ == "__main__":
    price_mat = np.tile(sc.load_price(), (334, 1))
    F.price_mat = price_mat               # fill_curve 内部引用模块级 price_mat

    z = [np.load(CKPT / f"day_{k:03d}.npz", allow_pickle=True)
         for k in range(334)]
    dates = [str(zz["date"]) for zz in z]
    g = np.array([zz["g"] for zz in z])
    a = np.array([zz["a_fin"] for zz in z])
    c = np.array([zz["c"] for zz in z])
    d = np.array([zz["d"] for zz in z])
    u = np.array([zz["u"] for zz in z])
    s0 = np.array([float(zz["soc_start"]) for zz in z])
    s1 = np.array([float(zz["soc_end"]) for zz in z])
    fee_plan = np.array([float(zz["plan_cost"]) for zz in z])
    fee_adj = DT * (price_mat
                    * (1.5 * np.maximum(a - g, 0.0)
                       - 0.5 * np.maximum(g - a, 0.0))).sum(axis=1)
    ck_adj = np.array([float(zz["fee_adj"]) for zz in z])
    assert np.abs(fee_adj - ck_adj).max() < 0.01, TAG
    fee_emerg = DT * KAPPA * (u * price_mat).sum(axis=1)
    ck_emerg = np.array([float(zz["emerg"]) for zz in z])
    assert np.abs(fee_emerg - ck_emerg).max() < 0.01, TAG
    ref = pd.read_csv(ROOT / "results"
                      / "p3gate_roll_log_rp_hybrid_g1.00_S300_P85_rt.csv")
    report_name = "result3_30h.xlsx(版本二,30h 混合计划层)"
    F.report(report_name, fee_plan, fee_adj, fee_emerg,
             float(ref["total"].sum()))
    wb = openpyxl.load_workbook(F.ATT / "result3.xlsx")
    F.fill_curve(wb["计划购电量"], dates, g, fee_plan)
    F.fill_curve(wb["调整购电量"], dates, a, DT * (a * price_mat).sum(axis=1))
    F.fill_storage(wb, dates, c, d, s0, s1)
    nseg = F.fill_emergency(wb, dates, u)
    wb.save(ROOT / "result3_30h.xlsx")
    print(f"  已存 result3_30h.xlsx, 紧急段数 min/med/max = "
          f"{nseg.min()}/{int(np.median(nseg))}/{nseg.max()}")
