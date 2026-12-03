# -*- coding: utf-8 -*-
"""问题2 主方案(无30h)的执行结算:sp 计划(日循环) + 先用电池重调度执行。

两版本对比的版本一:0 点计划 = sp checkpoint 的 g(日循环,末态 6000),
执行 = 运行层重调度(缺口先取消充电再耗 SOC、残余 5 倍价购入;盈余先充电
再弃光,common.solve_operation),SOC 沿实际逐日滚动,与 30h 混合口径的
执行层完全一致——两版差异只剩计划层(30h 窗口 vs 日循环),30h 收益得以
单独剥离。纯结算后处理,不涉及蒙特卡洛重跑。

产出:data/sp_resched_daily.csv(334 天逐日,含单日结算耗时 op_s 供可视化),
      data/sp_resched_curves.npz(计划/执行曲线,fill_result 读),控制台合计。
复现:python code/q2_sp_resched.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import sp_common as sc  # noqa: E402
from common import solve_operation  # noqa: E402

CKPT = sc.CKPT / "sp"
OUT_DAILY = sc.DATA / "sp_resched_daily.csv"
OUT_CURVES = sc.DATA / "sp_resched_curves.npz"


def main():
    t00 = time.time()
    price = sc.load_price()
    adates, Lreal, Preal = sc.load_actuals()
    apos = {d: i for i, d in enumerate(adates)}
    fdates, FL, FP = sc.load_forecasts()
    opt0 = sc.opt_start_pos(fdates)

    rows = []
    curves = {"date": [], "g": [], "c": [], "d": [], "u": [],
              "soc_start": [], "soc_end": []}
    soc0 = sc.E0
    for i in range(334):
        t0 = time.time()
        z = np.load(CKPT / f"day_{i:03d}.npz", allow_pickle=True)
        g = np.asarray(z["Pb"], float)
        k = opt0 + i                       # sp checkpoint 按优化日序编号
        assert str(z["date"]) == fdates[k], (i, str(z["date"]), fdates[k])
        di = apos[str(z["date"])]
        op = solve_operation(price, g, Lreal[di], Preal[di], soc0,
                             FL[k][:36], FP[k][:36])
        assert "Optimal" in str(op["status"]), (i, op["status"])
        plan_cost = float(sc.DT * np.sum(price * g))
        rows.append({
            "date": str(z["date"]), "plan_cost": plan_cost,
            "emerg_cost": float(op["cost_emergency"]),
            "total": plan_cost + float(op["cost_emergency"]),
            "u_energy": float(np.sum(op["u"]) * sc.DT),
            "w_energy": float(np.sum(op["w"]) * sc.DT),
            "soc_start": soc0, "soc_end": float(op["s_end"]),
            "op_s": time.time() - t0})
        curves["date"].append(str(z["date"]))
        curves["g"].append(g)
        curves["c"].append(op["c"])
        curves["d"].append(op["d"])
        curves["u"].append(op["u"])
        curves["soc_start"].append(soc0)
        curves["soc_end"].append(float(op["s_end"]))
        soc0 = float(op["s_end"])

    sc.DATA.mkdir(parents=True, exist_ok=True)
    np.savez(OUT_CURVES, **curves)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(OUT_DAILY, index=False, encoding="utf-8-sig")
    print(f"写出 {OUT_DAILY} + sp_resched_curves.npz")
    print(f"sp 计划+先用电池重调度 全年: 计划 {df.plan_cost.sum():,.2f} "
          f"+ 紧急 {df.emerg_cost.sum():,.2f} = {df.total.sum():,.2f} 元 "
          f"({df.total.sum()/1e4:.2f} 万)")
    print(f"  紧急电量 {df.u_energy.sum():,.0f} kWh, 弃光 {df.w_energy.sum():,.0f} kWh"
          f", 结算总耗时 {time.time()-t00:.0f}s")


if __name__ == "__main__":
    main()
