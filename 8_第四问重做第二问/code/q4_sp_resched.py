# -*- coding: utf-8 -*-
"""版本一执行结算:sp 计划(日循环) + 先用电池重调度,波动电价口径。

0 点计划 = sp checkpoint 的 g(日循环,末态 6000),执行 = 运行层重调度
(缺口先取消充电再耗 SOC、残余按交易时刻实际电价 5 倍购入;盈余先充电
再弃光),实际曲线(附件2)与实际电价(附件4)揭示后结算,SOC 沿实际逐日
滚动。纯结算后处理,不涉及蒙特卡洛重跑。

费用口径(用户 2026-09-13 拍板"全实时价"):
  计划购电费 = sum_t 实际电价_t * g_t * DT(计划电量按交易时刻实际价结算)
  紧急购电费 = 5 * sum_t 实际电价_t * u_t * DT

产出:data/sp_resched_daily.csv(334 天逐日,含单日结算耗时 op_s),
      data/sp_resched_curves.npz(计划/执行曲线,fill_result4 读),控制台合计。
复现:python code/q4_sp_resched.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import q4_common as qc  # noqa: E402
from op_kernel import solve_operation  # noqa: E402

CKPT = qc.CKPT / "sp"
OUT_DAILY = qc.DATA / "sp_resched_daily.csv"
OUT_CURVES = qc.DATA / "sp_resched_curves.npz"


def main():
    t00 = time.time()
    adates, Lreal, Preal = qc.load_actuals()
    apos = {d: i for i, d in enumerate(adates)}
    pdates, Pact = qc.load_price_actual()
    ppos = {d: i for i, d in enumerate(pdates)}
    fdates, FL, FP, PP = qc.load_forecasts()
    opt0 = qc.opt_start_pos(fdates)

    rows = []
    curves = {"date": [], "g": [], "c": [], "d": [], "u": [],
              "soc_start": [], "soc_end": []}
    soc0 = qc.E0
    n_days = sum(1 for _ in CKPT.glob("day_*.npz"))
    for i in range(n_days):
        t0 = time.time()
        z = np.load(CKPT / f"day_{i:03d}.npz", allow_pickle=True)
        g = np.asarray(z["Pb"], float)
        k = opt0 + i                       # sp checkpoint 按优化日序编号
        assert str(z["date"]) == fdates[k], (i, str(z["date"]), fdates[k])
        di = apos[str(z["date"])]
        pact = Pact[ppos[str(z["date"])]]
        op = solve_operation(pact, g, Lreal[di], Preal[di], soc0,
                             FL[k][:36], FP[k][:36])
        assert "Optimal" in str(op["status"]), (i, op["status"])
        plan_cost = float(qc.DT * np.sum(pact * g))
        rows.append({
            "date": str(z["date"]), "plan_cost": plan_cost,
            "emerg_cost": float(op["cost_emergency"]),
            "total": plan_cost + float(op["cost_emergency"]),
            "u_energy": float(np.sum(op["u"]) * qc.DT),
            "w_energy": float(np.sum(op["w"]) * qc.DT),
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

    qc.DATA.mkdir(parents=True, exist_ok=True)
    np.savez(OUT_CURVES, **curves)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(OUT_DAILY, index=False, encoding="utf-8-sig")
    print(f"写出 {OUT_DAILY} + sp_resched_curves.npz")
    print(f"sp 计划+先用电池重调度 全年(波动电价结算): 计划 {df.plan_cost.sum():,.2f} "
          f"+ 紧急 {df.emerg_cost.sum():,.2f} = {df.total.sum():,.2f} 元 "
          f"({df.total.sum()/1e4:.2f} 万)")
    print(f"  紧急电量 {df.u_energy.sum():,.0f} kWh, 弃光 {df.w_energy.sum():,.0f} kWh"
          f", 结算总耗时 {time.time()-t00:.0f}s")


if __name__ == "__main__":
    main()
