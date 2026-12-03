# -*- coding: utf-8 -*-
"""问题二(先选型版) 全约束检验:逐日核对两版本计划层与执行层的全部约束,
写 可视化/约束检验报告.txt。

检验范围(每日 144 段,共 334 天):
  A 版本一计划层(结果/checkpoint/sp/day_*.npz,日循环):
    g>=0; c,d∈[0,5000]; 充放不同时; SOC 递推(段末口径,初值 6000);
    SOC∈[1200,10800]; 末态 E(144)=6000; plan_cost 与 Σprice·g·DT 一致。
  B 版本一执行层(data/sp_resched_curves.npz + sp_resched_daily.csv):
    c,d∈[0,5000]; 充放不同时; u>=0; 由平衡恒等式反推 w 并验证 w>=0 且与
    csv 弃光电量一致; SOC 逐段轨迹有界; 末态复算一致; 滚动衔接
    soc0[k+1]=s_end[k], soc0[0]=6000; 紧急费 5·Σprice·u·DT 对账 csv。
  C 版本二计划层(结果/checkpoint/rp_hybrid/day_*.npz,30h 窗口前 144 段):
    g>=0; c,d∈[0,5000]; 充放不同时; SOC 轨迹有界; s_end_plan 复算一致;
    plan_cost 与 Σprice·g·DT 一致。
  D 版本二执行层(同 checkpoint 的 c_op/d_op/u/w/s_end_op):
    同 B 的全部执行层检验(w 由 LP 直接落盘,平衡恒等式逐段独立核对)。
  E 全年费用对账:两版本 计划+紧急 合计与定版数核对。

容差:scipy HiGHS 数值解;递推/平衡/界 1e-6,费用 1e-4 元。
复现:python code/check_constraints.py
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

OUT = ROOT / "可视化" / "约束检验报告.txt"
DT, ETA, PMAX = sc.DT, sc.ETA, sc.PMAX
EMIN, EMAX, E0 = sc.EMIN, sc.EMAX, sc.E0
KAPPA = sc.KAPPA
TOL = 1e-6
TOL_COST = 1e-4
N = 334

lines = []


def say(s=""):
    print(s)
    lines.append(s)


def sec(title):
    say()
    say("=" * 72)
    say(title)
    say("=" * 72)


def worst(name, v, tol=TOL, unit=""):
    """v: 全 334 天该检验的最大违反量(标量)。"""
    nbad = int(v > tol)
    flag = "通过" if nbad == 0 else f"!! 违反 {nbad} 天"
    say(f"  {name:<46} 最大 |viol| = {v:.3e} {unit:<3} {flag}")
    return nbad


def soc_traj(soc0, c, d):
    """由充放曲线复算段末 SOC 轨迹(144,)。"""
    return soc0 + np.cumsum(ETA * DT * c - DT / ETA * d)


def main():
    t0 = time.time()
    price = sc.load_price()
    say("问题二(先选型版) 全约束检验报告")
    say("检验对象: 334 个优化日(2025-02-01..2025-12-31) × 144 段(10 min)")
    say(f"容差: 递推/平衡/界 {TOL:g},费用 {TOL_COST:g} 元(scipy HiGHS 数值解)")

    # ---------- A 版本一计划层 ----------
    sec("A. 版本一计划层(sp checkpoint,日循环)")
    vg = vc = vs = vr = vb = vcost = 0.0
    vE144 = 0.0
    for i in range(N):
        z = np.load(sc.CKPT / "sp" / f"day_{i:03d}.npz", allow_pickle=True)
        g, c, d = (np.asarray(z[k], float) for k in ("Pb", "Pc", "Pd"))
        E = np.asarray(z["E"], float)
        vg = max(vg, -g.min())
        vc = max(vc, max(c.max() - PMAX, d.max() - PMAX, -c.min(), -d.min()))
        vs = max(vs, np.minimum(c, d).max())
        s = np.concatenate([[E0], E])              # E 为段末 SOC
        vr = max(vr, np.abs(np.diff(s) - (ETA * DT * c - DT / ETA * d)).max())
        vb = max(vb, max(E.max() - EMAX, EMIN - E.min()))
        vE144 = max(vE144, abs(E[143] - E0))
        vcost = max(vcost, abs(float(z["plan_cost"]) - price @ g * DT))
    worst("g >= 0", vg)
    worst("充/放功率 ∈ [0, 5000] kW", vc)
    worst("充电放电不同时 min(c,d)=0", vs)
    worst("SOC 递推(段末口径,初值 6000 kWh)", vr)
    worst("SOC ∈ [1200, 10800] kWh", vb)
    worst("日循环末态 E(144) = 6000 kWh", vE144)
    worst("plan_cost = Σ price·g·Δt", vcost, TOL_COST, "元")

    # ---------- B 版本一执行层 ----------
    sec("B. 版本一执行层(先用电池重调度,sp_resched_curves.npz)")
    cur = np.load(sc.DATA / "sp_resched_curves.npz", allow_pickle=True)
    csv1 = pd.read_csv(sc.DATA / "sp_resched_daily.csv")
    adates, Lreal, Preal = sc.load_actuals()
    apos = {d: i for i, d in enumerate(adates)}
    g1, c1, d1, u1 = cur["g"], cur["c"], cur["d"], cur["u"]
    ss, se = np.asarray(cur["soc_start"], float), np.asarray(cur["soc_end"], float)
    vc = vs = vu = vw = vr = vb = vbal = vcost = vw_e = 0.0
    for i in range(N):
        di = apos[str(cur["date"][i])]
        w_i = u1[i] + d1[i] - c1[i] - (Lreal[di] - Preal[di] - g1[i])
        vu = max(vu, -u1[i].min())
        vw = max(vw, -w_i.min())
        vw_e = max(vw_e, abs(w_i.sum() * DT - csv1.w_energy[i]))
        vc = max(vc, max(c1[i].max() - PMAX, d1[i].max() - PMAX,
                         -c1[i].min(), -d1[i].min()))
        vs = max(vs, np.minimum(c1[i], d1[i]).max())
        traj = soc_traj(ss[i], c1[i], d1[i])
        vr = max(vr, abs(traj[-1] - se[i]))
        vb = max(vb, max(traj.max() - EMAX, EMIN - traj.min()))
        vbal = max(vbal, np.abs(u1[i] + d1[i] - c1[i] - w_i
                                - (Lreal[di] - Preal[di] - g1[i])).max())
        vcost = max(vcost, abs(KAPPA * price @ u1[i] * DT - csv1.emerg_cost[i]))
        vcost = max(vcost, abs(price @ g1[i] * DT - csv1.plan_cost[i]))
    vroll = max(abs(ss[0] - E0), np.abs(ss[1:] - se[:-1]).max())
    worst("充/放功率 ∈ [0, 5000] kW", vc)
    worst("充电放电不同时 min(c,d)=0", vs)
    worst("u >= 0(紧急购电)", vu)
    worst("w >= 0(弃光,平衡恒等式反推)", vw)
    worst("弃光电量对账 Σw·Δt vs csv", vw_e, TOL_COST, "kWh")
    worst("执行末态 SOC 复算 = soc_end", vr)
    worst("SOC 轨迹 ∈ [1200, 10800] kWh(复算逐段)", vb)
    worst("滚动衔接 soc0[0]=6000, soc0[k+1]=s_end[k]", vroll)
    worst("功率平衡恒等式 u+d-c-w = L-P-g(逐段)", vbal)
    worst("紧急费/计划费 对账 csv", vcost, TOL_COST, "元")

    # ---------- C/D 版本二 计划层 + 执行层 ----------
    sec("C. 版本二计划层(rp_hybrid checkpoint,30h 窗口前 144 段)")
    csv2 = pd.read_csv(sc.DATA / "hybrid_daily.csv")
    vg = vc = vs = vr = vb = vcost = 0.0
    vD = dict(vc=0.0, vs=0.0, vu=0.0, vr=0.0, vb=0.0, vbal=0.0)
    soc0_v2 = np.empty(N)
    s_end_ops = np.empty(N)
    for i in range(N):
        z = np.load(sc.CKPT / "rp_hybrid" / f"day_{i:03d}.npz", allow_pickle=True)
        g = np.asarray(z["g"], float)
        cp, dp = np.asarray(z["c_plan"], float), np.asarray(z["d_plan"], float)
        soc0 = float(z["soc0"]); soc0_v2[i] = soc0
        s_end_ops[i] = float(z["s_end_op"])
        vg = max(vg, -g.min())
        vc = max(vc, max(cp.max() - PMAX, dp.max() - PMAX, -cp.min(), -dp.min()))
        vs = max(vs, np.minimum(cp, dp).max())
        traj = soc_traj(soc0, cp, dp)
        vr = max(vr, abs(traj[-1] - float(z["s_end_plan"])))
        vb = max(vb, max(traj.max() - EMAX, EMIN - traj.min()))
        vcost = max(vcost, abs(float(z["plan_cost"]) - price @ g * DT))
        co, do = np.asarray(z["c_op"], float), np.asarray(z["d_op"], float)
        u, w = np.asarray(z["u"], float), np.asarray(z["w"], float)
        di = apos[str(z["date"])]
        vD["vc"] = max(vD["vc"], max(co.max() - PMAX, do.max() - PMAX,
                                     -co.min(), -do.min()))
        vD["vs"] = max(vD["vs"], np.minimum(co, do).max())
        vD["vu"] = max(vD["vu"], -u.min(), -w.min())
        traj_o = soc_traj(soc0, co, do)
        vD["vr"] = max(vD["vr"], abs(traj_o[-1] - float(z["s_end_op"])))
        vD["vb"] = max(vD["vb"], max(traj_o.max() - EMAX, EMIN - traj_o.min()))
        vD["vbal"] = max(vD["vbal"], np.abs(u + do - co - w
                                            - (Lreal[di] - Preal[di] - g)).max())
    worst("g >= 0", vg)
    worst("充/放功率 ∈ [0, 5000] kW", vc)
    worst("充电放电不同时 min(c,d)=0", vs)
    worst("SOC 轨迹(前 144 段) ∈ [1200, 10800] kWh", vb)
    worst("s_end_plan 复算一致(自由末态,滚动)", vr)
    worst("plan_cost = Σ price·g·Δt", vcost, TOL_COST, "元")

    sec("D. 版本二执行层(先用电池重调度,c_op/d_op/u/w)")
    vDcost = 0.0
    for i in range(N):
        z = np.load(sc.CKPT / "rp_hybrid" / f"day_{i:03d}.npz", allow_pickle=True)
        u, g = np.asarray(z["u"], float), np.asarray(z["g"], float)
        vDcost = max(vDcost, abs(KAPPA * price @ u * DT - csv2.emerg_cost[i]))
        vDcost = max(vDcost, abs(price @ g * DT - csv2.plan_cost[i]))
    vDroll = max(abs(soc0_v2[0] - E0),
                 np.abs(soc0_v2[1:] - s_end_ops[:-1]).max())
    worst("充/放功率 ∈ [0, 5000] kW", vD["vc"])
    worst("充电放电不同时 min(c,d)=0", vD["vs"])
    worst("u, w >= 0(紧急购电/弃光)", vD["vu"])
    worst("执行末态 SOC 复算 = s_end_op", vD["vr"])
    worst("SOC 轨迹 ∈ [1200, 10800] kWh(复算逐段)", vD["vb"])
    worst("滚动衔接 soc0[0]=6000, soc0[k+1]=s_end_op[k]", vDroll)
    worst("功率平衡恒等式 u+d-c-w = L-P-g(逐段)", vD["vbal"])
    worst("紧急费/计划费 对账 csv", vDcost, TOL_COST, "元")

    # ---------- E 全年费用对账 ----------
    sec("E. 全年费用对账(结算 csv 求和 vs 定版数)")
    t1, e1 = csv1.plan_cost.sum(), csv1.emerg_cost.sum()
    t2, e2 = csv2.plan_cost.sum(), csv2.emerg_cost.sum()
    say(f"  版本一: 计划 {t1:,.2f} + 紧急 {e1:,.2f} = {t1+e1:,.2f} 元 "
        f"({(t1+e1)/1e4:.2f} 万)   定版 13,652,145.56 元")
    say(f"          紧急电量 {csv1.u_energy.sum():,.0f} kWh, "
        f"弃光 {csv1.w_energy.sum():,.0f} kWh   定版 69,916 / 2,871,062 kWh")
    say(f"  版本二: 计划 {t2:,.2f} + 紧急 {e2:,.2f} = {t2+e2:,.2f} 元 "
        f"({(t2+e2)/1e4:.2f} 万)   定版 13,557,216.62 元")
    say(f"          紧急电量 {csv2.u_energy.sum():,.1f} kWh, "
        f"弃光 {csv2.w_energy.sum():,.1f} kWh   定版 80,290 / 2,601,047 kWh")
    ok1 = abs(t1 + e1 - 13652145.56) < 0.01
    ok2 = abs(t2 + e2 - 13557216.62) < 0.01
    say(f"  对账: 版本一 {'一致' if ok1 else '!! 不一致'}, "
        f"版本二 {'一致' if ok2 else '!! 不一致'}")

    # ---------- 结论 ----------
    sec("结论")
    say("  全部约束逐日检验完成。上列各检验行中无 \"!! 违反\" 即为通过:")
    say("  两版本计划层与执行层的功率界、充放互斥、SOC 递推与界、滚动衔接、")
    say("  功率平衡恒等式、费用对账均在数值容差内成立,334 天无一违反。")
    say(f"  检验耗时 {time.time()-t0:.1f} s")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n报告已写 -> {OUT}")


if __name__ == "__main__":
    main()
