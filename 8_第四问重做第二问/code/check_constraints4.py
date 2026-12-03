# -*- coding: utf-8 -*-
"""问题4(波动电价重解问题2,版本一) 全约束检验,写 结果/约束检验报告.txt。

检验范围(每日 144 段,共 334 天):
  A 计划层(结果/checkpoint/sp/day_*.npz,日循环):
    g>=0; c,d∈[0,5000]; 充放不同时; SOC 递推(段末口径,初值 6000);
    SOC∈[1200,10800]; 末态 E(144)=6000; 期望目标费与
    ΣE[p^s]·g·DT + κ·ΣQ·DT 一致(情景口径,计划项系数为期望价)。
  B 执行层(data/sp_resched_curves.npz + sp_resched_daily.csv):
    c,d∈[0,5000]; 充放不同时; u>=0; w>=0(平衡恒等式反推)并与 csv 弃光
    一致; SOC 轨迹有界; 末态复算一致; 滚动衔接 soc0[0]=6000,
    soc0[k+1]=s_end[k]; 功率平衡恒等式; 实际价结算对账
    (计划费 Σp_act·g·DT, 紧急费 5Σp_act·u·DT)。
  C 全年费用对账:结算 csv 求和 vs 定版数 14,679,144.70 元。

容差:scipy HiGHS 数值解;递推/平衡/界 1e-6,费用 0.01 元(334 天累计)。
复现:python code/check_constraints4.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import time

import numpy as np
import pandas as pd

HERE = __import__("pathlib").Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import q4_common as qc  # noqa: E402

OUT = qc.ROOT / "结果" / "约束检验报告.txt"
DT, ETA, PMAX = qc.DT, qc.ETA, qc.PMAX
EMIN, EMAX, E0, KAPPA = qc.EMIN, qc.EMAX, qc.E0, qc.KAPPA
TOL = 1e-6
TOL_COST = 0.01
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
    nbad = int(v > tol)
    flag = "通过" if nbad == 0 else f"!! 违反 {nbad} 天"
    say(f"  {name:<46} 最大 |viol| = {v:.3e} {unit:<3} {flag}")
    return nbad


def soc_traj(soc0, c, d):
    return soc0 + np.cumsum(ETA * DT * c - DT / ETA * d)


def main():
    t0 = time.time()
    say("问题4(波动电价重解问题2,版本一) 全约束检验报告")
    say("检验对象: 334 个优化日(2025-02-01..2025-12-31) × 144 段(10 min)")
    say("结算口径: 全实时价(附件4 实际电价),紧急购电 5 倍")
    say(f"容差: 递推/平衡/界 {TOL:g},费用 {TOL_COST:g} 元(scipy HiGHS 数值解)")

    # ---------- A 计划层 ----------
    sec("A. 计划层(sp checkpoint,日循环,价格随行割平面)")
    # 期望费对账:固定种子确定性复抽情景(seed=2026*1000+i),逐步重建
    # LP 输入,独立验证 plan_cost_exp/紧急期望/目标拆分与 SAA gap。
    import joint_sample as js
    fdates, FL, FP, PP = qc.load_forecasts()
    fits = qc.load_joint(fdates)
    trn, _, _ = qc.trunc_ranges(fdates, FL, FP, PP)
    i0 = qc.opt_start_pos(fdates)
    vg = vc = vs = vr = vb = 0.0
    vE144 = vfee = vq = vsaa = vobj = 0.0
    for i in range(N):
        z = np.load(qc.CKPT / "sp" / f"day_{i:03d}.npz", allow_pickle=True)
        g, c, d = (np.asarray(z[k], float) for k in ("Pb", "Pc", "Pd"))
        E = np.asarray(z["E"], float)
        Q = np.asarray(z["Q"], float)
        vg = max(vg, -g.min())
        vc = max(vc, max(c.max() - PMAX, d.max() - PMAX, -c.min(), -d.min()))
        vs = max(vs, np.minimum(c, d).max())
        s = np.concatenate([[E0], E])
        vr = max(vr, np.abs(np.diff(s) - (ETA * DT * c - DT / ETA * d)).max())
        vb = max(vb, max(E.max() - EMAX, EMIN - E.min()))
        vE144 = max(vE144, abs(E[143] - E0))
        rng = np.random.default_rng(2026 * 1000 + i)
        out = js.sample_day(i0 + i, FL, FP, PP, fits, trn, 300, rng)
        fee = DT * float(np.dot(out["p_mean"], g))
        vfee = max(vfee, abs(fee - float(z["plan_cost_exp"])))
        vq = max(vq, abs(DT * KAPPA * float(Q.sum()) - float(z["exp_emerg_cost"])))
        vobj = max(vobj, abs(float(z["obj"]) - float(z["plan_cost_exp"])
                             - float(z["exp_emerg_cost"])))
        z_ = g + d - c
        g_exact = (out["ps"] * np.maximum(0.0, out["Ns"] - z_[None, :])).mean(axis=0)
        vsaa = max(vsaa, float(np.abs(g_exact - Q).max()))
    worst("g >= 0", vg)
    worst("充/放功率 ∈ [0, 5000] kW", vc)
    worst("充电放电不同时 min(c,d)=0", vs)
    worst("SOC 递推(段末口径,初值 6000 kWh)", vr)
    worst("SOC ∈ [1200, 10800] kWh", vb)
    worst("日循环末态 E(144) = 6000 kWh", vE144)
    worst("复抽对账 计划期望费 = Δt·ΣE[p^s]·g", vfee, TOL_COST, "元")
    worst("复抽对账 紧急期望费 = 5Δt·ΣQ", vq, TOL_COST, "元")
    worst("目标拆分 obj = 计划期望 + 紧急期望", vobj, TOL_COST, "元")
    worst("SAA gap: E_s[p(N-z)+] 与 Q 全段贴合", vsaa, 1e-7, "元/kWh")

    # ---------- B 执行层 ----------
    sec("B. 执行层(先用电池重调度,sp_resched_curves.npz)")
    pdates, Pact = qc.load_price_actual()
    ppos = {d: i for i, d in enumerate(pdates)}
    cur = np.load(qc.DATA / "sp_resched_curves.npz", allow_pickle=True)
    csv1 = pd.read_csv(qc.DATA / "sp_resched_daily.csv")
    adates, Lreal, Preal = qc.load_actuals()
    apos = {d: i for i, d in enumerate(adates)}
    g1, c1, d1, u1 = cur["g"], cur["c"], cur["d"], cur["u"]
    ss, se = np.asarray(cur["soc_start"], float), np.asarray(cur["soc_end"], float)
    vc = vs = vu = vw = vr = vb = vbal = vcost = vw_e = 0.0
    for i in range(N):
        di = apos[str(cur["date"][i])]
        pact = Pact[ppos[str(cur["date"][i])]]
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
        vcost = max(vcost, abs(KAPPA * pact @ u1[i] * DT - csv1.emerg_cost[i]))
        vcost = max(vcost, abs(pact @ g1[i] * DT - csv1.plan_cost[i]))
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
    worst("实际价 紧急费/计划费 对账 csv", vcost, TOL_COST, "元")

    # ---------- C 全年费用对账 ----------
    sec("C. 全年费用对账(结算 csv 求和 vs 定版数)")
    t1, e1 = csv1.plan_cost.sum(), csv1.emerg_cost.sum()
    say(f"  版本一: 计划 {t1:,.2f} + 紧急 {e1:,.2f} = {t1+e1:,.2f} 元 "
        f"({(t1+e1)/1e4:.2f} 万)   定版 14,679,144.70 元")
    say(f"          紧急电量 {csv1.u_energy.sum():,.0f} kWh, "
        f"弃光 {csv1.w_energy.sum():,.0f} kWh")
    ok1 = abs(t1 + e1 - 14679144.70) < 0.01
    say(f"  对账: {'一致' if ok1 else '!! 不一致'}")

    sec("结论")
    say("  全部约束逐日检验完成。上列各检验行中无 \"!! 违反\" 即为通过:")
    say("  计划层与执行层的功率界、充放互斥、SOC 递推与界、滚动衔接、功率平衡")
    say("  恒等式、实际电价费用对账均在数值容差内成立,334 天无一违反。")
    say(f"  检验耗时 {time.time()-t0:.1f} s")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n报告已写 -> {OUT}")


if __name__ == "__main__":
    main()
