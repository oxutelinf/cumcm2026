# -*- coding: utf-8 -*-
"""问题4 波动电价下重解问题2:两阶段随机规划逐日求解(版本一 日循环)。

目标:min sum_t DT*E[p^s_t]*Pb(t) + sum_t DT*kappa*E[p^s_t*(N^s_t-z_t)+]
     N^s_t = L^s_t - P_pv^s_t(净负载情景),z = Pb+Pd-Pc
约束:储能动态(双边90%)、SOC∈[1200,10800]、E(0)=E(144)=6000、
     0<=Pc,Pd<=5000(充放互斥取 LP 松弛,最优解自动满足,求解后校验)、Pb>=0。
求法:价格随行割平面(knots_weighted),收敛到全情景 LP 精确最优。
模式:sp(联合分布蒙特卡洛) / det(预报当真值) / oracle(完美预见下界)。

情景(sp 模式):joint_sample.sample_day 联合两步法——pair1 t copula 给
电价-负载,pair2 frank 条件给电价-光伏,两对共用同一电价实现;情景中心为
同源扩展重训预报(负载/光伏/电价三份,357 天),优化日 2025-02-01..12-31
共 334 天;seed=2026*1000+i(i=优化日序),S 默认 300。

结算另行:q4_sp_resched.py 用实际曲线+实际电价做运行层重调度结算。
"""
import argparse
import json
import time
from pathlib import Path
import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import q4_common as qc
import joint_sample
import rp_joint


def make_day_inputs(mode, k, fdates, FL, FP, PP, fits, trn, apos, Lreal, Preal,
                    Pact, S, rng):
    """按模式构造第 k 优化日的 (Ns 升序, ps 随行, p_mean) 与诊断信息。"""
    if mode == "sp":
        out = joint_sample.sample_day(k, FL, FP, PP, fits, trn, S, rng)
        diag = {"e_price_rng": [float(out["e_price"].min()), float(out["e_price"].max())],
                "e_load_rng": [float(out["e_load"].min()), float(out["e_load"].max())]}
        return out["Ns"], out["ps"], out["p_mean"], diag
    if mode == "det":
        Ns = (FL[k] - FP[k])[None, :]
        ps = PP[k][None, :]
    else:  # oracle
        di = apos[fdates[k]]
        Ns = (Lreal[di] - Preal[di])[None, :]
        ps = Pact[di][None, :]
    o = np.argsort(Ns, axis=0, kind="stable")   # S=1 恒等;保持随行口径统一
    return (np.take_along_axis(Ns, o, 0), np.take_along_axis(ps, o, 0),
            ps[0].copy(), {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sp", "det", "oracle"], default="sp")
    ap.add_argument("--S", type=int, default=300)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--limit", type=int, default=0,
                    help="仅求解优化期前N天(基准测试/冒烟用)")
    ap.add_argument("--maxrounds", type=int, default=60)
    ap.add_argument("--tol", type=float, default=1e-7)
    args = ap.parse_args()
    mode = args.mode

    qc.CKPT.mkdir(parents=True, exist_ok=True)
    (qc.CKPT / mode).mkdir(exist_ok=True)
    adates, Lreal, Preal = qc.load_actuals()
    apos = {d: i for i, d in enumerate(adates)}
    pdates, Pact = qc.load_price_actual()
    ppos = {d: i for i, d in enumerate(pdates)}
    fdates, FL, FP, PP = qc.load_forecasts()
    opt0 = qc.opt_start_pos(fdates)
    days = list(range(opt0, len(fdates)))
    if args.limit:
        days = days[: args.limit]

    fits = trn = None
    if mode == "sp":
        fits = qc.load_joint(fdates)
        trn, _, _ = qc.trunc_ranges(fdates, FL, FP, PP)
        assert np.isfinite(trn[opt0]).all(), "截断极差含 nan"
        print(f"模式 sp: S={args.S} seed={args.seed}*1000+优化日序 "
              f"截断首日 e_load[{trn[opt0][0]:.0f},{trn[opt0][1]:.0f}] "
              f"e_price[{trn[opt0][2]:.3f},{trn[opt0][3]:.3f}]")
    elif mode == "det":
        print("模式 det: 预报当真值(负载/光伏/电价预报均为确定量)")
    else:
        print("模式 oracle: 实际负载/光伏/实际电价入优化(完美预见下界)")

    logp = qc.RES / f"{mode}_solve_log.csv"
    if not logp.exists():
        logp.write_text("day,date,obj,plan_cost_exp,exp_emerg_cost,rounds,rows,"
                        "maxviol,simult,saa_gap,solve_s\n", encoding="utf-8")

    for i, k in enumerate(days):        # i=优化日序 0..333,k=预报行序
        ck = qc.CKPT / mode / f"day_{i:03d}.npz"
        if ck.exists():
            continue
        rng = np.random.default_rng(args.seed * 1000 + i)
        Ns, ps, p_mean, diag = make_day_inputs(
            mode, k, fdates, FL, FP, PP, fits, trn, apos, Lreal, Preal,
            Pact, args.S, rng)
        out = rp_joint.solve_day_rp(Ns, ps, p_mean,
                                    maxrounds=args.maxrounds, tol=args.tol)
        plan_cost = out["plan_cost_exp"]
        np.savez_compressed(
            ck, date=fdates[k], Pb=out["Pb"], Pc=out["Pc"], Pd=out["Pd"],
            E=out["E"], Q=out["Q"], obj=out["obj"],
            plan_cost_exp=plan_cost, exp_emerg_cost=out["e_emerg_lp"],
            rounds=out["rounds"], rows=out["rows"], maxviol=out["maxviol"],
            simult=out["simult"], saa_gap=out["saa_gap"],
            solve_s=out["solve_s"], diag=json.dumps(diag))
        with open(logp, "a", encoding="utf-8") as f:
            f.write(f"{i},{fdates[k]},{out['obj']:.2f},{plan_cost:.2f},"
                    f"{out['e_emerg_lp']:.2f},{out['rounds']},{out['rows']},"
                    f"{out['maxviol']:.2e},{out['simult']:.2e},"
                    f"{out['saa_gap']:.2e},{out['solve_s']:.2f}\n")
        print(f"[{mode}] day {i:3d} {fdates[k]} obj={out['obj']:9.1f} "
              f"plan={plan_cost:9.1f} emerg={out['e_emerg_lp']:8.1f} "
              f"rounds={out['rounds']} rows={out['rows']} "
              f"viol={out['maxviol']:.1e} {out['solve_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
