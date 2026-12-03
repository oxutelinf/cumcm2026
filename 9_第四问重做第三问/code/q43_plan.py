# -*- coding: utf-8 -*-
"""问题4-3 0 点计划层:波动电价联合情景 SAA-LP(sp_joint),334 天逐日求解。

情景:q43_common.sample_joint(day_k, epoch=0)(全 ml、无做差定心),三元组
(C,L,G) 联合抽样;LP:q43_common.solve_day_lp_joint(电价加权割平面,
目标 Σ Δt·cbar·Pb + Σ Δt·κ·E[c(N-z)+])。种子协议与问题 2 sp 一致:
rng = default_rng(2026*1000 + 优化日序 k)。
产出 results/checkpoint/sp_joint/day_*.npz(schema 同 sp,多存 S/scen)+
results/sp_joint_solve_log.csv;断点续跑(已有 checkpoint 跳过)。
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q43_common as q                                        # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, default=300)
    ap.add_argument("--scen", choices=["joint", "indep"], default="joint")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--maxrounds", type=int, default=60)
    ap.add_argument("--tol", type=float, default=1e-7)
    args = ap.parse_args()

    ckpt = q.CKPT / "sp_joint" if args.scen == "joint" else q.CKPT / "sp_indep"
    ckpt.mkdir(parents=True, exist_ok=True)
    ctx = q.build_ctx()
    fdates = ctx["fdates"]
    days = list(range(len(fdates)))
    if args.limit:
        days = days[: args.limit]

    logp = q.RES / f"sp_joint_solve_log.csv" if args.scen == "joint" \
        else q.RES / "sp_indep_solve_log.csv"
    if not logp.exists():
        logp.write_text("day,date,obj,plan_cost,exp_emerg_cost,rounds,rows,"
                        "maxviol,simult,solve_s\n", encoding="utf-8")

    t_all = time.time()
    for k in days:
        ck = ckpt / f"day_{k:03d}.npz"
        if ck.exists():
            continue
        rng = np.random.default_rng(args.seed * 1000 + k)
        Ns, Cs = q.sample_joint(k, 0, ctx, args.S, rng, scen=args.scen)
        t0 = time.time()
        out = q.solve_day_lp_joint(Ns, Cs, maxrounds=args.maxrounds,
                                   tol=args.tol)
        out["solve_s"] = time.time() - t0
        np.savez_compressed(ck, date=fdates[k], Pb=out["Pb"], Pc=out["Pc"],
                            Pd=out["Pd"], E=out["E"], Q=out["Q"], obj=out["obj"],
                            plan_cost=out["plan_cost"],
                            exp_emerg_cost=out["exp_emerg_cost"],
                            rounds=out["rounds"], rows=out["rows"],
                            maxviol=out["maxviol"], simult=out["simult"],
                            solve_s=out["solve_s"], S=args.S, scen=args.scen)
        with open(logp, "a", encoding="utf-8") as f:
            f.write(f"{k},{fdates[k]},{out['obj']:.2f},{out['plan_cost']:.2f},"
                    f"{out['exp_emerg_cost']:.2f},{out['rounds']},{out['rows']},"
                    f"{out['maxviol']:.2e},{out['simult']:.2e},"
                    f"{out['solve_s']:.2f}\n")
        print(f"[sp_joint:{args.scen}] day {k:3d} {fdates[k]} "
              f"obj={out['obj']:.1f} plan={out['plan_cost']:.1f} "
              f"emerg={out['exp_emerg_cost']:.1f} rounds={out['rounds']} "
              f"viol={out['maxviol']:.1e} {out['solve_s']:.1f}s", flush=True)
    print(f"合计 {time.time() - t_all:.0f}s -> {ckpt}")


if __name__ == "__main__":
    main()
