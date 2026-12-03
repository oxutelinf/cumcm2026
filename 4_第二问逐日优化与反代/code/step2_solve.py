# -*- coding: utf-8 -*-
"""步骤2:两阶段随机规划 SAA 逐日求解(版本一 计划层,日循环 E(0)=E(144)=6000)。

目标:min Σ_t Δt·c_t·Pb(t) + Σ_t Δt·(5·c_t)·E_s[P_emerg^(s)(t)]
     其中 P_emerg^(s)(t)=max(0, L^(s)(t)-P_pv^(s)(t)-Pb-Pd+Pc)
约束:逐情景功率平衡(弃光/紧急购电为情景松弛变量,已在目标中消去)、
     储能动态(双边90%)、SOC∈[1200,10800]、E(0)=E(144)=6000、
     0<=Pc,Pd<=5000(充放互斥约束的LP松弛——同时充放被严格劣化,最优解自动满足,
     求解后校验)、Pb>=0。
求法:S 蒙特卡洛情景 -> 每时段期望缺口 g_t(z) 是 z=Pb+Pd-Pc 的凸分段线性函数,
     以样本的精确上包络(knot割平面)做约束生成,收敛到全情景LP的精确最优。
模式:sp(随机规划) / det(确定性基准:预测当真值) / oracle(完美预见下界)。

先选型版(与 q2 交接包唯一的方法差异):误差分布族由首月(2025-01-09..01-31)
残差 AIC 一次选型定死(e_load→t、r_pv→norm,残差及分布 包 step2),逐日只用
严格早于该日的残差按定族重估参数(step3 -> results/daily_fits.npz);情景中心
为同源扩展重训预报(357 天),优化日 2025-02-01..12-31 共 334 天。情景抽样
seed=2026*1000+i(i=优化日序 0..333),S 默认 300,均与 q2 口径一致。
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog
from scipy import stats as st
from pathlib import Path as _P
import sys
sys.path.insert(0, str(_P(__file__).resolve().parent))

import sp_common as sc
import fits_cache


def sample_day(k, FL, FP, fits, S, rng):
    """第 k 行(优化日)独立抽样 S 个情景的净负载 (S,144),按列升序排序返回。

    fits["_walk"][k] 为该日因果分布(先选型后逐日参数,daily_fits.npz):
    负载 = 预报 + 加性残差(截断于历史极差 [lo,hi],防早期 t 族重尾溢出);
    光伏 = 预报 × 相对残差(预报 <50kW 的段置零,参数族/ecdf 两法)。
    """
    fd = fits["_walk"][k]
    assert fd is not None, f"第 k={k} 行无拟合缓存(优化日应齐备)"
    L = np.empty((S, sc.NT))
    P = np.empty((S, sc.NT))
    for h, cols in enumerate(sc.hour_cols()):
        fL = fd["load"][h]
        uL = np.clip(rng.random((S, 6)), 1e-6, 1 - 1e-6)   # u 截断防 ppf 病态尾
        e = st.t.ppf(uL, *fL["args"]) if fL["family"] == "t" \
            else getattr(st, fL["family"]).ppf(uL, *fL["args"])
        e = np.clip(e, fL["lo"], fL["hi"])   # 极端重尾截断(daily_fits 记录极差)
        L[:, cols] = np.maximum(0.0, FL[k, cols][None, :] + e)
        fP = fd["pv"][h]
        if fP.get("method") == "zero":
            P[:, cols] = 0.0       # 该段无活跃预报,显式置零(np.empty 不可留空)
            continue
        u = np.clip(rng.random((S, 6)), 1e-6, 1 - 1e-6)
        if fP.get("method") == "ecdf":
            srt = np.asarray(fP["samples"])
            r = np.interp(u, (np.arange(srt.size) + 0.5) / srt.size, srt)
        else:
            r = getattr(st, fP["family"]).ppf(u, *fP["args"])
        r = np.maximum(r, 0.0)
        m = (FP[k, cols] >= sc.PV_THRES)[None, :]
        P[:, cols] = np.where(m, np.maximum(0.0, FP[k, cols][None, :] * r), 0.0)
    Ns = np.sort(L - P, axis=0)
    assert np.isfinite(Ns).all(), "情景出现非有限值(抽样数值病态)"
    return Ns


def knots_from_sorted(Ns):
    """升序样本 -> 全部knot直线 (B,A):
       j=0: (1, mean); j=1..S-1: B=(S-j)/S, A=suffix_sum(j)/S。零线由 Q>=0 界给出。"""
    S = Ns.shape[0]
    suf = np.cumsum(Ns[::-1, :], axis=0)[::-1, :]          # suf[i]=Σ_{j>=i} Ns[j]
    A = np.vstack([suf[0:1, :], suf[1:, :]]) / S           # (S,144)
    B = np.empty_like(A)
    B[0] = 1.0
    B[1:] = (S - np.arange(1, S))[:, None] / S
    return A, B


def solve_day_lp(Ns, price, init_q=129, maxrounds=60, tol=1e-7):
    """约束生成求解单日SAA-LP;返回 dict(Pb,Pc,Pd,E,Q,obj,rounds,rows,maxviol)。"""
    S = Ns.shape[0]
    A_all, B_all = knots_from_sorted(Ns)
    if S == 1:
        active = [np.array([0]) for _ in range(sc.NT)]
    else:
        qs = np.unique(np.round(np.linspace(0, 1, init_q) * (S - 1)).astype(int))
        init_ids = np.union1d([0], qs[qs <= S - 2] + 1)  # j=0..S-1; j=S 即零线由 Q>=0 承担
        active = [init_ids.copy() for _ in range(sc.NT)]

    nv = 5 * sc.NT
    c = np.zeros(nv)
    c[:sc.NT] = sc.DT * price
    c[4 * sc.NT:5 * sc.NT] = sc.DT * sc.KAPPA * price
    lb = np.zeros(nv); ub = np.full(nv, np.inf)
    lb[2 * sc.NT:3 * sc.NT] = 0.0; ub[:sc.NT] = 5e4
    ub[sc.NT:2 * sc.NT] = sc.PMAX; ub[2 * sc.NT:3 * sc.NT] = sc.PMAX
    lb[3 * sc.NT:4 * sc.NT] = sc.EMIN; ub[3 * sc.NT:4 * sc.NT] = sc.EMAX
    bounds = np.column_stack([lb, ub])

    # 等式:储能动态 + E(144)=6000
    rows, cols, vals, beq = [], [], [], []
    for t in range(sc.NT):
        r = t
        rows += [r, r, r]; cols += [3 * sc.NT + t, sc.NT + t, 2 * sc.NT + t]
        vals += [1.0, -sc.ETA * sc.DT, sc.DT / sc.ETA]
        if t > 0:
            rows.append(r); cols.append(3 * sc.NT + t - 1); vals.append(-1.0)
            beq.append(0.0)
        else:
            beq.append(sc.E0)
    rows.append(sc.NT); cols.append(3 * sc.NT + sc.NT - 1); vals.append(1.0)
    beq.append(sc.E0)
    A_eq = sparse.coo_matrix((vals, (rows, cols)), shape=(sc.NT + 1, nv)).tocsr()
    b_eq = np.array(beq)

    rounds, rows_n = 0, 0
    t0 = time.time()
    for rounds in range(1, maxrounds + 1):
        rows, cols, vals, bub = [], [], [], []
        rows_n = 0
        for t in range(sc.NT):
            js = active[t]
            n = js.size
            idx = np.arange(rows_n, rows_n + n)
            rows.append(idx)
            cols.append(np.full(n, t)); vals.append(-B_all[js, t])          # Pb
            rows.append(idx)
            cols.append(np.full(n, sc.NT + t)); vals.append(B_all[js, t])   # Pc
            rows.append(idx)
            cols.append(np.full(n, 2 * sc.NT + t)); vals.append(-B_all[js, t])  # Pd
            rows.append(idx)
            cols.append(np.full(n, 4 * sc.NT + t)); vals.append(-np.ones(n))    # Q
            bub.append(-A_all[js, t])
            rows_n += n
        A_ub = sparse.coo_matrix((np.concatenate(vals),
                                  (np.concatenate(rows), np.concatenate(cols))),
                                 shape=(rows_n, nv)).tocsr()
        b_ub = np.concatenate(bub)
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                      bounds=bounds, method="highs")
        assert res.status == 0, f"LP失败: {res.message}"
        x = res.x
        Pb, Pc, Pd, Q = x[:sc.NT], x[sc.NT:2 * sc.NT], x[2 * sc.NT:3 * sc.NT], x[4 * sc.NT:]
        z = Pb + Pd - Pc
        g_exact = np.maximum(0.0, Ns - z[None, :]).mean(axis=0)
        viol = g_exact - Q
        mv = float(viol.max())
        if mv <= tol:
            break
        added = 0
        for t in np.where(viol > tol)[0]:
            vals_j = A_all[:, t] - B_all[:, t] * z[t]
            newj = np.setdiff1d(np.where(vals_j > Q[t] + tol)[0], active[t])
            if newj.size:
                active[t] = np.union1d(active[t], newj)
                added += newj.size
        if added == 0:
            break
    return {"Pb": Pb, "Pc": Pc, "Pd": Pd, "E": x[3 * sc.NT:4 * sc.NT], "Q": Q,
            "obj": float(res.fun), "rounds": rounds, "rows": rows_n,
            "maxviol": mv, "solve_s": time.time() - t0,
            "simult": float(np.minimum(Pc, Pd).max())}


def load_fits(fdates):
    """先选型版:首月选型定族 + 逐日因果参数(daily_fits.npz),按预报行序对齐。"""
    return fits_cache.load_fits(fdates)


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

    sc.CKPT.mkdir(parents=True, exist_ok=True)
    (sc.CKPT / args.mode).mkdir(exist_ok=True)
    price = sc.load_price()
    adates, Lreal, Preal = sc.load_actuals()
    apos = {d: i for i, d in enumerate(adates)}
    fdates, FL, FP = sc.load_forecasts()
    opt0 = sc.opt_start_pos(fdates)
    days = list(range(opt0, len(fdates)))
    if args.limit:
        days = days[: args.limit]

    if args.mode == "sp":
        fits = load_fits(fdates)
        print(f"模式 sp: S={args.S} seed={args.seed}*1000+优化日序")

    logp = sc.RES / f"{args.mode}_solve_log.csv"
    if not logp.exists():
        logp.write_text("day,date,obj,plan_cost,exp_emerg_cost,rounds,rows,maxviol,"
                        "simult,solve_s\n", encoding="utf-8")

    for i, k in enumerate(days):        # i=优化日序 0..333,k=预报行序
        ck = sc.CKPT / args.mode / f"day_{i:03d}.npz"
        if ck.exists():
            continue
        if args.mode == "sp":
            rng = np.random.default_rng(args.seed * 1000 + i)
            Ns = sample_day(k, FL, FP, fits, args.S, rng)
        elif args.mode == "det":
            Ns = (FL[k] - FP[k])[None, :]
        else:  # oracle: 实际值入优化(完美预见下界)
            di = apos[fdates[k]]
            Ns = (Lreal[di] - Preal[di])[None, :]
        out = solve_day_lp(Ns, price, maxrounds=args.maxrounds, tol=args.tol)
        plan_cost = float(sc.DT * np.sum(price * out["Pb"]))
        exp_emerg = float(sc.DT * sc.KAPPA * np.sum(price * out["Q"]))
        np.savez_compressed(ck, date=fdates[k], Pb=out["Pb"], Pc=out["Pc"],
                            Pd=out["Pd"], E=out["E"], Q=out["Q"], obj=out["obj"],
                            plan_cost=plan_cost, exp_emerg_cost=exp_emerg,
                            rounds=out["rounds"], rows=out["rows"],
                            maxviol=out["maxviol"], simult=out["simult"],
                            solve_s=out["solve_s"])
        with open(logp, "a", encoding="utf-8") as f:
            f.write(f"{i},{fdates[k]},{out['obj']:.2f},{plan_cost:.2f},"
                    f"{exp_emerg:.2f},{out['rounds']},{out['rows']},"
                    f"{out['maxviol']:.2e},{out['simult']:.2e},"
                    f"{out['solve_s']:.2f}\n")
        print(f"[{args.mode}] day {i:3d} {fdates[k]} obj={out['obj']:.1f} "
              f"plan={plan_cost:.1f} emerg={exp_emerg:.1f} rounds={out['rounds']} "
              f"rows={out['rows']} viol={out['maxviol']:.1e} "
              f"simult={out['simult']:.1e} {out['solve_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
