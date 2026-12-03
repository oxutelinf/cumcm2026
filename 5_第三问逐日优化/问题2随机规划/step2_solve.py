# -*- coding: utf-8 -*-
"""步骤2:两阶段随机规划 SAA 逐日求解(建模思路第3-6步)。

目标:min Σ_t Δt·c_t·Pb(t) + Σ_t Δt·(5·c_t)·E_s[P_emerg^(s)(t)]
     其中 P_emerg^(s)(t)=max(0, L^(s)(t)-P_pv^(s)(t)-Pb-Pd+Pc)
约束:逐情景功率平衡(弃光/紧急购电为情景松弛变量,已在目标中消去)、
     储能动态(双边90%)、SOC∈[1200,10800]、E(0)=E(144)=6000、
     0<=Pc,Pd<=5000(充放互斥约束的LP松弛——同时充放被严格劣化,最优解自动满足,
     求解后校验)、Pb>=0。
求法:S 蒙特卡洛情景 -> 每时段期望缺口 g_t(z) 是 z=Pb+Pd-Pc 的凸分段线性函数,
     以样本的精确上包络(knot割平面)做约束生成,收敛到全情景LP的精确最优。
模式:sp(随机规划) / det(确定性基准:预测当真值) / oracle(完美预见下界)。
国赛3 因果化:sp 情景抽样改用逐日扩展窗口拟合缓存 walk_fits.npz
     (walk_fits.py 产出,第 k 天只用日历上严格早于该日的样本拟合误差分布),
     S 默认 300(消融重跑统一口径)。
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
import sp_common as sc


def frozen(fit):
    if fit.get("method") == "zero":
        return None
    return fit


def sample_day(k, FL, FP, fits, S, rng):
    """逐日独立抽样 S 个情景的净负载 (S,144),按列升序排序返回。

    fits["_walk"] 存在时用第 k 天的因果(扩展窗口)分布(walk_fits 缓存),
    否则回退全局拟合(国赛2 口径兼容)。
    """
    wf = fits.get("_walk")
    fd = wf[k] if wf is not None else None
    L = np.empty((S, sc.NT))
    P = np.empty((S, sc.NT))
    for h, cols in enumerate(sc.hour_cols()):
        fL = fd["load"][h] if fd is not None else fits["load"][h]
        uL = np.clip(rng.random((S, 6)), 1e-6, 1 - 1e-6)   # u 截断防 ppf 病态尾
        e = st.t.ppf(uL, *fL["args"]) if fL["family"] == "t" \
            else getattr(st, fL["family"]).ppf(uL, *fL["args"])
        if fd is not None:
            e = np.clip(e, fL["lo"], fL["hi"])   # 极端重尾截断(walk_fits 记录极差)
        L[:, cols] = np.maximum(0.0, FL[k, cols][None, :] + e)
        fP = fd["pv"] if fd is not None else fits["pv"]
        fP = fP[h]
        if fP.get("method") == "zero":
            P[:, cols] = 0.0       # 该段无活跃预报,显式置零(np.empty 不可留空)
            continue
        u = np.clip(rng.random((S, 6)), 1e-6, 1 - 1e-6)
        if fP.get("method") == "ecdf":
            srt = np.asarray(fP["samples"])
            r = np.interp(u, (np.arange(srt.size) + 0.5) / srt.size, srt)
        else:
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


def load_fits():
    """国赛3:逐日因果(扩展窗口)拟合缓存;全局 error_fit.json 弃用。"""
    import walk_fits
    return {"use_model": None, "_walk": walk_fits.load_all()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sp", "det", "oracle"], default="sp")
    ap.add_argument("--S", type=int, default=300)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--limit", type=int, default=0, help="仅求解前N天(基准测试用)")
    ap.add_argument("--maxrounds", type=int, default=60)
    ap.add_argument("--tol", type=float, default=1e-7)
    args = ap.parse_args()

    sc.CKPT.mkdir(parents=True, exist_ok=True)
    (sc.CKPT / args.mode).mkdir(exist_ok=True)
    price = sc.load_price()
    adates, Lreal, Preal = sc.load_actuals()
    apos = {d: i for i, d in enumerate(adates)}

    if args.mode == "sp":
        fits = load_fits()
        fdates, FL, FP = sc.load_forecasts(fits.get("use_model"))
    else:
        fdates, FL, FP = sc.load_forecasts(None)
    days = list(range(len(fdates)))
    if args.limit:
        days = days[: args.limit]

    logp = sc.RES / f"{args.mode}_solve_log.csv"
    if not logp.exists():
        logp.write_text("day,date,obj,plan_cost,exp_emerg_cost,rounds,rows,maxviol,"
                        "simult,solve_s\n", encoding="utf-8")

    for k in days:
        ck = sc.CKPT / args.mode / f"day_{k:03d}.npz"
        if ck.exists():
            continue
        if args.mode == "sp":
            rng = np.random.default_rng(args.seed * 1000 + k)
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
            f.write(f"{k},{fdates[k]},{out['obj']:.2f},{plan_cost:.2f},{exp_emerg:.2f},"
                    f"{out['rounds']},{out['rows']},{out['maxviol']:.2e},"
                    f"{out['simult']:.2e},{out['solve_s']:.2f}\n")
        print(f"[{args.mode}] day {k:3d} {fdates[k]} obj={out['obj']:.1f} "
              f"plan={plan_cost:.1f} emerg={exp_emerg:.1f} rounds={out['rounds']} "
              f"rows={out['rows']} viol={out['maxviol']:.1e} "
              f"simult={out['simult']:.1e} {out['solve_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

