# -*- coding: utf-8 -*-
"""问题3 优化窗口细化:先选型 + 胜率门控 + 插值播报,调整层颗粒度 --step 六档。

与 q3_先选型/code/q3_step2_hybrid.py 的差异(求解方式逐条一致):
  调整时刻表 从 {6,12,18} 细化为 t=step,2*step,...,<24(--step 1/2/3/4/6/12):
    step=12 -> {12}(仅午间一次);step=6 -> {6,12,18} 现行协议(应逐位复现
    q3_先选型 S=300 P85 定版);step=4 -> {4,8,12,16,20};
    step=3 -> {3,6,9,12,15,18,21};step=2 -> {2,4,...,22};
    step=1 -> {1,...,23}(逐时);
  信息协议 非官方调整时刻消费插值播报(q3_common.make_scen_raw:负载逐时
    重定心 + 光伏插值播报选源),官方时刻(t%6==0)与 19..23 点委托段
    路由与 q3_先选型 逐位一致;
  门控 每个调整时刻 LP 候选曲线 a vs 当前选中曲线 a_cur 同批情景打擂台,
    胜率 >= 阈值才替换(比较基准链式传递,换过则下一时刻擂台以换后曲线
    为不换侧);0 点计划(sp checkpoint)、执行层逐段贪心、结算(调整费按
    a_fin 相对 g 净额一次)、种子全部沿用 q3_先选型。

记录(本包新增要求):每个调整时刻的门控明细 p3t_gates_*.csv(每行一次
擂台:win/rate/swap/两侧费用/候选曲线相对当前曲线的最大偏差与上下调
电量/生效块相对 0 点计划的上下调电量/LP 轮数/耗时),供调整次数与集中
窗口统计(adjust_profile.py)。

复现:python code/q3t_run_step.py --step 6            # 现行协议(校验用)
      python code/q3t_run_step.py --step 1           # 逐时
      [--gamma 1.00] [--S 300] [--p-thres 0.85] [--noadjust] [--limit N]
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import json
import time

import numpy as np

from q3_common import (RES, SEED, DT, NT, E0, EMIN, EMAX, KAPPA, ALPHA, BETA,
                       GAMMA, sc, solve_adjust_lp, make_scen_raw, build_ctx,
                       load_hybrid_plan, respond_exec, gate_block)

T0 = time.time()


def solve_day(k, date, price, ctx, S_, gamma, soc_start, maxrounds, tol,
              step=6, noadjust=False):
    """单日滚动求解:调整时刻表 t=step,2step,..,每时刻门控 + 分块执行。

    块结构:块 b = [6*prev_t, 6*t) 按当前选中曲线 a_cur 执行,块末在 t 点
    做 LP + 门控决定 [6t, 日末) 的新选中曲线;日循环末块执行到 144 段。
    返回结果 dict(含门控明细 gates{t: {...}})。
    """
    t0 = time.time()
    rng = np.random.default_rng(np.random.SeedSequence([SEED, int(k)]))

    hp = load_hybrid_plan(k, sub="sp")
    assert str(hp["date"]) == date, "0 点计划日期与滚动日历不一致"
    g = np.asarray(hp["g"], float)
    plan_cost = float(hp["plan_cost"])
    s_end_plan = float(hp["s_end_plan"])
    Lact, Pact = ctx["Lact"][k], ctx["Pact"][k]

    a_cur = g.copy()          # 当前选中曲线(换决策的基准,初始=0 点计划)
    a_fin = g.copy()          # 最终生效曲线(各块执行值,调整费计费口径)
    c_fin = np.zeros(NT)
    d_fin = np.zeros(NT)
    s_fin = np.zeros(NT)
    u_fin = np.zeros(NT)
    soc = float(soc_start)
    soc_start0 = soc
    soc_bp = {0: soc}
    emerg = 0.0
    w_energy = 0.0
    u_energy = 0.0
    gates = {}
    HOURS = () if noadjust else tuple(range(step, 24, step))
    prev = 0
    for t in HOURS:
        off = 6 * t
        blk = off - prev
        # 执行上一块 [prev, off):曲线为当前 a_cur(SOC 沿实际演化)
        a_fin[prev:off] = a_cur[prev:off]
        res = respond_exec(a_cur[prev:off], Lact[prev:off], Pact[prev:off], soc)
        u_fin[prev:off] = res["u"]
        w_fin_ = res["w"]
        c_fin[prev:off] = res["c"]
        d_fin[prev:off] = res["d"]
        s_fin[prev:off] = res["s"]
        soc = float(res["s"][-1])
        emerg += float(KAPPA * np.sum(price[prev:off] * res["u"]) * DT)
        w_energy += float(np.sum(w_fin_) * DT)
        u_energy += float(np.sum(res["u"]) * DT)
        soc_bp[t] = soc
        # 调整层 t:同批情景 LP(全剩余时域)+ 门控(本块)
        tg = time.time()
        Ns_raw = make_scen_raw(k, t, ctx, S_, rng)
        Ns = np.sort(Ns_raw, axis=0)
        sol = solve_adjust_lp(Ns, price[off:], g[off:], soc, [],
                              kappa=KAPPA * gamma, e_end=s_end_plan,
                              maxrounds=maxrounds, tol=tol)
        a_new = sol["a"]
        gt = gate_block(price[off:off + blk], g[off:off + blk],
                        a_cur[off:off + blk], a_new[:blk],
                        Ns_raw[:, :blk], soc)
        # 生效块偏差:t 点决策后,即将执行的块 [off, off+blk) 的选中曲线
        # 相对 0 点计划的上下调电量(换决策在此之后生效,含末块)
        if gt["swap"]:
            a_cur[off:] = a_new          # 胜率达标才替换(覆盖到日末)
        up_eff = float(DT * np.sum(np.maximum(a_cur[off:off + blk]
                                              - g[off:off + blk], 0.0)))
        dn_eff = float(DT * np.sum(np.maximum(g[off:off + blk]
                                              - a_cur[off:off + blk], 0.0)))
        gates[t] = {"win": gt["win"], "rate": gt["rate"], "swap": gt["swap"],
                    "c_swap_mean": float(gt["c_swap"].mean()),
                    "c_keep_mean": float(gt["c_keep"].mean()),
                    "dev_new_max": float(np.abs(a_new[:blk]
                                                - a_cur[off:off + blk]).max()),
                    "up_new_kwh": float(DT * np.sum(np.maximum(
                        a_new[:blk] - a_cur[off:off + blk], 0.0))),
                    "dn_new_kwh": float(DT * np.sum(np.maximum(
                        a_cur[off:off + blk] - a_new[:blk], 0.0))),
                    "up_eff_kwh": up_eff, "dn_eff_kwh": dn_eff,
                    "lp_obj": float(sol["obj"]), "lp_rounds": int(sol["rounds"]),
                    "lp_rows": int(sol["rows"]),
                    "gate_s": time.time() - tg}
        prev = off

    # 末块 [prev, 144):无调整日为全日
    res = respond_exec(a_cur[prev:], Lact[prev:], Pact[prev:], soc)
    u_fin[prev:] = res["u"]
    c_fin[prev:] = res["c"]
    d_fin[prev:] = res["d"]
    s_fin[prev:] = res["s"]
    soc = float(res["s"][-1])
    emerg += float(KAPPA * np.sum(price[prev:] * res["u"]) * DT)
    w_energy += float(np.sum(res["w"]) * DT)
    u_energy += float(np.sum(res["u"]) * DT)
    soc_bp[24] = soc
    a_fin[prev:] = a_cur[prev:]

    fee_adj = float(DT * np.sum(price * (ALPHA * np.maximum(a_fin - g, 0.0)
                                         - BETA * np.maximum(g - a_fin, 0.0))))
    total = plan_cost + fee_adj + emerg
    for v in soc_bp.values():
        assert EMIN - 1e-6 <= v <= EMAX + 1e-6, f"SOC 越界 {v}"
    assert a_fin.min() >= 0, "生效购电为负"

    return {
        "g": g, "a_fin": a_fin, "a_cur": a_cur, "c": c_fin, "d": d_fin,
        "s": s_fin, "u": u_fin, "soc_start": soc_start0, "soc_end": soc,
        "plan_cost": plan_cost, "fee_adj": fee_adj,
        "emerg": emerg, "total": total, "w_energy": w_energy,
        "u_energy": u_energy,
        "rounds": {t: gates[t]["lp_rounds"] for t in gates},
        "rows_max": max([gates[t]["lp_rows"] for t in gates]) if gates else 0,
        "maxviol": 0.0, "simult": 0.0,
        "gates": gates, "solve_s": time.time() - t0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=6, choices=[1, 2, 3, 4, 6, 12],
                    help="调整层颗粒度(小时):t=step,2step,...,<24")
    ap.add_argument("--S", type=int, default=50)
    ap.add_argument("--gamma", type=float, default=GAMMA)
    ap.add_argument("--p-thres", type=float, default=0.85,
                    help="门控胜率阈值(默认 0.85,q3_先选型 定版)")
    ap.add_argument("--noadjust", action="store_true",
                    help="基准执行(无调整层,无门控)")
    ap.add_argument("--limit", type=int, default=0, help="仅求解前 N 天(试跑)")
    ap.add_argument("--maxrounds", type=int, default=60)
    ap.add_argument("--tol", type=float, default=1e-7)
    args = ap.parse_args()

    import q3_common as qc
    qc.P_THRES = args.p_thres           # gate_block 读模块级阈值

    # tag:P 非 0.85 档追加后缀互不覆盖(0.85 为定版口径)
    pt = "" if abs(args.p_thres - 0.85) < 1e-9 else f"_P{args.p_thres * 100:.0f}"
    tag = ("base" if args.noadjust
           else f"{args.step}h_g{args.gamma:.2f}_S{args.S}{pt}") + "_rt"
    outdir = RES / "checkpoint" / f"roll_{tag}"
    outdir.mkdir(parents=True, exist_ok=True)
    HOURS = tuple(range(args.step, 24, args.step))

    price = sc.load_price()
    ctx = build_ctx()
    fdates = ctx["fdates"]
    days = list(range(len(fdates)))
    if args.limit:
        days = days[: args.limit]

    logp = RES / f"p3t_roll_log_{tag}.csv"
    if not logp.exists():
        head = ("day,date,soc_start,plan_cost,fee_adj,emerg,total,soc_end,"
                "w_energy,u_energy,up_sum,dn_sum,n_gates,n_swap,"
                "rounds_max,maxviol,simult,solve_s")
        logp.write_text(head + "\n", encoding="utf-8")
    gatep = RES / f"p3t_gates_{tag}.csv"
    if not gatep.exists():
        gatep.write_text("day,date,t,S,win,rate,swap,c_swap_mean,c_keep_mean,"
                         "dev_new_max,up_new_kwh,dn_new_kwh,up_eff_kwh,"
                         "dn_eff_kwh,lp_obj,lp_rounds,gate_s\n",
                         encoding="utf-8")

    t_all = time.time()
    soc_start = float(E0)
    n_done = 0
    for k in days:
        ck = outdir / f"day_{k:03d}.npz"
        if ck.exists():
            z = np.load(ck, allow_pickle=True)
            soc_start = float(z["soc_end"])
            n_done += 1
            continue
        date = fdates[k]
        out = solve_day(k, date, price, ctx, args.S, args.gamma, soc_start,
                        args.maxrounds, args.tol, step=args.step,
                        noadjust=args.noadjust)
        np.savez_compressed(
            ck, date=date, g=out["g"], a_fin=out["a_fin"],
            a_cur=out["a_cur"], c=out["c"], d=out["d"], s=out["s"],
            u=out["u"], soc_start=out["soc_start"], soc_end=out["soc_end"],
            plan_cost=out["plan_cost"], fee_adj=out["fee_adj"],
            emerg=out["emerg"], total=out["total"],
            w_energy=out["w_energy"], u_energy=out["u_energy"],
            ts=np.array(list(out["gates"].keys())),
            win=np.array([out["gates"][t]["win"] for t in HOURS
                          if t in out["gates"]]),
            rate=np.array([out["gates"][t]["rate"] for t in HOURS
                           if t in out["gates"]]),
            swap=np.array([int(out["gates"][t]["swap"]) for t in HOURS
                           if t in out["gates"]]),
            dev_max=np.array([out["gates"][t]["dev_new_max"] for t in HOURS
                              if t in out["gates"]]),
            rounds_max=(max(out["rounds"].values()) if out["rounds"] else 0),
            solve_s=out["solve_s"])
        cols = [f"{k}", date, f"{out['soc_start']:.1f}",
                f"{out['plan_cost']:.2f}", f"{out['fee_adj']:.2f}",
                f"{out['emerg']:.2f}", f"{out['total']:.2f}",
                f"{out['soc_end']:.1f}", f"{out['w_energy']:.1f}",
                f"{out['u_energy']:.1f}",
                f"{sum(gt['up_eff_kwh'] for gt in out['gates'].values()):.1f}",
                f"{sum(gt['dn_eff_kwh'] for gt in out['gates'].values()):.1f}",
                f"{len(out['gates'])}",
                f"{sum(int(gt['swap']) for gt in out['gates'].values())}",
                f"{max(out['rounds'].values()) if out['rounds'] else 0}",
                f"{out['maxviol']:.2e}", f"{out['simult']:.2e}",
                f"{out['solve_s']:.2f}"]
        with open(logp, "a", encoding="utf-8") as f:
            f.write(",".join(cols) + "\n")
        with open(gatep, "a", encoding="utf-8") as f:
            for t in HOURS:
                gt = out["gates"].get(t)
                if gt is None:
                    continue
                f.write(f"{k},{date},{t},{args.S},{gt['win']},"
                        f"{gt['rate']:.4f},{int(gt['swap'])},"
                        f"{gt['c_swap_mean']:.2f},{gt['c_keep_mean']:.2f},"
                        f"{gt['dev_new_max']:.2f},{gt['up_new_kwh']:.1f},"
                        f"{gt['dn_new_kwh']:.1f},{gt['up_eff_kwh']:.1f},"
                        f"{gt['dn_eff_kwh']:.1f},{gt['lp_obj']:.2f},"
                        f"{gt['lp_rounds']},{gt['gate_s']:.3f}\n")
        soc_start = out["soc_end"]
        n_done += 1
        gd = out["gates"]
        msg = (f"day {k:3d} {date} plan={out['plan_cost']:9.1f} "
               f"adj={out['fee_adj']:8.1f} emerg={out['emerg']:9.1f} "
               f"tot={out['total']:10.1f} soc_end={out['soc_end']:6.0f} "
               f"gate={''.join('1' if gd.get(t, {}).get('swap') else '0'
                               for t in HOURS)} {out['solve_s']:.2f}s")
        print(msg, flush=True)

    # ---- 全局汇总:run_meta(参数、总耗时、费用合计、门控统计) ----
    tot_s = time.time() - t_all
    meta = summarize(logp, gatep, args, tag, len(days), tot_s)
    with open(RES / f"run_meta_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"完成:累计 {n_done}/{len(days)} 天,总耗时 {tot_s:.0f}s"
          f"  [tag={tag}]")
    print(json.dumps(meta["费用合计_元"], ensure_ascii=False, indent=2))


def summarize(logp, gatep, args, tag, n_days, tot_s):
    """读逐日 log 与门控明细,汇总费用与门控统计。"""
    import pandas as pd
    meta = {"tag": tag, "step_h": args.step, "S": args.S,
            "p_thres": args.p_thres, "gamma": args.gamma,
            "noadjust": args.noadjust,
            "n_days": n_days, "total_s": round(tot_s, 1)}
    if not logp.exists() or n_days == 0:
        return meta
    df = pd.read_csv(logp)
    df = df[df["day"].isin(range(n_days))].drop_duplicates("day")
    meta["费用合计_元"] = {
        "计划费": round(float(df["plan_cost"].sum()), 2),
        "调整费": round(float(df["fee_adj"].sum()), 2),
        "紧急费": round(float(df["emerg"].sum()), 2),
        "实际结算": round(float(df["total"].sum()), 2),
    }
    meta["电量合计"] = {
        "弃光电量_kWh": round(float(df["w_energy"].sum()), 1),
        "紧急购电量_kWh": round(float(df["u_energy"].sum()), 1),
        "生效上调电量_kWh": round(float(df["up_sum"].sum()), 1),
        "生效下调电量_kWh": round(float(df["dn_sum"].sum()), 1),
    }
    if df["solve_s"].sum() > 0:
        meta["solve_s"] = {"中位": round(float(df["solve_s"].median()), 2),
                           "最大": round(float(df["solve_s"].max()), 2)}
    if gatep.exists() and not args.noadjust:
        gd = pd.read_csv(gatep)
        gd = gd[gd["day"].isin(range(n_days))].drop_duplicates(["day", "t"])
        if len(gd):
            meta["门控统计"] = {
                "擂台次数": int(len(gd)),
                "换计划次数": int(gd["swap"].sum()),
                "换计划比例": round(float(gd["swap"].mean()), 4),
                "胜率中位": round(float(gd["rate"].median()), 4),
                "换计划比例_按时点": {
                    str(t): round(float(g["swap"].mean()), 4)
                    for t, g in gd.groupby("t")},
                "换计划次数_按时点": {
                    str(t): int(g["swap"].sum())
                    for t, g in gd.groupby("t")},
            }
    return meta


if __name__ == "__main__":
    main()
