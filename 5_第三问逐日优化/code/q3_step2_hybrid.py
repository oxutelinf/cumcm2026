# -*- coding: utf-8 -*-
"""问题3 先选型 + 95% 胜出门控:实时贪心执行 + 滚动调整层求解(主滚动)。

与 q3 定版 q3_step2_hybrid.py 的差异(先选型包):
  分布  误差族首月定死(残差及分布 包 daily_fits.npz + 本包 walk_fits.py
        补算 pv_kj),参数逐日重估,情景抽样接口与定版一致;
  门控  调整时刻(6/12/18)LP 求出候选曲线 a 后先打擂台再决定是否生效:
        同批情景(make_scen_raw,与 LP 同一抽样)对 换(a) 与 不换(当前选中
        曲线 a_cur,初始=0 点计划 g,6 点换过则 12 点的比较基准是 6 点曲线)
        各做本块 36 段情景执行(gate_block,费用=相对 0 点计划的 α/β 偏差
        罚款 + κ=5 紧急费),胜率 ≥ P_THRES(默认 0.95)才替换,否则保持;
  执行  逐段实时贪心(respond_exec,SOC 沿实际演化),与定版一致;
  记录  每日每时刻门控明细 gate_*.csv(win/rate/swap/两侧费用)+ 每日结算
        log + checkpoint npz + 运行元信息 run_meta_*.json,全部落盘供可视化。

0 点层 = --plan-sub 指定计划来源:sp(Q2 sp 计划,V2=只加先用电池)或
rp_hybrid(Q2 混合 30h 窗口计划,V3=电池+30h 都加)。
两种执行变体(--exec):rt 实时运行(主口径)/ cv 结算理想化(对照)。

复现:python code/q3_step2_hybrid.py
      [--gamma 1.00] [--S 50] [--p-thres 0.95] [--plan-sub sp|rp_hybrid]
      [--exec rt|cv] [--noadjust] [--limit N] [--repro]
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import argparse
import json
import time

import numpy as np

from q3_common import (CKPT, RES, NK, SEED, DT, EMIN, EMAX, E0,
                       KAPPA, ALPHA, BETA, GAMMA, sc, solve_adjust_lp,
                       make_scen_raw, build_ctx, load_hybrid_plan,
                       respond_exec, solve_op_window, gate_block)

BLOCKS = ((0, 36, 0), (36, 72, 6), (72, 108, 12), (108, 144, 18))
T0 = time.time()


def solve_day(k, date, price, ctx, S_, gamma, soc_start, maxrounds, tol,
              exec_mode="rt", noadjust=False, p_thres=0.95, plan_sub="sp"):
    """单日滚动求解:三时刻门控 + 分块执行,返回结果 dict(含门控明细)。"""
    t0 = time.time()
    rng = np.random.default_rng(np.random.SeedSequence([SEED, int(k)]))

    hp = load_hybrid_plan(k, sub=plan_sub)
    assert str(hp["date"]) == date, "混合计划日期与滚动日历不一致"
    g = np.asarray(hp["g"], float)
    plan_cost = float(hp["plan_cost"])
    s_end_plan = float(hp["s_end_plan"])
    Lact, Pact = ctx["Lact"][k], ctx["Pact"][k]
    FLk, FPk = ctx["FL"][k], ctx["FP"][k]

    a_cur = g.copy()          # 当前选中曲线(换决策的基准,初始=0 点计划)
    a_fin = g.copy()          # 最终生效曲线(各块执行值,调整费计费口径)
    c_fin = np.zeros(sc.NT)
    d_fin = np.zeros(sc.NT)
    s_fin = np.zeros(sc.NT)
    u_fin = np.zeros(sc.NT)
    soc = float(soc_start)
    soc_start0 = soc
    soc_bp = {0: soc}
    emerg = 0.0
    w_energy = 0.0
    u_blk_e = {}
    outs = {}
    gates = {}
    for (off, t1, ep) in BLOCKS:
        blk = t1 - off
        if ep > 0 and not noadjust:
            tg = time.time()
            Ns_raw = make_scen_raw(k, ep, ctx, S_, rng)
            Ns = np.sort(Ns_raw, axis=0)
            outs[ep] = solve_adjust_lp(Ns, price[off:], g[off:], soc, [],
                                       kappa=KAPPA * gamma, e_end=s_end_plan,
                                       maxrounds=maxrounds, tol=tol)
            a_new = outs[ep]["a"]
            gt = gate_block(price[off:off + blk], g[off:off + blk],
                            a_cur[off:off + blk], a_new[:blk],
                            Ns_raw[:, :blk], soc)
            gates[ep] = {"win": gt["win"], "rate": gt["rate"],
                         "swap": gt["swap"],
                         "c_swap_mean": float(gt["c_swap"].mean()),
                         "c_keep_mean": float(gt["c_keep"].mean()),
                         "lp_obj": float(outs[ep]["obj"]),
                         "gate_s": time.time() - tg}
            if gt["swap"]:
                a_cur[off:] = a_new          # 胜率达标才替换(覆盖到日末)
        a_fin[off:t1] = a_cur[off:t1]

        # 尾段电价 = 全日价格前 36 段(次日 0-6h 谷价,Q2 口径)
        ptail = price[:36]
        if exec_mode == "rt":
            # 实时执行:逐段状态贪心(结算模型下逐段最优,见 respond_exec)
            res = respond_exec(a_cur[off:off + blk], Lact[off:t1],
                               Pact[off:t1], soc)
            u_blk, w_blk = res["u"], res["w"]
            c_blk, d_blk, s_blk = res["c"], res["d"], res["s"]
            soc_next = float(res["s"][-1])
        else:
            op = solve_op_window(price[off:], a_cur[off:], Lact[off:],
                                 Pact[off:], soc, FLk[:36], FPk[:36],
                                 price_tail=ptail)
            u_blk, w_blk = op["u"][:blk], op["w"][:blk]
            c_blk, d_blk, s_blk = op["c"][:blk], op["d"][:blk], op["s"][:blk]
            soc_next = float(op["s"][blk - 1])
        c_fin[off:t1] = c_blk
        d_fin[off:t1] = d_blk
        s_fin[off:t1] = s_blk
        u_fin[off:t1] = u_blk
        u_blk_e[ep] = float(np.sum(u_blk) * DT)
        emerg += float(KAPPA * np.sum(price[off:t1] * u_blk) * DT)
        w_energy += float(np.sum(w_blk) * DT)
        soc = soc_next
        soc_bp[t1] = soc

    fee_adj = float(DT * np.sum(price * (ALPHA * np.maximum(a_fin - g, 0.0)
                                         - BETA * np.maximum(g - a_fin, 0.0))))
    total = plan_cost + fee_adj + emerg
    up_kwh, dn_kwh, emerg_in_ep = {}, {}, {}
    for ep in (6, 12, 18):
        if ep in outs:
            off, blk = NK[ep], 36
            up_kwh[ep] = float(DT * np.sum(np.maximum(a_fin[off:off + blk]
                                                      - g[off:off + blk], 0.0)))
            dn_kwh[ep] = float(DT * np.sum(np.maximum(g[off:off + blk]
                                                      - a_fin[off:off + blk], 0.0)))
            emerg_in_ep[ep] = float(DT * KAPPA
                                    * np.sum(price[off:off + blk]
                                             * outs[ep]["Q"][:blk]))
        else:
            up_kwh[ep] = dn_kwh[ep] = emerg_in_ep[ep] = 0.0

    for v in soc_bp.values():
        assert EMIN - 1e-6 <= v <= EMAX + 1e-6, f"SOC 越界 {v}"
    assert a_fin.min() >= 0, "生效购电为负"

    return {
        "g": g, "a_fin": a_fin, "a_cur": a_cur, "c": c_fin, "d": d_fin,
        "s": s_fin, "u": u_fin, "soc_start": soc_start0, "soc_end": soc,
        "soc_bp": soc_bp, "plan_cost": plan_cost, "fee_adj": fee_adj,
        "emerg": emerg, "total": total, "w_energy": w_energy,
        "u_blk": u_blk_e, "up_kwh": up_kwh, "dn_kwh": dn_kwh,
        "emerg_in_ep": emerg_in_ep,
        "rounds": {ep: outs[ep]["rounds"] for ep in outs},
        "rows": {ep: outs[ep]["rows"] for ep in outs},
        "maxviol": max([outs[ep]["maxviol"] for ep in outs]) if outs else 0.0,
        "simult": max([outs[ep]["simult"] for ep in outs]) if outs else 0.0,
        "gates": gates, "solve_s": time.time() - t0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, default=300)
    ap.add_argument("--gamma", type=float, default=GAMMA)
    ap.add_argument("--p-thres", type=float, default=0.95,
                    help="门控胜率阈值(默认 0.95)")
    ap.add_argument("--exec", dest="exec_mode", choices=["rt", "cv"],
                    default="rt", help="rt=实时运行(主口径), cv=结算理想化对照")
    ap.add_argument("--noadjust", action="store_true",
                    help="基准执行(无调整层,无门控)")
    ap.add_argument("--limit", type=int, default=0, help="仅求解前 N 天(试跑)")
    ap.add_argument("--maxrounds", type=int, default=60)
    ap.add_argument("--tol", type=float, default=1e-7)
    ap.add_argument("--plan-sub", default="sp",
                    help="0 点计划 checkpoint 子目录(sp=V2 刚性,rp_hybrid=V3 混合)")
    args = ap.parse_args()

    import q3_common as qc
    qc.P_THRES = args.p_thres           # gate_block 读模块级阈值

    # tag 含 S:同一 γ 下 S=50 测试与 S=300 定版的 checkpoint/日志分开落盘;
    # 阈值非 0.95 时追加 _P{xx},阈值扫描各档互不覆盖(0.95 沿用无后缀旧名)
    pt = "" if abs(args.p_thres - 0.95) < 1e-9 else f"_P{args.p_thres * 100:.0f}"
    tag = ("base" if args.noadjust
           else f"g{args.gamma:.2f}_S{args.S}{pt}") + "_" + args.exec_mode
    if args.plan_sub != "sp":
        tag = args.plan_sub + "_" + tag
    outdir = CKPT / f"roll_gate_{tag}"
    outdir.mkdir(parents=True, exist_ok=True)

    price = sc.load_price()
    ctx = build_ctx()
    fdates = ctx["fdates"]
    days = list(range(len(fdates)))
    if args.limit:
        days = days[: args.limit]

    logp = RES / f"p3gate_roll_log_{tag}.csv"
    if not logp.exists():
        head = ("day,date,soc_start,plan_cost,fee_adj,emerg,total,soc_end,"
                "up6,dn6,up12,dn12,up18,dn18,u6,u12,u18,u24,w_energy,"
                "win6,rate6,sw6,win12,rate12,sw12,win18,rate18,sw18,"
                "rounds_max,rows_max,maxviol,simult,solve_s")
        logp.write_text(head + "\n", encoding="utf-8")
    gatep = RES / f"p3gate_gates_{tag}.csv"
    if not gatep.exists():
        gatep.write_text("day,date,epoch,S,win,rate,swap,"
                         "c_swap_mean,c_keep_mean,lp_obj,gate_s\n",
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
                        args.maxrounds, args.tol, exec_mode=args.exec_mode,
                        noadjust=args.noadjust, p_thres=args.p_thres,
                        plan_sub=args.plan_sub)
        np.savez_compressed(
            ck, date=date, g=out["g"], a_fin=out["a_fin"], a_cur=out["a_cur"],
            c=out["c"], d=out["d"], s=out["s"], u=out["u"],
            soc_start=out["soc_start"], soc_end=out["soc_end"],
            soc6=out["soc_bp"][36], soc12=out["soc_bp"][72],
            soc18=out["soc_bp"][108],
            plan_cost=out["plan_cost"], fee_adj=out["fee_adj"],
            emerg=out["emerg"], total=out["total"],
            w_energy=out["w_energy"],
            u6=out["u_blk"][0], u12=out["u_blk"][6],
            u18=out["u_blk"][12], u24=out["u_blk"][18],
            up6=out["up_kwh"][6], dn6=out["dn_kwh"][6],
            up12=out["up_kwh"][12], dn12=out["up_kwh"][12],
            up18=out["up_kwh"][18], dn18=out["up_kwh"][18],
            emerg_in6=out["emerg_in_ep"][6], emerg_in12=out["emerg_in_ep"][12],
            emerg_in18=out["emerg_in_ep"][18],
            rounds6=out["rounds"].get(6, 0), rounds12=out["rounds"].get(12, 0),
            rounds18=out["rounds"].get(18, 0),
            maxviol=out["maxviol"], simult=out["simult"],
            solve_s=out["solve_s"])
        gd = out["gates"]
        cols = [f"{k}", date, f"{out['soc_start']:.1f}",
                f"{out['plan_cost']:.2f}", f"{out['fee_adj']:.2f}",
                f"{out['emerg']:.2f}", f"{out['total']:.2f}",
                f"{out['soc_end']:.1f}",
                f"{out['up_kwh'][6]:.1f}", f"{out['dn_kwh'][6]:.1f}",
                f"{out['up_kwh'][12]:.1f}", f"{out['dn_kwh'][12]:.1f}",
                f"{out['up_kwh'][18]:.1f}", f"{out['dn_kwh'][18]:.1f}",
                f"{out['u_blk'][0]:.1f}", f"{out['u_blk'][6]:.1f}",
                f"{out['u_blk'][12]:.1f}", f"{out['u_blk'][18]:.1f}",
                f"{out['w_energy']:.1f}"]
        for ep in (6, 12, 18):
            if ep in gd:
                cols += [f"{gd[ep]['win']}", f"{gd[ep]['rate']:.3f}",
                         f"{int(gd[ep]['swap'])}"]
            else:
                cols += ["0", "0.000", "0"]
        cols += [f"{max(out['rounds'].values()) if out['rounds'] else 0}",
                 f"{max(out['rows'].values()) if out['rows'] else 0}",
                 f"{out['maxviol']:.2e}", f"{out['simult']:.2e}",
                 f"{out['solve_s']:.2f}"]
        with open(logp, "a", encoding="utf-8") as f:
            f.write(",".join(cols) + "\n")
        with open(gatep, "a", encoding="utf-8") as f:
            for ep in (6, 12, 18):
                if ep in gd:
                    f.write(f"{k},{date},{ep},{args.S},{gd[ep]['win']},"
                            f"{gd[ep]['rate']:.4f},{int(gd[ep]['swap'])},"
                            f"{gd[ep]['c_swap_mean']:.2f},"
                            f"{gd[ep]['c_keep_mean']:.2f},"
                            f"{gd[ep]['lp_obj']:.2f},{gd[ep]['gate_s']:.3f}\n")
        soc_start = out["soc_end"]
        n_done += 1
        msg = (f"day {k:3d} {date} plan={out['plan_cost']:9.1f} "
               f"adj={out['fee_adj']:8.1f} emerg={out['emerg']:9.1f} "
               f"tot={out['total']:10.1f} soc_end={out['soc_end']:6.0f} "
               f"gate={gate_str(gd)} {out['solve_s']:.2f}s")
        print(msg, flush=True)

    # ---- 全局汇总:run_meta(参数、总耗时、费用合计、门控统计) ----
    tot_s = time.time() - t_all
    meta = summarize(logp, gatep, args, tag, len(days), tot_s)
    with open(RES / f"run_meta_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"完成:累计 {n_done}/{len(days)} 天,总耗时 {tot_s:.0f}s"
          f"  [tag={tag}]")
    print(json.dumps(meta["费用合计_元"], ensure_ascii=False, indent=2))


def gate_str(gd):
    """单日门控摘要:6/12/18 三时刻 换1/守0。"""
    return "".join("1" if gd.get(ep, {}).get("swap") else "0"
                   for ep in (6, 12, 18))


def summarize(logp, gatep, args, tag, n_days, tot_s):
    """读逐日 log 与门控明细,汇总费用与门控统计。"""
    import pandas as pd
    meta = {"tag": tag, "S": args.S, "p_thres": args.p_thres,
            "gamma": args.gamma, "plan_sub": args.plan_sub,
            "exec": args.exec_mode, "noadjust": args.noadjust,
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
    if df["solve_s"].sum() > 0:
        meta["solve_s"] = {"中位": round(float(df["solve_s"].median()), 2),
                           "最大": round(float(df["solve_s"].max()), 2)}
    if gatep.exists() and not args.noadjust:
        gd = pd.read_csv(gatep)
        gd = gd[gd["day"].isin(range(n_days))].drop_duplicates(
            ["day", "epoch"])
        if len(gd):
            meta["门控统计"] = {
                "擂台次数": int(len(gd)),
                "换计划次数": int(gd["swap"].sum()),
                "换计划比例": round(float(gd["swap"].mean()), 4),
                "胜率中位": round(float(gd["rate"].median()), 4),
                "按时点换计划比例": {
                    str(ep): round(float(g["swap"].mean()), 4)
                    for ep, g in gd.groupby("epoch")},
            }
    return meta


if __name__ == "__main__":
    main()
