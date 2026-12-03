# -*- coding: utf-8 -*-
"""步骤2b:混合口径(30h 窗口计划 + 重调度结算),先选型版。

在 sp 管线上只改两个机制,其余(情景抽样、种子、S)与 sp 同口径:
  机制1  30h 窗口计划层:计划层 LP 改为 144+36 尾段(复制当日 0-6h 预测),
         末段 SOC 自由,实际末 SOC 逐日滚动——替代 E(0)=E(144)=6000 日闭环,
         目的:让日末余电留到次日,减少弃光与无效购电;
  机制2  运行层重调度结算:实际曲线揭示后 LP 重优化充放电(g 刚性),
         缺口先取消充电再耗 SOC,残余缺口才按 5 倍价购入——
         目的:消除"电池还有电却按 5 倍价买电"的刚性执行损失。

先选型版:情景 = sample_day + daily_fits 逐日因果参数(族由首月选型定死,
seed=2026*1000+优化日序, S=300,与 sp 严格同情景可比)。计划层割平面 LP
复用 rp_plan.solve_plan_rp(ns=...),结算复用 common.solve_operation。

产出:data/hybrid_daily.csv、结果/hybrid_summary.json
      (留口:--gamma-plan g --tag t → checkpoint/rp_hybrid_t +
       data/hybrid_daily_t.csv + 结果/hybrid_summary_t.json)
复现:python code/step2b_hybrid.py [--gamma-plan 1.0 --tag ""] [--limit N]
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import argparse
import time
import json
from pathlib import Path
import numpy as np
import pandas as pd

SP_DIR = Path(__file__).resolve().parent
ROOT = SP_DIR.parent
sys.path.insert(0, str(SP_DIR))                 # 包内平铺:sp_common/step2_solve/...

import sp_common as sc
from step2_solve import sample_day, load_fits
from rp_plan import solve_plan_rp
from common import solve_operation

T0 = time.time()
def log(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)

S = 300
SEED_BASE = 2026


def _sfx(tag, gp):
    """产物文件名后缀:tag 优先;无 tag 但 γ_plan≠1 也加后缀,避免覆盖现行口径。"""
    if tag:
        return f"_{tag}"
    return f"_gp{gp:.2f}" if abs(gp - 1.0) > 1e-9 else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma-plan", type=float, default=1.0,
                    help="计划层紧急单价放大系数 κ_eff=κ·γ(留口校准,P4)")
    ap.add_argument("--tag", default="",
                    help="产物后缀:checkpoint=rp_hybrid[_tag],"
                         "daily/summary 文件名加 _tag(默认空=现行口径)")
    ap.add_argument("--limit", type=int, default=0,
                    help="仅跑优化期前N天(冒烟用),0=全量 334 天")
    args = ap.parse_args()
    gp, tag = args.gamma_plan, args.tag
    CKPT = sc.RES / "checkpoint" / (f"rp_hybrid_{tag}" if tag else "rp_hybrid")
    daily_name = f"hybrid_daily{_sfx(tag, gp)}.csv"
    summ_name = f"hybrid_summary{_sfx(tag, gp)}.json"

    price = sc.load_price()
    adates, Lreal, Preal = sc.load_actuals()
    apos = {d: i for i, d in enumerate(adates)}
    fdates, FL, FP = sc.load_forecasts()
    fits = load_fits(fdates)
    opt0 = sc.opt_start_pos(fdates)
    days = list(range(opt0, len(fdates)))
    if args.limit:
        days = days[: args.limit]
    n_days = len(days)
    log(f"情景/预测文件: {len(fdates)} 天 {fdates[0]}..{fdates[-1]},"
        f"优化期 {n_days} 天  误差族 use_model={fits.get('use_model')}  "
        f"S={S}  gamma_plan={gp} tag={tag or '(现行)'}")

    out = {k: np.zeros(n_days) for k in
           ["plan_cost", "emerg_cost", "total", "u_energy", "w_energy",
            "soc_start", "soc_end", "rounds", "rows", "e_emerg_lp", "solve_s"]}
    g_plan_all = np.zeros((n_days, sc.NT))
    u_all = np.zeros((n_days, sc.NT))
    date_all = []
    soc0 = sc.E0
    CKPT.mkdir(parents=True, exist_ok=True)

    for i, k in enumerate(days):        # i=优化日序,k=预报行序
        t0 = time.time()
        rng = np.random.default_rng(SEED_BASE * 1000 + i)   # 与 sp 同种子口径
        Ns = sample_day(k, FL, FP, fits, S, rng)
        plan = solve_plan_rp(price, ns=Ns, soc0=soc0,
                             l_tail=FL[k][:36], p_tail=FP[k][:36],
                             kappa=sc.KAPPA * gp)
        assert plan["ok"], (i, plan["status"])
        di = apos[fdates[k]]
        op = solve_operation(price, plan["g"], Lreal[di], Preal[di], soc0,
                             FL[k][:36], FP[k][:36])
        assert op["ok"], (i, op["status"])
        out["plan_cost"][i] = plan["cost_plan"]
        out["emerg_cost"][i] = op["cost_emergency"]
        out["u_energy"][i] = op["u"].sum() * sc.DT
        out["w_energy"][i] = op["w"].sum() * sc.DT
        out["soc_start"][i] = soc0
        out["soc_end"][i] = op["s_end"]
        out["rounds"][i] = plan["rounds"]
        out["rows"][i] = plan["rows"]
        out["e_emerg_lp"][i] = plan["e_emerg_lp"]
        out["solve_s"][i] = time.time() - t0
        g_plan_all[i] = plan["g"]
        u_all[i] = op["u"]
        date_all.append(str(fdates[k]))
        np.savez_compressed(
            CKPT / f"day_{i:03d}.npz",
            g=plan["g"], c_plan=plan["c"], d_plan=plan["d"],
            s_end_plan=plan["s_end"], soc0=soc0,
            u=op["u"], w=op["w"], c_op=op["c"], d_op=op["d"], s_end_op=op["s_end"],
            plan_cost=plan["cost_plan"], e_emerg_lp=plan["e_emerg_lp"],
            date=fdates[k])
        soc0 = op["s_end"]
        if (i + 1) % 50 == 0 or i == n_days - 1:
            log(f"  day {i+1:3d}/{n_days} {fdates[k]} "
                f"计划 {plan['cost_plan']:8,.0f} 紧急 {op['cost_emergency']:7,.0f} "
                f"末SOC {op['s_end']:6.0f} rounds={plan['rounds']} "
                f"rows={plan['rows']} {time.time()-t0:.2f}s")

    out["total"] = out["plan_cost"] + out["emerg_cost"]
    tot = out["total"].sum()
    log(f"  混合口径全年：计划费 {out['plan_cost'].sum():>13,.0f} + 紧急费 "
        f"{out['emerg_cost'].sum():>11,.0f} = {tot:>13,.2f} 元")

    # 每日长表(交付镜像落 data/)
    pd.DataFrame({
        "date": date_all,
        "plan_cost": out["plan_cost"], "emerg_cost": out["emerg_cost"],
        "total": out["total"], "u_energy": out["u_energy"],
        "w_energy": out["w_energy"], "soc_start": out["soc_start"],
        "soc_end": out["soc_end"], "rounds": out["rounds"],
        "rows": out["rows"], "e_emerg_lp": out["e_emerg_lp"],
        "solve_s": out["solve_s"],
    }).round(4).to_csv(sc.DATA / daily_name, index=False,
                       encoding="utf-8-sig")

    # 对照基线(包内无 KPI汇总.csv 时跳过该节)
    kpi_path = sc.RES / "KPI汇总.csv"
    have_kpi = kpi_path.exists()
    if have_kpi:
        kpi = pd.read_csv(kpi_path)
        sp_row = kpi[kpi["方案"].astype(str).str.contains("随机规划", na=False)].iloc[0]

    summary = {
        "口径": {
            "情景": f"先选型版逐日因果分布(族首月 AIC 定死,参数逐日重估), "
                    f"seed={SEED_BASE}*1000+优化日序, S={S}",
            "预报源": "扩展重训预报 q2_pred_rf_ext_*.csv(357 天,与拟合残差同源)",
            "计划层": "30h 窗口(尾段 36 段复制当日 0-6h 预测、g 自由),末段 SOC 自由, "
                      "实际末 SOC 逐日滚动(替代 E(0)=E(144)=6000 日闭环)",
            "计划层紧急单价": f"κ_eff = κ·γ_plan = {sc.KAPPA}×{gp}"
                             if abs(gp - 1.0) > 1e-9 else "κ(未放大)",
            "结算层": "运行层重调度:g 刚性执行,实际曲线揭示后 LP 重优化充放电——"
                      "缺口先取消充电再耗 SOC,残余缺口 5 倍价购入;弃光前先充电池",
        },
        "全年费用": {
            "计划购电量_kWh": round(float(g_plan_all.sum(-1).sum() * sc.DT), 1),
            "计划购电费_元": round(float(out["plan_cost"].sum()), 2),
            "紧急购电费_元": round(float(out["emerg_cost"].sum()), 2),
            "总费用_元": round(float(tot), 2),
            "紧急购电量_kWh": round(float(out["u_energy"].sum()), 1),
            "弃光电量_kWh": round(float(out["w_energy"].sum()), 1),
            "LP口径期望紧急费_元": round(float(out["e_emerg_lp"].sum()), 2),
            "消减率_实际除LP": round(float(out["emerg_cost"].sum()
                                           / max(out["e_emerg_lp"].sum(), 1e-9)), 4),
        },
        "基线sp对照(刚性执行)": {
            "计划购电量_万kWh": round(float(sp_row["计划购电量(万kWh)"]), 2),
            "计划购电费_元": round(float(sp_row["计划购电费(万元)"]) * 1e4, 2),
            "紧急购电量_kWh": round(float(sp_row["紧急购电量(万kWh)"]) * 1e4, 1),
            "紧急购电费_元": round(float(sp_row["紧急购电费(万元)"]) * 1e4, 2),
            "弃光_万kWh": round(float(sp_row["弃光(万kWh)"]), 2),
            "总费用_元": round(float(sp_row["全年总费用(万元)"]) * 1e4, 2),
        } if have_kpi else None,
        "诊断": {
            "割平面轮数": {"中位": float(np.median(out["rounds"])),
                          "最大": float(out["rounds"].max())},
            "LP 行数": {"中位": float(np.median(out["rows"])),
                        "最大": float(out["rows"].max())},
            "末SOC": {"最小": float(out["soc_end"].min()),
                      "最大": float(out["soc_end"].max()),
                      "均值": float(out["soc_end"].mean())},
            "单日耗时秒": {"中位": float(np.median(out["solve_s"])),
                           "最大": float(out["solve_s"].max())},
            "总耗时秒": round(time.time() - T0, 1),
        },
    }
    with open(sc.RES / summ_name, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    a = summary["全年费用"]
    print(json.dumps(a, ensure_ascii=False, indent=2))
    if have_kpi:
        b = summary["基线sp对照(刚性执行)"]
        log(f"对照: 混合 {a['总费用_元']:,.0f} vs 基线sp {b['总费用_元']:,.0f} 元, "
            f"差 {a['总费用_元'] - b['总费用_元']:+,.0f} 元 "
            f"(计划费差 {a['计划购电费_元'] - b['计划购电费_元']:+,.0f}, "
            f"紧急费差 {a['紧急购电费_元'] - b['紧急购电费_元']:+,.0f}, "
            f"弃光差 {a['弃光电量_kWh']/1e4 - b['弃光_万kWh']:+.2f} 万kWh)")
    log(f"全部完成,用时 {time.time()-T0:.0f}s")


if __name__ == "__main__":
    main()
