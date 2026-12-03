# -*- coding: utf-8 -*-
"""Q2 敏感性分析:日循环首末 SOC 约束 E0(基准 6000 kWh)以 500 为步长波动。

复用 q2_先选型 求解内核,算法零改动:import 后对 sp_common.E0 打补丁
(step2_solve.solve_day_lp 在调用期读取 sc.E0 作为 E(0)=E(144)),其余口径
(种子 2026*1000+优化日序、S=300 情景、扩展预报、daily_fits 拟合缓存、
执行层重调度滚动)与定版管线严格一致,故 E0=6000 应逐位复现定版数值
(sens_collect.py --check-only 负责校验)。

三个对象对 E0 的依赖路径不同,是本分析的设计要点:
  v1     版本一(日循环):E(0)=E(144)=E0 每日硬约束,直接受 E0 驱动;
  oracle 完美预见下界:同为逐日 LP 且锁 E(0)=E(144)=E0,随 E0 变化;
  v2     版本二(30h 窗口):E0 仅作首日计划/执行初值,此后实际末 SOC 逐日
         滚动、日末自由,预期对 E0 几乎不敏感(滚动机制的稳健性对照)。

用法(在 q2敏感性 包根下):
  python code/sens_e0.py --part v1     --e0s 1500 2000 ...
  python code/sens_e0.py --part oracle --e0s ...
  python code/sens_e0.py --part v2     --e0s ...
  --limit N 仅跑优化期前 N 天(冒烟);不同 E0 相互独立,可多进程分片并行。

产出:results/<part>/e0_<E0>.json(全年汇总)+ e0_<E0>_curves.npz(逐日明细
与计划/执行曲线),E0 记为整数 kWh。
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
Q2CODE = HERE.parents[1] / "q2_先选型" / "code"
sys.path.insert(0, str(Q2CODE))

import sp_common as sc  # noqa: E402
from step2_solve import sample_day, load_fits, solve_day_lp  # noqa: E402
from rp_plan import solve_plan_rp  # noqa: E402
from common import solve_operation  # noqa: E402

OUT = HERE.parents[0] / "results"   # q2敏感性/results
SEED = 2026
S = 300
E0_GRID = list(range(1500, 10501, 500))   # 含基准 6000,19 点,全部在 [1200,10800] 内


def _common_data():
    price = sc.load_price()
    adates, Lreal, Preal = sc.load_actuals()
    apos = {d: i for i, d in enumerate(adates)}
    fdates, FL, FP = sc.load_forecasts()
    opt0 = sc.opt_start_pos(fdates)
    days = list(range(opt0, len(fdates)))
    return price, Lreal, Preal, apos, fdates, FL, FP, days


def _save(part, e0, summary, daily: dict, curves: dict):
    d = OUT / part
    d.mkdir(parents=True, exist_ok=True)
    tag = f"e0_{int(round(e0))}"
    with open(d / f"{tag}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    np.savez_compressed(d / f"{tag}_curves.npz", **daily, **curves)
    print(f"[{part}] E0={e0:.0f} 写出 {tag}.json + curves.npz", flush=True)


def run_v1(E0, price, Lreal, Preal, apos, fdates, FL, FP, days, limit):
    """版本一:逐日 E(0)=E(144)=E0 计划层 + 执行层重调度滚动结算。"""
    sc.E0 = float(E0)
    t00 = time.time()
    fits = load_fits(fdates)
    if limit:
        days = days[:limit]
    n = len(days)
    scal = {k: np.zeros(n) for k in
            ["obj", "plan_cost", "exp_emerg", "emerg_cost", "u_energy",
             "w_energy", "soc_start", "soc_end", "rounds", "rows", "solve_s"]}
    dates, Pb, Pc, Pd, E = [], [], [], [], []
    soc0 = sc.E0
    for i, k in enumerate(days):
        rng = np.random.default_rng(SEED * 1000 + i)
        Ns = sample_day(k, FL, FP, fits, S, rng)
        out = solve_day_lp(Ns, price)
        di = apos[fdates[k]]
        op = solve_operation(price, out["Pb"], Lreal[di], Preal[di], soc0,
                             FL[k][:36], FP[k][:36])
        assert "Optimal" in str(op["status"]), (i, op["status"])
        scal["obj"][i] = out["obj"]
        scal["plan_cost"][i] = float(sc.DT * np.sum(price * out["Pb"]))
        scal["exp_emerg"][i] = float(sc.DT * sc.KAPPA * np.sum(price * out["Q"]))
        scal["emerg_cost"][i] = op["cost_emergency"]
        scal["u_energy"][i] = float(np.sum(op["u"]) * sc.DT)
        scal["w_energy"][i] = float(np.sum(op["w"]) * sc.DT)
        scal["soc_start"][i] = soc0
        scal["soc_end"][i] = op["s_end"]
        scal["rounds"][i] = out["rounds"]
        scal["rows"][i] = out["rows"]
        scal["solve_s"][i] = out["solve_s"]
        dates.append(str(fdates[k]))
        Pb.append(out["Pb"]); Pc.append(out["Pc"]); Pd.append(out["Pd"])
        E.append(out["E"])
        soc0 = float(op["s_end"])
    summary = {
        "part": "v1", "e0": E0, "n_days": n,
        "saa_obj": float(scal["obj"].sum()),
        "plan_cost": float(scal["plan_cost"].sum()),
        "exp_emerg_lp": float(scal["exp_emerg"].sum()),
        "emerg_cost": float(scal["emerg_cost"].sum()),
        "total": float(scal["plan_cost"].sum() + scal["emerg_cost"].sum()),
        "u_kwh": float(scal["u_energy"].sum()),
        "w_kwh": float(scal["w_energy"].sum()),
        "solve_s": time.time() - t00,
    }
    _save("v1", E0, summary, {"date": np.array(dates), **scal},
          {"Pb": np.array(Pb), "Pc": np.array(Pc), "Pd": np.array(Pd),
           "E": np.array(E)})
    return summary


def run_oracle(E0, price, Lreal, Preal, apos, fdates, FL, FP, days, limit):
    """完美预见下界:真实曲线当唯一情景,逐日 LP 仍锁 E(0)=E(144)=E0。"""
    sc.E0 = float(E0)
    t00 = time.time()
    if limit:
        days = days[:limit]
    n = len(days)
    scal = {k: np.zeros(n) for k in ["obj", "plan_cost", "rounds", "solve_s"]}
    dates, Pb, E = [], [], []
    for i, k in enumerate(days):
        di = apos[fdates[k]]
        Ns = (Lreal[di] - Preal[di])[None, :]
        out = solve_day_lp(Ns, price)
        scal["obj"][i] = out["obj"]
        scal["plan_cost"][i] = float(sc.DT * np.sum(price * out["Pb"]))
        scal["rounds"][i] = out["rounds"]
        scal["solve_s"][i] = out["solve_s"]
        dates.append(str(fdates[k]))
        Pb.append(out["Pb"]); E.append(out["E"])
    summary = {
        "part": "oracle", "e0": E0, "n_days": n,
        "saa_obj": float(scal["obj"].sum()),
        "plan_cost": float(scal["plan_cost"].sum()),
        "solve_s": time.time() - t00,
    }
    _save("oracle", E0, summary, {"date": np.array(dates), **scal},
          {"Pb": np.array(Pb), "E": np.array(E)})
    return summary


def run_v2(E0, price, Lreal, Preal, apos, fdates, FL, FP, days, limit):
    """版本二:30h 窗口计划层,首日初值 E0,此后实际末 SOC 滚动。"""
    sc.E0 = float(E0)
    t00 = time.time()
    fits = load_fits(fdates)
    if limit:
        days = days[:limit]
    n = len(days)
    scal = {k: np.zeros(n) for k in
            ["plan_cost", "emerg_cost", "e_emerg_lp", "u_energy", "w_energy",
             "soc_start", "soc_end", "rounds", "rows", "solve_s"]}
    dates, g, u, w = [], [], [], []
    soc0 = sc.E0
    for i, k in enumerate(days):
        td = time.time()
        rng = np.random.default_rng(SEED * 1000 + i)
        Ns = sample_day(k, FL, FP, fits, S, rng)
        plan = solve_plan_rp(price, ns=Ns, soc0=soc0,
                             l_tail=FL[k][:36], p_tail=FP[k][:36],
                             kappa=sc.KAPPA)
        assert plan["ok"], (i, plan["status"])
        di = apos[fdates[k]]
        op = solve_operation(price, plan["g"], Lreal[di], Preal[di], soc0,
                             FL[k][:36], FP[k][:36])
        assert "Optimal" in str(op["status"]), (i, op["status"])
        scal["plan_cost"][i] = plan["cost_plan"]
        scal["emerg_cost"][i] = op["cost_emergency"]
        scal["e_emerg_lp"][i] = plan["e_emerg_lp"]
        scal["u_energy"][i] = float(np.sum(op["u"]) * sc.DT)
        scal["w_energy"][i] = float(np.sum(op["w"]) * sc.DT)
        scal["soc_start"][i] = soc0
        scal["soc_end"][i] = op["s_end"]
        scal["rounds"][i] = plan["rounds"]
        scal["rows"][i] = plan["rows"]
        scal["solve_s"][i] = time.time() - td
        dates.append(str(fdates[k]))
        g.append(plan["g"]); u.append(op["u"]); w.append(op["w"])
        soc0 = float(op["s_end"])
    summary = {
        "part": "v2", "e0": E0, "n_days": n,
        "saa_obj": float(scal["plan_cost"].sum() + scal["e_emerg_lp"].sum()),
        "plan_cost": float(scal["plan_cost"].sum()),
        "exp_emerg_lp": float(scal["e_emerg_lp"].sum()),
        "emerg_cost": float(scal["emerg_cost"].sum()),
        "total": float(scal["plan_cost"].sum() + scal["emerg_cost"].sum()),
        "u_kwh": float(scal["u_energy"].sum()),
        "w_kwh": float(scal["w_energy"].sum()),
        "solve_s": time.time() - t00,
    }
    _save("v2", E0, summary, {"date": np.array(dates), **scal},
          {"g": np.array(g), "u": np.array(u), "w": np.array(w)})
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["v1", "oracle", "v2"], required=True)
    ap.add_argument("--e0s", type=float, nargs="+", default=E0_GRID)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    for e0 in args.e0s:
        assert sc.EMIN <= e0 <= sc.EMAX, f"E0={e0} 超出 SOC 可行域 [{sc.EMIN},{sc.EMAX}]"

    price, Lreal, Preal, apos, fdates, FL, FP, days = _common_data()
    runner = {"v1": run_v1, "oracle": run_oracle, "v2": run_v2}[args.part]
    for e0 in args.e0s:
        t0 = time.time()
        s = runner(e0, price, Lreal, Preal, apos, fdates, FL, FP, days,
                   args.limit)
        print(f"[{args.part}] E0={e0:.0f} 完成 {time.time()-t0:.0f}s  "
              f"SAA={s['saa_obj']:,.0f} total={s.get('total', s['saa_obj']):,.0f}",
              flush=True)


if __name__ == "__main__":
    main()
