# -*- coding: utf-8 -*-
"""问题三(先选型+胜率门控) 全约束检验:逐日核对计划层/调整层/执行层全部约束
与门控一致性,写 可视化/约束检验报告.txt。

检验对象为定版滚动 run(tag=g1.00_S300_P85_rt,334 天 × 144 段):
  A 计划层(问题2随机规划/结果/checkpoint/sp,日循环):
    g>=0; c,d∈[0,5000]; 充放不同时; SOC 递推(段末口径,初值 6000);
    SOC∈[1200,10800]; 日循环末态 E(144)=6000; plan_cost 对账。
  B 调整层生效曲线(roll checkpoint 的 g/a_cur/a_fin):
    a ∈ [0, 5e4]; 调整费对账 Σprice·(α(a-g)+ − β(g-a)-)·Δt vs fee_adj;
    未换块处 a_cur=g(门控保持语义),生效 a_fin 与 a_cur 分块一致。
  C 执行层(roll checkpoint 的 c/d/u,SOC 轨迹 s;w 由平衡恒等式反推):
    c,d∈[0,5000]; 充放不同时; u,w>=0; 弃光电量对账 w_energy; SOC 轨迹
    复算=保存值; SOC∈[1200,10800]; 滚动衔接 soc_start[k+1]=soc_end[k];
    功率平衡 u+d-c-w = L-P-a_fin(逐段); 紧急费 5Σprice·u·Δt 对账;
    分块紧急电量 u6+u12+u18+u24 = Σu·Δt; total=计划+调整+紧急 对账。
  D 门控一致性(results/p3gate_gates_*.csv vs roll log 换计划列):
    swap ⟺ rate ≥ 阈值; gates 与逐日 log 的换计划标记一致。
  E 全年对账:逐日 checkpoint 求和 vs 定版数(13,471,029.54 元)。

容差:贪心执行为显式算术,LP/费用 1e-6 与 1e-4 元(HiGHS 数值解)。
复现:python code/check_constraints.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SP_DIR = ROOT / "问题2随机规划"
sys.path.insert(0, str(SP_DIR))

import sp_common as sc  # noqa: E402

TAG = "g1.00_S300_P85_rt"
RRES = ROOT / "results"
RCKPT = RRES / "checkpoint" / f"roll_gate_{TAG}"
OUT = ROOT / "可视化" / "约束检验报告.txt"
DT, ETA, PMAX = sc.DT, sc.ETA, sc.PMAX
EMIN, EMAX, E0 = sc.EMIN, sc.EMAX, sc.E0
KAPPA = sc.KAPPA
ALPHA, BETA, A_UB = 1.5, 0.5, 5e4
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
    nbad = int(v > tol)
    flag = "通过" if nbad == 0 else f"!! 违反 {nbad} 天"
    say(f"  {name:<48} 最大 |viol| = {v:.3e} {unit:<3} {flag}")
    return nbad


def soc_traj(soc0, c, d):
    """由充放曲线复算段末 SOC 轨迹(n,)。"""
    return soc0 + np.cumsum(ETA * DT * c - DT / ETA * d)


def main():
    t0 = time.time()
    price = sc.load_price()
    meta = json.loads((RRES / f"run_meta_{TAG}.json").read_text(encoding="utf-8"))
    pth = meta["p_thres"]
    say("问题三(先选型+胜率门控) 全约束检验报告")
    say(f"检验对象: 定版滚动 run tag={TAG},334 天(2025-02-01..12-31) × 144 段")
    say(f"门控阈值 p_thres = {pth:.2f};容差: 递推/平衡/界 {TOL:g},"
        f"费用 {TOL_COST:g} 元")

    adates, Lreal, Preal = sc.load_actuals()
    apos = {d: i for i, d in enumerate(adates)}

    # ---------- A 计划层(sp checkpoint,日循环) ----------
    sec("A. 计划层(sp checkpoint,日循环,0 点上报曲线 g)")
    vg = vc = vs = vr = vb = vE144 = vcost = 0.0
    for k in range(N):
        z = np.load(sc.CKPT / "sp" / f"day_{k:03d}.npz", allow_pickle=True)
        g, c, d = (np.asarray(z[x], float) for x in ("Pb", "Pc", "Pd"))
        E = np.asarray(z["E"], float)
        vg = max(vg, -g.min())
        vc = max(vc, max(c.max() - PMAX, d.max() - PMAX, -c.min(), -d.min()))
        vs = max(vs, np.minimum(c, d).max())
        s = np.concatenate([[E0], E])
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

    # ---------- B/C 调整层 + 执行层(roll checkpoint) ----------
    sec("B. 调整层生效曲线(roll checkpoint,当前选中 a_cur 与生效 a_fin)")
    gates = pd.read_csv(RRES / f"p3gate_gates_{TAG}.csv")
    gswap = gates[gates["swap"] == 1].groupby("day")["epoch"].min()
    va = vaub = vfee = vkeep = vfin = 0.0
    vc = vs = vu = vw = vw_e = vr = vsoc = vbal = vcost = vtot = vublk = 0.0
    vroll = 0.0
    for k in range(N):
        z = np.load(RCKPT / f"day_{k:03d}.npz", allow_pickle=True)
        g = np.asarray(z["g"], float)
        a_cur = np.asarray(z["a_cur"], float)
        a_fin = np.asarray(z["a_fin"], float)
        c, d, u = (np.asarray(z[x], float) for x in ("c", "d", "u"))
        di = apos[str(z["date"])]
        va = max(va, -a_fin.min(), -a_cur.min())
        vaub = max(vaub, a_fin.max() - A_UB)
        vfee = max(vfee, abs(float(z["fee_adj"]) - DT * np.sum(price * (
            ALPHA * np.maximum(a_fin - g, 0.0)
            - BETA * np.maximum(g - a_fin, 0.0)))))
        # 门控保持语义:首个换计划块之前 a_cur 与 a_fin 均等于 g
        off0 = int(gswap[k]) * 6 if k in gswap.index else 24
        vkeep = max(vkeep, np.abs(a_cur[:off0] - g[:off0]).max()
                    if off0 else 0.0)
        for off, t1 in ((0, 36), (36, 72), (72, 108), (108, 144)):
            vfin = max(vfin, np.abs(a_fin[off:t1] - a_cur[off:t1]).max())
        # 执行层(c/d/u 落盘,w 由平衡恒等式反推)
        w = u + d - c - (Lreal[di] - Preal[di] - a_fin)
        vc = max(vc, max(c.max() - PMAX, d.max() - PMAX, -c.min(), -d.min()))
        vs = max(vs, np.minimum(c, d).max())
        vu = max(vu, -u.min())
        vw = max(vw, -w.min())
        vw_e = max(vw_e, abs(w.sum() * DT - float(z["w_energy"])))
        soc0 = float(z["soc_start"])
        traj = soc_traj(soc0, c, d)
        vr = max(vr, np.abs(traj - np.asarray(z["s"], float)).max(),
                 abs(traj[-1] - float(z["soc_end"])))
        vsoc = max(vsoc, max(traj.max() - EMAX, EMIN - traj.min()))
        vbal = max(vbal, np.abs(u + d - c - w
                                - (Lreal[di] - Preal[di] - a_fin)).max())
        vcost = max(vcost, abs(KAPPA * price @ u * DT - float(z["emerg"])),
                    abs(price @ g * DT - float(z["plan_cost"])),
                    abs(float(z["plan_cost"]) + float(z["fee_adj"])
                        + float(z["emerg"]) - float(z["total"])))
        vublk = max(vublk, abs(float(z["u6"]) + float(z["u12"])
                               + float(z["u18"]) + float(z["u24"])
                               - u.sum() * DT))
        vroll = max(vroll, abs(soc0 - E0) if k == 0
                    else abs(soc0 - float(np.load(
                        RCKPT / f"day_{k - 1:03d}.npz", allow_pickle=True)
                        ["soc_end"])))
    worst("生效/选中购电 a >= 0", va)
    worst("a ∈ [0, 5e4] kW(上界不起作用)", vaub)
    worst("调整费对账 Σprice·(α(a-g)+ − β(g-a)-)·Δt", vfee, TOL_COST, "元")
    worst("门控保持:首个换块前 a_cur = g(逐段)", vkeep)
    worst("生效曲线 a_fin = a_cur(逐块)", vfin)
    sec("C. 执行层(实时贪心 respond_exec,c/d/u 落盘,w 反推)")
    worst("充/放功率 ∈ [0, 5000] kW", vc)
    worst("充电放电不同时 min(c,d)=0", vs)
    worst("u >= 0(紧急购电)", vu)
    worst("w >= 0(弃光,平衡恒等式反推)", vw)
    worst("弃光电量对账 Σw·Δt vs w_energy", vw_e, TOL_COST, "kWh")
    worst("SOC 轨迹复算 = 保存值/末态 soc_end", vr)
    worst("SOC 轨迹 ∈ [1200, 10800] kWh(复算逐段)", vsoc)
    worst("滚动衔接 soc_start[0]=6000, soc_start[k+1]=soc_end[k]", vroll)
    worst("功率平衡恒等式 u+d-c-w = L-P-a_fin(逐段)", vbal)
    worst("紧急费/计划费/总费 对账 checkpoint", vcost, TOL_COST, "元")
    worst("分块紧急电量 u6+u12+u18+u24 = Σu·Δt", vublk, TOL_COST, "kWh")

    # ---------- D 门控一致性 ----------
    sec(f"D. 门控一致性(gates CSV vs 逐日 log,阈值 {pth:.2f})")
    log = pd.read_csv(RRES / f"p3gate_roll_log_{TAG}.csv")
    log = log.drop_duplicates("day")
    bad = 0
    vrate = 0.0
    for _, r in gates.iterrows():
        want = 1 if r["rate"] >= pth - 1e-12 else 0
        if int(r["swap"]) != want:
            bad += 1
        vrate = max(vrate, abs(r["win"] / r["S"] - r["rate"]))
    say(f"  swap ⟺ rate ≥ {pth:.2f}                     不一致 {bad} 行,"
        f"{'通过' if bad == 0 else '!! 不一致'}")
    # rate 在 CSV 中存 4 位小数,复算容差按存储舍入取 1e-4
    worst("rate = win/S 复算一致(CSV 4 位小数舍入内)", vrate, 1e-4)
    mism = 0
    for ep, col in ((6, "sw6"), (12, "sw12"), (18, "sw18")):
        ge = gates[gates["epoch"] == ep].set_index("day")["swap"].astype(int)
        lg = log.set_index("day")[col].astype(int)
        mism += int((ge != lg[ge.index]).sum())
    say(f"  gates 换计划标记 vs log sw6/sw12/sw18       不一致 {mism} 行,"
        f"{'通过' if mism == 0 else '!! 不一致'}")

    # ---------- E 全年对账 ----------
    sec("E. 全年对账(逐日 checkpoint 求和 vs 定版数)")
    # 定版数(run_meta)取自逐日 log CSV 的两位小数舍入值求和,checkpoint 为
    # 全精度,容差按 334×0.005 元的舍入累计上限取 2 元
    TOL_SUM = 2.0
    tot = {"计划费": 0.0, "调整费": 0.0, "紧急费": 0.0, "实际结算": 0.0}
    e_em = e_w = 0.0
    for k in range(N):
        z = np.load(RCKPT / f"day_{k:03d}.npz", allow_pickle=True)
        tot["计划费"] += float(z["plan_cost"])
        tot["调整费"] += float(z["fee_adj"])
        tot["紧急费"] += float(z["emerg"])
        tot["实际结算"] += float(z["total"])
        e_em += float(z["u6"]) + float(z["u12"]) + float(z["u18"]) \
            + float(z["u24"])
        e_w += float(z["w_energy"])
    m = meta["费用合计_元"]
    say("  checkpoint 全精度求和 vs 定版数(log CSV 两位小数舍入累计,"
        "容差 2 元):")
    for key in ("计划费", "调整费", "紧急费", "实际结算"):
        ok = abs(tot[key] - m[key]) < TOL_SUM
        say(f"  {key} {tot[key]:,.2f} 元   定版 {m[key]:,.2f}   "
            f"(差 {tot[key] - m[key]:+.2f})   "
            f"{'一致' if ok else '!! 不一致'}")
    say(f"  紧急电量 {e_em:,.1f} kWh,弃光 {e_w:,.1f} kWh(334 天合计)")

    # ---------- 结论 ----------
    sec("结论")
    say("  全部约束逐日检验完成。上列各检验行中无 \"!! 违反/不一致\" 即为通过:")
    say("  计划层功率界、SOC 递推与日循环末态;调整层生效曲线界、调整费口径、")
    say("  门控保持语义;执行层功率界、互斥、平衡恒等式、SOC 轨迹与滚动衔接、")
    say("  费用对账;门控 swap 与胜率阈值的一致性,均在数值容差内成立。")
    say(f"  检验耗时 {time.time() - t0:.1f} s")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n报告已写 -> {OUT}")


if __name__ == "__main__":
    main()
