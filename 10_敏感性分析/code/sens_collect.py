# -*- coding: utf-8 -*-
"""敏感性结果汇总与定版校验。

--check-only  仅校验:E0=6000 三对象逐位对照 q2_先选型 定版数值
              (v1 计划层逐日对照 结果/checkpoint/sp 的未舍入 plan_cost,
               结算与全年合计对照 README 速览表,容差 1 元);
默认        合并 results/{v1,oracle,v2}/e0_*.json -> results/sens_summary.csv,
              并派生不确定性代价列。缺某对象列时留空不报错(分批跑)。
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
Q2 = PKG.parent / "q2_先选型"
RES = PKG / "results"

# 定版基准(README 速览表,元;oracle 日志逐行舍入与 12,245,046.92 差 2 分)
BASE = {
    "v1_saa_obj": 14_308_609.28,
    "v1_plan": 13_379_595.15,
    "v1_emerg": 272_550.41,
    "v1_total": 13_652_145.56,
    "v1_u": 69_916,
    "v1_w": 2_871_062,
    "ora_obj": 12_245_046.92,
    "v2_saa_obj": 14_194_162.83,
    "v2_plan": 13_262_785.83,
    "v2_emerg": 294_430.79,
    "v2_total": 13_557_216.62,
    "v2_u": 80_290,
    "v2_w": 2_601_047,
}
TOL = 1.0      # 元,合计容差(逐行舍入累计 < 0.1 元,取 1 元裕度)
TOL_UW = 2.0   # kWh,电量容差


def check_baseline():
    """E0=6000 三对象对照定版:逐日 plan_cost 对 checkpoint(1e-6),合计对 README(1 元)。"""
    ok = True

    def ck(name, got, want, tol):
        nonlocal ok
        d = abs(got - want)
        flag = "✓" if d <= tol else "✗"
        if d > tol:
            ok = False
        print(f"  {flag} {name}: {got:,.2f} vs 定版 {want:,.2f} (差 {d:.4f})")

    print("== E0=6000 定版校验 ==")
    # v1 逐日计划费对未舍入 checkpoint
    z = np.load(RES / "v1" / "e0_6000_curves.npz", allow_pickle=True)
    dmax = 0.0
    for i in range(len(z["date"])):
        ckpt = np.load(Q2 / "结果" / "checkpoint" / "sp" / f"day_{i:03d}.npz",
                       allow_pickle=True)
        dmax = max(dmax, abs(float(z["plan_cost"][i]) - float(ckpt["plan_cost"])))
    print(f"  {'✓' if dmax < 1e-6 else '✗'} v1 逐日计划费 vs checkpoint/sp: "
          f"最大差 {dmax:.2e} 元")
    ok = ok and dmax < 1e-6
    j = json.load(open(RES / "v1" / "e0_6000.json", encoding="utf-8"))
    ck("v1 SAA 目标值", j["saa_obj"], BASE["v1_saa_obj"], TOL)
    ck("v1 计划购电费", j["plan_cost"], BASE["v1_plan"], TOL)
    ck("v1 紧急购电费", j["emerg_cost"], BASE["v1_emerg"], TOL)
    ck("v1 总费用", j["total"], BASE["v1_total"], TOL)
    ck("v1 紧急电量", j["u_kwh"], BASE["v1_u"], TOL_UW)
    ck("v1 弃光电量", j["w_kwh"], BASE["v1_w"], TOL_UW)

    if (RES / "oracle" / "e0_6000.json").exists():
        j = json.load(open(RES / "oracle" / "e0_6000.json", encoding="utf-8"))
        ck("oracle 下界", j["saa_obj"], BASE["ora_obj"], TOL)
    if (RES / "v2" / "e0_6000.json").exists():
        j = json.load(open(RES / "v2" / "e0_6000.json", encoding="utf-8"))
        ck("v2 SAA 目标值", j["saa_obj"], BASE["v2_saa_obj"], TOL)
        ck("v2 计划购电费", j["plan_cost"], BASE["v2_plan"], TOL)
        ck("v2 紧急购电费", j["emerg_cost"], BASE["v2_emerg"], TOL)
        ck("v2 总费用", j["total"], BASE["v2_total"], TOL)
        ck("v2 紧急电量", j["u_kwh"], BASE["v2_u"], TOL_UW)
        ck("v2 弃光电量", j["w_kwh"], BASE["v2_w"], TOL_UW)

    print("校验" + ("通过 ✓" if ok else "未通过 ✗"))
    return ok


def collect():
    rows = []
    for part in ["v1", "oracle", "v2"]:
        d = RES / part
        if not d.exists():
            continue
        for f in sorted(d.glob("e0_*.json")):
            if "_curves" in f.name:
                continue
            rows.append(json.load(open(f, encoding="utf-8")))
    if not rows:
        print("无结果文件")
        return
    df = pd.DataFrame(rows)
    # 宽表:E0 一行,v1/oracle/v2 各一组列
    wide = None
    for part, prefix in [("v1", "v1"), ("oracle", "ora"), ("v2", "v2")]:
        sub = df[df["part"] == part].set_index("e0")
        if sub.empty:
            continue
        sub = sub.add_prefix(f"{prefix}_")
        wide = sub if wide is None else wide.join(sub, how="outer")
    wide = wide.reset_index().rename(columns={"index": "e0"}).sort_values("e0")
    if "ora_saa_obj" in wide:
        wide = wide.rename(columns={"ora_saa_obj": "ora_obj"})
    if "v1_total" in wide and "ora_obj" in wide:
        wide["v1_gap_ora"] = wide["v1_total"] - wide["ora_obj"]
        wide["v1_gap_ora_pct"] = wide["v1_gap_ora"] / wide["ora_obj"] * 100
    if "v1_plan_cost" in wide and "ora_obj" in wide:
        wide["v1_plangap_ora"] = wide["v1_plan_cost"] - wide["ora_obj"]
        wide["v1_plangap_ora_pct"] = wide["v1_plangap_ora"] / wide["ora_obj"] * 100
    if "v1_total" in wide and "v2_total" in wide:
        wide["v2_gain"] = wide["v1_total"] - wide["v2_total"]
    out = RES / "sens_summary.csv"
    wide.to_csv(out, index=False, encoding="utf-8-sig")
    cols = [c for c in ["e0", "v1_saa_obj", "v1_total", "v1_emerg_cost",
                        "v1_u_kwh", "v1_w_kwh", "ora_obj", "v1_gap_ora",
                        "v1_gap_ora_pct", "v2_total", "v2_gain"]
            if c in wide]
    print(f"写出 {out}({len(wide)} 行)")
    with pd.option_context("display.float_format", "{:,.2f}".format,
                           "display.width", 200):
        print(wide[cols].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    if args.check_only:
        sys.exit(0 if check_baseline() else 1)
    collect()
