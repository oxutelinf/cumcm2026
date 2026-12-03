# -*- coding: utf-8 -*-
"""对照表:多个滚动 run 的年度费用对比(统一附件4 实际价结算口径)。

读 results/p43_roll_log_{tag}.csv 逐日结算,汇总 计划费/调整费/紧急费/合计、
紧急电量、弃光电量、门控行为,输出 results/对照表.csv。行序即写入序,
主结果行放最前。注意:本表口径与 Q3 定版 1347.10 万(附件1 结算)不可直接比。

用法:python code/compare_runs.py tag1 tag2 ...
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q43_common as q                                        # noqa: E402

ROWS = [
    # (tag, 行名)
    ("joint_sp_joint_base_rt", "base 无调整层"),
    ("joint_sp_joint_g1.00_S300_rt", "主结果 S=300 P85 联合"),
    ("indep_sp_indep_g1.00_S300_rt", "indep 消融(相依归零)"),
    ("joint_sp_g1.00_S300_rt", "旧 sp 计划对照(价格感知增量)"),
]


def summarize_tag(tag):
    f = q.RES / f"p43_roll_log_{tag}.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f).drop_duplicates("day")
    row = {
        "tag": tag, "天数": int(len(df)),
        "计划费_万": round(df["plan_cost"].sum() / 1e4, 2),
        "调整费_万": round(df["fee_adj"].sum() / 1e4, 2),
        "紧急费_万": round(df["emerg"].sum() / 1e4, 2),
        "总费用_万": round(df["total"].sum() / 1e4, 2),
        "紧急电量_万kWh": round(df[[c for c in ["u6", "u12", "u18", "u24"]
                                    if c in df.columns]].sum().sum() / 1e4, 2),
        "弃光电量_万kWh": round(df["w_energy"].sum() / 1e4, 2),
    }
    gp = q.RES / f"p43_gates_{tag}.csv"
    if gp.exists():
        gd = pd.read_csv(gp).drop_duplicates(["day", "epoch"])
        row["擂台_换计划"] = f"{int(gd['swap'].sum())}/{len(gd)}"
    return row


def main():
    tags = sys.argv[1:] or [t for t, _ in ROWS]
    rows = []
    for t in tags:
        r = summarize_tag(t)
        if r is None:
            print(f"[跳过] 无 log: {t}")
            continue
        rows.append(r)
    if not rows:
        print("无可用 run")
        return
    out = pd.DataFrame(rows)
    out.to_csv(q.RES / "对照表.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))
    if len(rows) >= 2:
        main_row = rows[1] if len(rows) > 1 else rows[0]
        base_row = rows[0]
        d = round(base_row["总费用_万"] - main_row["总费用_万"], 2)
        print(f"\n主结果相对 base 节省: {d} 万(附件4 结算口径)")


if __name__ == "__main__":
    main()
