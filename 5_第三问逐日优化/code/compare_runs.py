# -*- coding: utf-8 -*-
"""汇总本包各滚动 run_meta 为费用对照表(results/对照表.csv)。

行 = 本包已跑方案(run_meta_*.json 全量扫描),附 q3 定版参照行(数字抄自
q3/README.md,标注"参照");列 = 方案、S、门控阈值、计划/调整/紧急/实际结算
(万元)、换计划比例、总耗时。
复现:python code/compare_runs.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"

REF = [  # q3 定版参照(万,抄 q3/README.md;V2/V3 均 S=300、逐日选型、无门控)
    {"方案": "参照: q3定版V2(逐日选型,无门控)", "S": 300, "p_thres": None,
     "计划费_万": 1337.23, "调整费_万": -1.28, "紧急费_万": 11.92,
     "实际结算_万": 1347.87, "换计划比例": None, "总耗时_s": None},
]


def main():
    rows = list(REF)
    for p in sorted(RES.glob("run_meta_*.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        f = m.get("费用合计_元", {})
        if not f:
            continue
        gs = m.get("门控统计", {})
        rows.append({
            "方案": f"本包: {m['tag']}"
                    + ("(先选型+门控)" if not m.get("noadjust") else "(无调整层)"),
            "S": m.get("S"), "p_thres": m.get("p_thres"),
            "计划费_万": round(f["计划费"] / 1e4, 2),
            "调整费_万": round(f["调整费"] / 1e4, 2),
            "紧急费_万": round(f["紧急费"] / 1e4, 2),
            "实际结算_万": round(f["实际结算"] / 1e4, 2),
            "换计划比例": gs.get("换计划比例"),
            "总耗时_s": m.get("total_s"),
        })
    df = pd.DataFrame(rows)
    out = RES / "对照表.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))
    print(f"\n落盘 {out}")


if __name__ == "__main__":
    main()
