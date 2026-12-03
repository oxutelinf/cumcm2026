# -*- coding: utf-8 -*-
"""六档对照表:base 无调整层 + 12/6/4/3/2/1h 六档全年结算与门控汇总。

读 run_meta_{tag}.json(主滚动 summarize 产出)汇总为一张表:
费用四件套、弃光/紧急/生效上下调电量、擂台与换计划次数、换率、耗时,
并给出相对 base 的节省列。产出 results/六档对照表.csv。
复现:python code/compare_runs.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from q3_common import RES                                 # noqa: E402

ORDER = [("base", "base 无调整层"), (12, "12h"), (6, "6h 现行协议"),
         (4, "4h"), (3, "3h"), (2, "2h"), (1, "1h")]
WAN = 1e4


def main():
    rows = []
    base_total = None
    for key, label in ORDER:
        tag = "base_rt" if key == "base" else f"{key}h_g1.00_S50_rt"
        p = RES / f"run_meta_{tag}.json"
        if not p.exists():
            print(f"[skip] {p.name} 不存在")
            continue
        m = json.loads(p.read_text(encoding="utf-8"))
        fee = m["费用合计_元"]
        elec = m.get("电量合计", {})
        gt = m.get("门控统计", {})
        row = {"方案": label,
               "计划费_万": round(fee["计划费"] / WAN, 2),
               "调整费_万": round(fee["调整费"] / WAN, 2),
               "紧急费_万": round(fee["紧急费"] / WAN, 2),
               "实际结算_万": round(fee["实际结算"] / WAN, 2),
               "弃光_万kWh": round(elec.get("弃光电量_kWh", 0) / WAN, 1),
               "紧急购电_万kWh": round(elec.get("紧急购电量_kWh", 0) / WAN, 2),
               "生效上调_万kWh": round(elec.get("生效上调电量_kWh", 0) / WAN, 2),
               "生效下调_万kWh": round(elec.get("生效下调电量_kWh", 0) / WAN, 2),
               "擂台次数": gt.get("擂台次数", 0),
               "换计划次数": gt.get("换计划次数", 0),
               "换率": gt.get("换计划比例", 0.0),
               "单日耗时_s": m.get("solve_s", {}).get("中位", 0.0),
               "总耗时_s": m.get("total_s", 0.0)}
        if key == "base":
            base_total = fee["实际结算"]
        row["较base节省_万"] = round((base_total - fee["实际结算"]) / WAN, 2) \
            if base_total else 0.0
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "六档对照表.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
