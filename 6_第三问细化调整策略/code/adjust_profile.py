# -*- coding: utf-8 -*-
"""调整次数与集中窗口统计(本包核心产出之一)。

读六档主滚动产出的门控明细 p3t_gates_{tag}.csv(S=50 P85 定版口径),
统计每种策略(优化窗口 12/6/4/3/2/1h)分别进行了多少次调整、调整集中在
哪些优化窗口:

- results/调整次数分布.csv:每档一行,总擂台次数(调整机会)、换计划次数
  (实际调整)、换率、每日调整次数均值/中位/最大、调整最多前 3 时刻;
- results/调整时刻画像.csv:每档 × 每调整时刻一行,换计划次数、换率、
  胜率中位、擂台平均节省(c_keep - c_swap)、候选曲线最大偏差均值、
  生效曲线上/下调电量合计(相对 0 点计划)。

口径说明:门控擂台在每次调整机会都开(机会次数 = 334 × (24/step - 1)),
"实际调整" = 擂台胜率 ≥ 0.85 通过、选中曲线被替换的次数;生效曲线相对
0 点计划的偏差电量反映调整的实际力度(结算口径,与调整路径无关)。
复现:python code/adjust_profile.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from q3_common import RES                                 # noqa: E402

TAGS = [(12, "12h_g1.00_S50_rt"), (6, "6h_g1.00_S50_rt"),
        (4, "4h_g1.00_S50_rt"), (3, "3h_g1.00_S50_rt"),
        (2, "2h_g1.00_S50_rt"), (1, "1h_g1.00_S50_rt")]
N_DAYS = 334


def main():
    rows, prof = [], []
    for step, tag in TAGS:
        p = RES / f"p3t_gates_{tag}.csv"
        if not p.exists():
            print(f"[skip] {p.name} 不存在")
            continue
        gd = pd.read_csv(p)
        n_opp = N_DAYS * (24 // step - 1)
        n_swap = int(gd["swap"].sum())
        per_day = gd.groupby("day")["swap"].sum()
        top = gd.groupby("t")["swap"].sum().sort_values(ascending=False)
        rows.append({
            "档位_h": step,
            "每日调整机会": 24 // step - 1,
            "擂台次数": len(gd),
            "换计划次数": n_swap,
            "换率": round(n_swap / len(gd), 4),
            "每日调整次数_均值": round(float(per_day.mean()), 2),
            "每日调整次数_中位": float(per_day.median()),
            "每日调整次数_最大": int(per_day.max()),
            "零调整天数": int((per_day == 0).sum()),
            "调整最集中前3时刻": "/".join(f"{t}时({int(v)}次)"
                                          for t, v in top.head(3).items()),
        })
        for t, g in gd.groupby("t"):
            prof.append({
                "档位_h": step, "调整时刻_t": t, "擂台次数": len(g),
                "换计划次数": int(g["swap"].sum()),
                "换率": round(float(g["swap"].mean()), 4),
                "胜率中位": round(float(g["rate"].median()), 4),
                "擂台平均节省_元": round(float(
                    (g["c_keep_mean"] - g["c_swap_mean"]).mean()), 1),
                "候选最大偏差均值_kW": round(float(g["dev_new_max"].mean()), 1),
                "生效上调电量_万kWh": round(float(g["up_eff_kwh"].sum()) / 1e4, 2),
                "生效下调电量_万kWh": round(float(g["dn_eff_kwh"].sum()) / 1e4, 2),
            })
    d1 = pd.DataFrame(rows)
    d2 = pd.DataFrame(prof)
    d1.to_csv(RES / "调整次数分布.csv", index=False, encoding="utf-8-sig")
    d2.to_csv(RES / "调整时刻画像.csv", index=False, encoding="utf-8-sig")
    print(d1.to_string(index=False))
    print()
    for step in sorted(d2["档位_h"].unique(), reverse=True):
        g = d2[d2["档位_h"] == step].sort_values("换计划次数", ascending=False)
        tops = "  ".join(f"{int(r.调整时刻_t):2d}时 {int(r.换计划次数):3d}次"
                         f"({r.换率:.0%})"
                         for r in g.head(5).itertuples())
        print(f"{step:2d}h 换计划集中: {tops}")


if __name__ == "__main__":
    main()
