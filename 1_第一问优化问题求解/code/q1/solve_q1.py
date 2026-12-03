# -*- coding: utf-8 -*-
"""问题 1：确定性 LP（计划购电 + 储能充放调度）

口径（写入论文假设）：
1. 时段 t=1..144 对应附件 1 第 t 行（标签 0:10..0:00+1，段末标记），物理区间 ((t-1)*10min, t*10min]。
2. 充放电效率 90% 双向计：SOC 递推 s_t = s_{t-1} + 0.9*c_t*DT - (d_t/0.9)*DT。
3. SOC(0:00)=SOC(24:00)=6000 kWh（日循环稳态），运行区间 [1200, 10800]。
4. 平衡式取等 + 弃光松弛：g_t + P_t + d_t = L_t + c_t + w_t，w_t>=0（无售电收入）。
5. 充/放电功率上限 5000 kW（c_t、d_t 为功率变量，单位 kW）。
6. result1 计划购电量表行 (A,B] 填附件 1 标签为 B 的段；末行 (0:00+1,0:10+1] 循环等同 (0:00,0:10]。

产出：results/{result1.xlsx, q1_summary.json, q1_dispatch.csv}
复现：python PKG/code/q1/solve_q1.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path
import json
import csv

import numpy as np
import openpyxl
from scipy.optimize import linprog

SEED = 42
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parents[2]   # PKG/
ATT1 = ROOT / "data" / "附件1.xlsx"
TPL = ROOT / "data" / "附件5" / "result1.xlsx"
OUTDIR = ROOT / "results"
OUTDIR.mkdir(parents=True, exist_ok=True)

T = 144
DT = 1.0 / 6.0          # h，单段时长
ETA = 0.9               # 充放电效率
SOC0 = 6000.0           # kWh
SOC_MIN, SOC_MAX = 1200.0, 10800.0
P_MAX = 5000.0          # kW，最大充放电功率

# ---------- 数据 ----------
wb = openpyxl.load_workbook(ATT1, data_only=True)
ws = wb.active
rows = list(ws.iter_rows(min_row=2, values_only=True))
assert len(rows) == T, f"附件1 数据行数 {len(rows)} != 144"
price = np.array([r[1] for r in rows], dtype=float)   # 元/kWh
load = np.array([r[2] for r in rows], dtype=float)    # kW
pv = np.array([r[3] for r in rows], dtype=float)      # kW

# ---------- LP ----------
# 变量 x = [g(144), c(144), d(144), w(144), s(144)]，c/d/w 单位 kW，s 单位 kWh
NC, ND, NW, NS = T, 2 * T, 3 * T, 4 * T
n = 5 * T
c_obj = np.zeros(n)
c_obj[:T] = price * DT  # min sum p_t * g_t * DT

# 平衡：g + P + d - c - w = L
A1 = np.zeros((T, n))
b1 = load - pv
for t in range(T):
    A1[t, t] = 1.0
    A1[t, NC + t] = -1.0
    A1[t, ND + t] = 1.0
    A1[t, NW + t] = -1.0

# SOC：s_t - s_{t-1} - 0.9*DT*c_t + (DT/0.9)*d_t = 0，s_0 = 6000 并入右端
A2 = np.zeros((T, n))
b2 = np.zeros(T)
for t in range(T):
    A2[t, NS + t] = 1.0
    if t > 0:
        A2[t, NS + t - 1] = -1.0
    else:
        b2[t] = SOC0
    A2[t, NC + t] = -ETA * DT
    A2[t, ND + t] = DT / ETA

A_eq = np.vstack([A1, A2])
b_eq = np.concatenate([b1, b2])

bounds = []
bounds += [(0, None)] * T            # g 购电功率
bounds += [(0, P_MAX)] * T           # c 充电功率，上限 5000 kW
bounds += [(0, P_MAX)] * T           # d 放电功率，上限 5000 kW
bounds += [(0, None)] * T            # w 弃光
bounds += [(SOC_MIN, SOC_MAX)] * T   # s
bounds[NS + T - 1] = (SOC0, SOC0)    # s_144 = 6000

res = linprog(c_obj, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
assert res.status == 0, res.message
print(res.message)

g = res.x[:T]
c = res.x[NC:ND]
d = res.x[ND:NW]
w = res.x[NW:NS]
s = res.x[NS:]

# ---------- 校验 ----------
bal_viol = np.abs(g + pv + d - c - w - load).max()
chk = {
    "求解状态": res.message,
    "目标购电费_元": res.fun,
    "平衡式最大偏差": float(bal_viol),
    "SOC_min": float(s.min()),
    "SOC_max": float(s.max()),
    "SOC_end": float(s[-1]),
    "同时充放段数": int(np.sum((c > 1e-6) & (d > 1e-6))),
    "充电功率峰值_kW": float(c.max()),
    "放电功率峰值_kW": float(d.max()),
    "总购电量_kWh": float(g.sum() * DT),
    "总充电量_kWh": float(c.sum() * DT),
    "总放电量_kWh": float(d.sum() * DT),
    "总弃光电量_kWh": float(w.sum() * DT),
}
g_base = np.maximum(load - pv, 0.0)   # 无储能基线：净负荷直购，光伏盈余弃光
chk["无储能基线购电费_元"] = float((price * g_base * DT).sum())
chk["储能节约_元"] = chk["无储能基线购电费_元"] - chk["目标购电费_元"]
chk["储能节约占比"] = chk["储能节约_元"] / chk["无储能基线购电费_元"]
for k, v in chk.items():
    print(f"{k}: {v}")

# ---------- 数值口径：先用 2 位小数圆整，再算总量，保证表内自洽 ----------
g_r = np.round(g, 2)
c_r = np.round(c, 2)
d_r = np.round(d, 2)

# 表 1：6 个指定时段（物理区间 [H:00, H:10) = 附件 1 标签 H:10 的行，0-based 索引 = H*6）
spec_slots = [f"{h:02d}:00-{h:02d}:10" for h in (10, 12, 14, 16, 18, 20)]
spec_idx = [h * 6 for h in (10, 12, 14, 16, 18, 20)]
total_buy = float(g_r.sum() * DT)
total_cost = float((price * g_r * DT).sum())
print("\n表1 指定时段购电量(kWh)：")
for lab, i in zip(spec_slots, spec_idx):
    print(f"  {lab}: {g_r[i] * DT:.2f}")
print(f"  全天购电量: {total_buy:.2f} kWh, 全天购电费: {total_cost:.2f} 元")

# 表 2：6 个 4 小时段充放电量 + 0:00/24:00 储电量
blocks = ["0:00-4:00", "4:00-8:00", "8:00-12:00", "12:00-16:00", "16:00-20:00", "20:00-24:00"]
block_rows = []
print("\n表2 分段充放电量(kWh)：")
for bi, lab in enumerate(blocks):
    sl = slice(bi * 24, (bi + 1) * 24)
    ch, dis = float(c_r[sl].sum() * DT), float(d_r[sl].sum() * DT)
    block_rows.append((lab, ch, dis))
    print(f"  {lab}: 充 {ch:.2f} / 放 {dis:.2f}")
print(f"  0:00 储电量 {SOC0:.2f} / 24:00 储电量 {float(s[-1]):.2f}")

# ---------- 写 result1.xlsx ----------
wb_out = openpyxl.load_workbook(TPL)
ws1 = wb_out["计划购电量"]
# 模板行 i（标签段 (i*10+10min, (i+1)*10min]）填附件 1 第 i+1 段的 g；末行循环填第 1 段
for i in range(T):
    src = i + 1 if i < T - 1 else 0
    ws1.cell(row=2 + i, column=2, value=round(float(g_r[src] * DT), 2))

ws2 = wb_out["充放电量"]
for bi, (lab, ch, dis) in enumerate(block_rows):
    ws2.cell(row=2 + bi, column=2, value=round(ch, 2))
    ws2.cell(row=2 + bi, column=3, value=round(dis, 2))
ws2.cell(row=2, column=5, value=SOC0)
ws2.cell(row=3, column=5, value=round(float(s[-1]), 2))

out_xlsx = OUTDIR / "result1.xlsx"
wb_out.save(out_xlsx)
print(f"\n已写出 {out_xlsx}")

# ---------- 中间数值落盘（论文引用 + 作图） ----------
with open(OUTDIR / "q1_dispatch.csv", "w", newline="", encoding="utf-8") as f:
    wcsv = csv.writer(f)
    wcsv.writerow(["t", "label_end", "price", "load_kW", "pv_kW",
                   "buy_kW", "charge_kW", "discharge_kW", "curtail_kW", "SOC_kWh"])
    for t in range(T):
        v = rows[t][0]
        lab = v.strftime("%H:%M") if hasattr(v, "strftime") else str(v)
        wcsv.writerow([t + 1, lab, price[t], load[t], pv[t],
                       round(float(g[t]), 4), round(float(c[t]), 4),
                       round(float(d[t]), 4), round(float(w[t]), 4),
                       round(float(s[t]), 4)])

summary = {
    "口径": {
        "效率": "双向 90%：充进 ×0.9，放出 ÷0.9",
        "SOC循环": "0:00 与 24:00 均为 6000 kWh",
        "弃光": "平衡式取等 + 弃光松弛，无售电收入",
        "功率上限": "充/放电功率 5000 kW",
        "填表对齐": "计划购电量表行 (A,B] 填附件1 标签 B 的段，末行循环等同 (0:00,0:10]",
    },
    "校验": chk,
    "表1": {lab: round(float(g_r[i] * DT), 2) for lab, i in zip(spec_slots, spec_idx)}
    | {"全天购电量_kWh": round(total_buy, 2), "全天购电费_元": round(total_cost, 2)},
    "表2": {lab: {"充": round(ch, 2), "放": round(dis, 2)} for lab, ch, dis in block_rows}
    | {"0:00储电量": SOC0, "24:00储电量": round(float(s[-1]), 2)},
}
with open(OUTDIR / "q1_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(f"已写出 {OUTDIR / 'q1_summary.json'} 与 q1_dispatch.csv")
