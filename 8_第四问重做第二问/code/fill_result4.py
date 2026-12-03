# -*- coding: utf-8 -*-
"""按附件5模板填写 result4-2.xlsx(纯填表,不重跑任何优化)。

数据源:data/sp_resched_curves.npz(版本一 sp 计划 + 重调度执行曲线)。
列约定与国赛2/q2 交付件一致:计划购电量 sheet 第 r=2+k 行对应第 k 天,
t=1..143 填列 t+1,区间 0(循环)填列 145,列 146 = 全天购电量(kWh),
列 147 = 全天购电费(元)。波动电价口径(问题4):购电费按附件4 实际
电价逐段结算,列 147 = Σ_t kWh_t × 实际电价_t;紧急购电量 sheet 填连续
u>0 区段("H:MM-H:MM" + kWh,5 倍电价结算)。
复现:python code/fill_result4.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import q4_common as qc  # noqa: E402

DT, NT, KAPPA = qc.DT, qc.NT, qc.KAPPA
ATT = qc.ATT / "附件5"
OUT = ROOT / "result4-2.xlsx"

BANDS = [(0, 24), (24, 48), (48, 72), (72, 96), (96, 120), (120, 144)]
BAND_NAMES = ["0:00-4:00", "4:00-8:00", "8:00-12:00", "12:00-16:00",
              "16:00-20:00", "20:00-24:00"]


def hhmm(m):
    m = int(round(m)) % 1440
    return f"{m // 60}:{m % 60:02d}"


def segments(row, tol=1e-9):
    mask = row > tol
    segs, t = [], 0
    while t < NT:
        if mask[t]:
            t0 = t
            while t < NT and mask[t]:
                t += 1
            segs.append((t0, t))
        else:
            t += 1
    return segs


def actual_price_mat(dates):
    """附件4 实际电价按日期对齐 -> (334,144),波动电价结算价。"""
    pdates, Pact = qc.load_price_actual()
    ppos = {d: i for i, d in enumerate(pdates)}
    assert all(d in ppos for d in dates), "交付日期超出附件4 覆盖"
    return Pact[[ppos[d] for d in dates]]


def fill_curve(ws, dates, curve, price_mat):
    """计划购电量:144 段 kWh + 汇总列,逐行校验模板日期。"""
    curve_kwh = np.round(curve * DT, 2)
    fee = np.zeros(len(dates))
    for k, ds in enumerate(dates):
        r = 2 + k
        td = ws.cell(row=r, column=1).value
        td = td.strftime("%Y-%m-%d") if hasattr(td, "strftime") else str(td)
        assert td == ds, f"模板行 {r} 日期 {td} != {ds}"
        for t in range(1, NT):
            ws.cell(row=r, column=1 + t, value=float(curve_kwh[k, t]))
        ws.cell(row=r, column=145, value=float(curve_kwh[k, 0]))
        ws.cell(row=r, column=146, value=float(curve_kwh[k].sum()))
        fee[k] = float(np.dot(curve_kwh[k], price_mat[k]))
        ws.cell(row=r, column=147, value=fee[k])
    return curve_kwh, fee


def fill_storage(wb, dates, c, d, s0, s1):
    ws = wb["充放电量"]
    ws.delete_rows(2, ws.max_row)
    ch, dis = np.round(c * DT, 2), np.round(d * DT, 2)
    r = 2
    for k, ds in enumerate(dates):
        d0 = pd.Timestamp(ds)
        for b, ((aa, bb), nm) in enumerate(zip(BANDS, BAND_NAMES)):
            ws.cell(row=r, column=1, value=d0 if b == 0 else None)
            ws.cell(row=r, column=2, value=nm)
            ws.cell(row=r, column=3, value=float(ch[k, aa:bb].sum()))
            ws.cell(row=r, column=4, value=float(dis[k, aa:bb].sum()))
            if b == 0:
                ws.cell(row=r, column=5, value="0:00")
                ws.cell(row=r, column=6, value=round(float(s0[k]), 2))
            if b == 1:
                ws.cell(row=r, column=5, value="24:00")
                ws.cell(row=r, column=6, value=round(float(s1[k]), 2))
            r += 1


def fill_emergency(wb, dates, u):
    ws = wb["紧急购电量"]
    ws.delete_rows(2, ws.max_row)
    r = 2
    nseg = []
    for k, ds in enumerate(dates):
        segs = segments(u[k])
        nseg.append(len(segs))
        if not segs:
            continue
        d0 = pd.Timestamp(ds)
        for j, (t0, t1) in enumerate(segs):
            ws.cell(row=r, column=1, value=d0 if j == 0 else None)
            ws.cell(row=r, column=2,
                    value=f"{hhmm(t0 * 10)}-{hhmm(t1 * 10)}")
            ws.cell(row=r, column=3,
                    value=round(float(u[k, t0:t1].sum() * DT), 2))
            r += 1
    return np.array(nseg)


def main():
    import openpyxl

    zv = np.load(qc.DATA / "sp_resched_curves.npz", allow_pickle=True)
    dates = [str(x) for x in zv["date"]]
    g = np.array(zv["g"], float)
    c = np.array(zv["c"], float)
    d = np.array(zv["d"], float)
    u = np.array(zv["u"], float)
    s0 = np.array(zv["soc_start"], float)
    s1 = np.array(zv["soc_end"], float)

    price_mat = actual_price_mat(dates)
    fee_emerg = DT * KAPPA * (u * price_mat).sum(axis=1)
    ref = pd.read_csv(qc.DATA / "sp_resched_daily.csv")

    wb = openpyxl.load_workbook(ATT / "result4-2.xlsx")
    kwh, fee_plan = fill_curve(wb["计划购电量"], dates, g, price_mat)
    fill_storage(wb, dates, c, d, s0, s1)
    nseg = fill_emergency(wb, dates, u)

    # 填表自检:合计与结算层对照(电量与电价四舍五入误差 <2 元)
    tot = fee_plan.sum() + fee_emerg.sum()
    print(f"result4-2.xlsx: 计划 {fee_plan.sum()/1e4:.2f} 万, "
          f"紧急 {fee_emerg.sum()/1e4:.2f} 万, 合计 {tot/1e4:.2f} 万 "
          f"(结算对照 {ref['total'].sum()/1e4:.2f} 万, "
          f"差 {abs(tot - ref['total'].sum()):.1f} 元)")
    assert abs(tot - float(ref["total"].sum())) < 2.0, "合计与结算不符"
    assert abs(float(kwh.sum()) - float((g * DT).sum())) < 0.005 * kwh.size, \
        "购电量总量超出舍入界"

    wb.save(OUT)
    print(f"  已存 {OUT}, 紧急段数 min/med/max = "
          f"{nseg.min()}/{int(np.median(nseg))}/{nseg.max()}")


if __name__ == "__main__":
    main()
