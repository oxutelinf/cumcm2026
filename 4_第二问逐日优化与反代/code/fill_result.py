# -*- coding: utf-8 -*-
"""按附件5模板填写 2 个 result 交付件(纯填表,不重跑任何优化)。

  result2.xlsx      主方案(无30h): sp 计划 + 重调度执行(sp_resched_curves.npz),
                    重填后回存 附件/附件5/result2.xlsx 保持交付镜像一致
  result2_30h.xlsx  优化模型(有30h): rp_hybrid 计划 + 重调度执行(c_op/d_op/u),
                    仅存条目目录作对照,不进附件5

列约定(与国赛2 交付件一致):计划购电量 sheet 第 r 行对应第 k 天,
t=1..143 填列 t+1,区间 0(循环)填列 145,列 146 = 全天购电量(kWh),
列 147 = 全天购电费(元,列内 kWh 与电价内积)。充放电量 sheet 6 时段/日,
00:00 储电量在 0-4 时行,24:00 储电量在 4-8 时行。紧急购电量 sheet 填
连续 u>0 区段("H:MM-H:MM" + kWh)。
复现:python code/fill_result.py
"""
import shutil
import sys
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import sp_common as sc  # noqa: E402

DT, NT, KAPPA = sc.DT, sc.NT, sc.KAPPA
ATT = ROOT.parent / "附件" / "附件5"   # 模板即顶层交付目录,主方案重填后回存
SPCK = sc.CKPT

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


def fill_curve(ws, dates, curve, fee, price_mat):
    """计划购电量:144 段 kWh + 汇总列,逐行校验模板日期。"""
    curve_kwh = np.round(curve * DT, 2)
    for k, ds in enumerate(dates):
        r = 2 + k
        td = ws.cell(row=r, column=1).value
        td = td.strftime("%Y-%m-%d") if hasattr(td, "strftime") else str(td)
        assert td == ds, f"模板行 {r} 日期 {td} != {ds}"
        for t in range(1, NT):
            ws.cell(row=r, column=1 + t, value=float(curve_kwh[k, t]))
        ws.cell(row=r, column=145, value=float(curve_kwh[k, 0]))
        ws.cell(row=r, column=146, value=float(curve_kwh[k].sum()))
        ws.cell(row=r, column=147, value=float(np.dot(curve_kwh[k],
                                                      price_mat[k])))
    return curve_kwh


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


def report(name, fee_plan, fee_adj, fee_emerg, ref):
    tot = fee_plan.sum() + fee_adj.sum() + fee_emerg.sum()
    print(f"{name}: 计划 {fee_plan.sum()/1e4:.2f} 万, 调整 {fee_adj.sum()/1e4:+.2f} 万, "
          f"紧急 {fee_emerg.sum()/1e4:.2f} 万, 合计 {tot/1e4:.2f} 万 "
          f"(对照 {ref/1e4:.2f} 万, 差 {abs(tot-ref):.0f} 元)")
    assert abs(tot - ref) < 2.0, f"{name} 合计与结算对照不符"


if __name__ == "__main__":
    import openpyxl
    price = sc.load_price()
    price_mat = np.tile(price, (334, 1))

    # ---------- 优化模型(有30h) ----------
    if not all((SPCK / "rp_hybrid" / f"day_{k:03d}.npz").exists()
               for k in (0, 333)):
        print("  [跳过] rp_hybrid checkpoint 不在包内, "
              "result2_30h.xlsx 请在完整仓库内补算")
    else:
        z = [np.load(SPCK / "rp_hybrid" / f"day_{k:03d}.npz",
                     allow_pickle=True) for k in range(334)]
        dates = [str(zz["date"]) for zz in z]
        g = np.array([zz["g"] for zz in z])
        c = np.array([zz["c_op"] for zz in z])
        d = np.array([zz["d_op"] for zz in z])
        u = np.array([zz["u"] for zz in z])
        s0 = np.array([float(zz["soc0"]) for zz in z])
        s1 = np.array([float(zz["s_end_op"]) for zz in z])
        fee_plan = np.array([float(zz["plan_cost"]) for zz in z])
        fee_emerg = DT * KAPPA * (u * price_mat).sum(axis=1)
        ref = pd.read_csv(sc.DATA / "hybrid_daily.csv")
        report("result2_30h.xlsx(优化模型)", fee_plan, np.zeros(334),
               fee_emerg, float(ref["total"].sum()))
        wb = openpyxl.load_workbook(ATT / "result2.xlsx")
        fill_curve(wb["计划购电量"], dates, g, fee_plan, price_mat)
        fill_storage(wb, dates, c, d, s0, s1)
        nseg = fill_emergency(wb, dates, u)
        wb.save(ROOT / "result2_30h.xlsx")
        print(f"  已存 result2_30h.xlsx, 紧急段数 min/med/max = "
              f"{nseg.min()}/{int(np.median(nseg))}/{nseg.max()}")

    # ---------- 主方案(无30h) ----------
    zv = np.load(sc.DATA / "sp_resched_curves.npz", allow_pickle=True)
    dates_v = [str(x) for x in zv["date"]]
    g = np.array(zv["g"], float)
    c = np.array(zv["c"], float)
    d = np.array(zv["d"], float)
    u = np.array(zv["u"], float)
    s0 = np.array(zv["soc_start"], float)
    s1 = np.array(zv["soc_end"], float)
    fee_plan = DT * (g * price_mat).sum(axis=1)
    fee_emerg = DT * KAPPA * (u * price_mat).sum(axis=1)
    ref = pd.read_csv(sc.DATA / "sp_resched_daily.csv")
    report("result2.xlsx(主方案)", fee_plan, np.zeros(334), fee_emerg,
           float(ref["total"].sum()))
    wb = openpyxl.load_workbook(ATT / "result2.xlsx")
    fill_curve(wb["计划购电量"], dates_v, g, fee_plan, price_mat)
    fill_storage(wb, dates_v, c, d, s0, s1)
    nseg = fill_emergency(wb, dates_v, u)
    wb.save(ROOT / "result2.xlsx")
    # 附件5 交付镜像同步:复制文件而非二次保存,保证与条目内逐字节一致
    shutil.copyfile(ROOT / "result2.xlsx", ATT / "result2.xlsx")
    print(f"  已存 result2.xlsx(含附件5 镜像), 紧急段数 min/med/max = "
          f"{nseg.min()}/{int(np.median(nseg))}/{nseg.max()}")
