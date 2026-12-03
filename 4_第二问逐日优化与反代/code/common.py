# -*- coding: utf-8 -*-
"""问题 2 公共内核（v2）：数据加载 + LP 计划层 + 运行层重调度结算
（自 q2 交接包原样移植,算法与口径零改动;包根自动解析到本包 data/）

v2 口径（用户 2026-09-11 下午定管线、当晚定结算）：
1. 时段 t=0..143 对应物理区间 [10t, 10(t+1)) 分钟，附件 1/2 的标签为段末时刻，
   价格取附件 1，全年每日相同（题面：每天电价相同）。
2. 双边 90% 效率：s_t = s_{t-1} + 0.9*c_t*DT - (d_t/0.9)*DT，c/d 为功率变量 kW。
3. SOC 运行区间 [1200, 10800] kWh，充放功率上限 5000 kW。
4. 计划层 LP：min sum p*g*DT（30h 窗口含尾段），平衡取等 + 弃光松弛 + rho 裕量
   （右端并入，仅前 144 段）。目标函数不含 5 倍紧急价——计划层只知道预测值，
   紧急购电是结算层用真实值事后核算的量，写进目标会让计划层对未知量定价。
5. 30h 窗口 = 当日 144 段 + 复制当日 0:00-6:00 的 36 段，只执行前 144 段决策，
   防止模型为当日目标最优在日末把电放光。
6. 结算层 solve_operation（用户 2026-09-11 晚拍板，替代此前短暂采用的"按计划
   执行"）：0 点上报的购电计划 g 刚性执行，储能充放电结算时可动——实际曲线揭示
   后由运行层 LP 重调度（min 5 倍缺口费）：缺口先取消充电、再耗 SOC（取消充电
   无损耗、放电有 1/eta 损耗，LP 的最优次序自然实现该规则），盈余先充电池、
   再弃光；尾段禁购电、缺口仍按 5 倍计价，防真实缺口甩进假尾段；实际末 SOC
   作为次日两层优化的输入（滚动闭环用真实值）。settle_by_plan 为上一版"按计划
   执行"口径的确定性公式，仅留作自检对照。

复现：python PKG/code/q2/common.py   （自我验证：Q1 数据复现 35126.95）
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

SEED = 42
def _find_root():
    """向上找含 data/附件1.xlsx 的目录(仓库=国赛3,交接包=q2)。"""
    for p in Path(__file__).resolve().parents:
        if (p / "data" / "附件1.xlsx").exists():
            return p
    raise FileNotFoundError("未找到含 data/附件1.xlsx 的根目录")
ROOT = _find_root()
ATT = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

T = 144                    # 段/天
DT = 1.0 / 6.0             # h
ETA = 0.9
SOC0 = 6000.0
SOC_MIN, SOC_MAX = 1200.0, 10800.0
P_MAX = 5000.0             # kW
KAPPA = 5.0                # 紧急购电倍数
TAIL = 6                   # 30h 窗口尾段小时数（36 段）

TEST_DATES = pd.date_range("2025-02-01", "2025-12-31", freq="D")   # 334 天
TYPICAL_DATES = ["2025-03-20", "2025-06-21", "2025-09-23", "2025-12-21"]


# ---------------- 数据 ----------------
def load_price():
    """附件 1：电价/负载/光伏预测，均 144 维（第 j 行 = 区间 j，标签段末）。"""
    wb = openpyxl.load_workbook(ATT / "附件1.xlsx", data_only=True)
    rows = list(wb.active.iter_rows(min_row=2, values_only=True))
    assert len(rows) == T
    price = np.array([r[1] for r in rows], float)
    load = np.array([r[2] for r in rows], float)
    pv = np.array([r[3] for r in rows], float)
    return price, load, pv


def load_actuals():
    """附件 2：全年实际负载/光伏。返回 dates(365,)、load(365,144)、pv(365,144)。

    列 j（0-based）标签为段末时刻，对应物理区间 j = [10j,10(j+1))，与附件 1 行序一致。
    """
    out = {}
    for name, key in [("小区负载", "load"), ("光伏发电实际功率", "pv")]:
        wb = openpyxl.load_workbook(ATT / "附件2.xlsx", data_only=True, read_only=True)
        ws = wb[name]
        it = ws.iter_rows(values_only=True)
        hdr = next(it)
        assert str(hdr[0]).startswith("日期")
        mat = np.array([r[1:T + 1] for r in it], float)
        assert mat.shape == (365, T), (name, mat.shape)
        out[key] = mat
        wb.close()
    dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    assert len(dates) == 365
    return dates, out["load"], out["pv"]


# ---------------- LP 内核（计划层） ----------------
def _soc_rows(n, soc0, s_off, c_off, d_off, base):
    """生成 SOC 递推等式行：s_t - s_{t-1} - eta*DT*c_t + (DT/eta)*d_t = 0。

    变量布局由三个块偏移显式给定；行号从 base 起（平衡式行之后）；
    首行右端并入 soc0。返回 (rows, cols, vals, rhs)。
    """
    rows, cols, vals = [], [], []
    for t in range(n):
        r = base + t
        rows.append(r); cols.append(s_off + t); vals.append(1.0)
        if t > 0:
            rows.append(r); cols.append(s_off + t - 1); vals.append(-1.0)
        rows.append(r); cols.append(c_off + t); vals.append(-ETA * DT)
        rows.append(r); cols.append(d_off + t); vals.append(DT / ETA)
    rhs = np.zeros(n)
    rhs[0] = soc0
    return rows, cols, vals, rhs


def _bounds(n):
    """通用变量界：g>=0 | c,d∈[0,P_MAX] | w>=0 | s∈[SOC_MIN,SOC_MAX]，块序 g,c,d,w,s。"""
    return ([(0, None)] * n + [(0, P_MAX)] * n + [(0, P_MAX)] * n
            + [(0, None)] * n + [(SOC_MIN, SOC_MAX)] * n)


def solve_plan(price, load_hat, pv_hat, soc0, rho=None, tail=TAIL, price_tail=None):
    """计划层 LP（30h 窗口）。min sum p*g*DT（含尾段），平衡取等+弃光+rho 裕量。

    rho: 144 维安全裕量 kW（仅前 144 段，通过右端并入，配合 w>=0 等价于 >= 约束）。
    price_tail: 尾段 m 维电价（波动电价下为明日实际电价；None=重复当日电价）。
    返回 dict(g,c,d,s_end,cost_plan,status)，g/c/d 为前 144 段功率 kW。
    """
    n = T
    m = tail * 6
    N = n + m                                   # 180
    price_f = np.concatenate([price, price[:m] if price_tail is None else price_tail])
    load_f = np.concatenate([load_hat, load_hat[:m]])
    pv_f = np.concatenate([pv_hat, pv_hat[:m]])
    rho_f = np.zeros(N) if rho is None else np.concatenate([rho, np.zeros(m)])

    NG, NC, ND, NW, NS = 0, N, 2 * N, 3 * N, 4 * N
    nv = 5 * N
    c_obj = np.zeros(nv)
    c_obj[NG:NG + N] = price_f * DT

    # 平衡：g + d - c - w = load + rho - pv（w>=0 使等式等价于 g+pv+d-c >= load+rho）
    rows, cols, vals = [], [], []
    rhs = np.zeros(N)
    for t in range(N):
        rows += [t, t, t, t]
        cols += [NG + t, ND + t, NC + t, NW + t]
        vals += [1.0, 1.0, -1.0, -1.0]
        rhs[t] = load_f[t] + rho_f[t] - pv_f[t]
    r2, c2, v2, rhs2 = _soc_rows(N, soc0, NS, NC, ND, base=N)
    rows += r2; cols += c2; vals += v2
    rhs = np.concatenate([rhs, rhs2])
    A_eq = coo_matrix((vals, (rows, cols)), shape=(N + N, nv)).tocsr()

    res = linprog(c_obj, A_eq=A_eq, b_eq=rhs, bounds=_bounds(N), method="highs")
    if res.status != 0:
        return {"status": res.message, "ok": False}
    return {
        "status": res.message, "ok": True,
        "g": res.x[NG:NG + n].copy(), "c": res.x[NC:NC + n].copy(),
        "d": res.x[ND:ND + n].copy(), "s_end": float(res.x[NS + n - 1]),
        "cost_plan": float(np.dot(price, res.x[NG:NG + n]) * DT),   # 仅前 144 段结算
        "cost_window": float(res.fun),                              # 含尾段（诊断用）
    }


def solve_fullyear(price, load_all, pv_all, soc0=SOC0):
    """全年全局 LP（完全预见下界）：334 天 SOC 全程串联，无每日闭环、无尾段。

    price: 144 维（逐日同价）或 (days,144) 二维（波动电价，逐日逐段）。
    """
    days, n = load_all.shape[0], T
    N = days * n
    price_f = (np.tile(price, days) if np.ndim(price) == 1
               else np.asarray(price, float).reshape(-1))

    NG, NC, ND, NW, NS = 0, N, 2 * N, 3 * N, 4 * N
    nv = 5 * N
    c_obj = np.zeros(nv)
    c_obj[NG:NG + N] = price_f * DT

    rows, cols, vals = [], [], []
    rhs = np.zeros(2 * N)
    load_f = load_all.reshape(-1)
    pv_f = pv_all.reshape(-1)
    for t in range(N):
        rows += [t, t, t, t]
        cols += [NG + t, ND + t, NC + t, NW + t]
        vals += [1.0, 1.0, -1.0, -1.0]
        rhs[t] = load_f[t] - pv_f[t]
        r = N + t
        rows += [r, r]; cols += [NS + t, NC + t]; vals += [1.0, -ETA * DT]
        rows.append(r); cols.append(ND + t); vals.append(DT / ETA)
        if t > 0:
            rows.append(r); cols.append(NS + t - 1); vals.append(-1.0)
        else:
            rhs[r] = soc0
    A_eq = coo_matrix((vals, (rows, cols)), shape=(2 * N, nv)).tocsr()

    res = linprog(c_obj, A_eq=A_eq, b_eq=rhs, bounds=_bounds(N), method="highs")
    if res.status != 0:
        return {"status": res.message, "ok": False}
    g = res.x[NG:NG + N].reshape(days, n)
    price_mat = (np.tile(price, (days, 1)) if np.ndim(price) == 1
                 else np.asarray(price, float))
    cost_day = (g * price_mat * DT).sum(axis=1)
    return {
        "status": res.message, "ok": True, "g": g,
        "cost_total": float(res.fun),
        "cost_day": cost_day,
        "soc_end_year": float(res.x[NS + N - 1]),
    }


# ---------------- 结算层 ----------------
def solve_operation(price, g_plan, load_act, pv_act, soc0,
                    load_tail, pv_tail, kappa=KAPPA, tail=TAIL, price_tail=None):
    """结算层 LP（30h 窗口，运行层重调度口径）：计划购电 g_plan（前 144 段固定），
    实际曲线揭示后重调度储能，min sum kappa*p*u（尾段 u 同价计费，尾段禁购电）。

    缺口处理次序由 LP 自然实现：取消充电无损耗、放电有 1/eta 损耗，最优解优先
    取消充电、再耗 SOC；盈余同理先充电池（可避后续缺口）、再弃光。
    load_tail/pv_tail 为尾段 36 段负载/光伏（复制当日 0-6h 预测，与计划层窗口一致）。
    price_tail: 尾段电价（波动电价下为明日实际电价；None=重复当日电价）。
    返回 dict(c,d,u,w,s_end,cost_emergency,status)（前 144 段），s_end 为实际末
    SOC（滚动为次日两层优化的输入）。
    """
    n = T
    m = tail * 6
    N = n + m
    price_f = np.concatenate([price, price[:m] if price_tail is None else price_tail])
    load_f = np.concatenate([load_act, load_tail])
    pv_f = np.concatenate([pv_act, pv_tail])
    gfix = np.concatenate([g_plan, np.zeros(m)])

    NU, NC, ND, NW, NS = 0, N, 2 * N, 3 * N, 4 * N
    nv = 5 * N
    c_obj = np.zeros(nv)
    c_obj[NU:NU + N] = kappa * price_f * DT

    # 平衡：u + d - c - w = load - pv - gfix（gfix 为常数并入右端）
    rows, cols, vals = [], [], []
    rhs = np.zeros(N)
    for t in range(N):
        rows += [t, t, t, t]
        cols += [NU + t, ND + t, NC + t, NW + t]
        vals += [1.0, 1.0, -1.0, -1.0]
        rhs[t] = load_f[t] - pv_f[t] - gfix[t]
    r2, c2, v2, rhs2 = _soc_rows(N, soc0, NS, NC, ND, base=N)
    rows += r2; cols += c2; vals += v2
    rhs = np.concatenate([rhs, rhs2])
    A_eq = coo_matrix((vals, (rows, cols)), shape=(N + N, nv)).tocsr()

    res = linprog(c_obj, A_eq=A_eq, b_eq=rhs, bounds=_bounds(N), method="highs")
    if res.status != 0:
        return {"status": res.message, "ok": False}
    u = res.x[NU:NU + n]
    return {
        "status": res.message, "ok": True,
        "c": res.x[NC:NC + n].copy(), "d": res.x[ND:ND + n].copy(),
        "u": u.copy(), "w": res.x[NW:NW + n].copy(),
        "s_end": float(res.x[NS + n - 1]),
        "cost_emergency": float(kappa * np.dot(price, u) * DT),
    }


def settle_by_plan(price, g_plan, c_plan, d_plan, load_act, pv_act, kappa=KAPPA):
    """按计划执行结算（上一版口径，留作自检对照）：0 点计划刚性执行，储能充放照
    计划，实际曲线揭示后逐时刻核算。

    缺口 u_t = max(0, L_act + c_plan - g_plan - P_act - d_plan)，按 kappa 倍价购入；
    盈余弃光 w_t = max(0, g_plan + P_act + d_plan - c_plan - L_act)，无售电收入。
    SOC 递推是确定性的：充放照计划执行则实际 SOC 轨迹与计划完全一致。
    返回 dict(u, w, cost_plan, cost_emerg)。
    """
    resid = g_plan + pv_act + d_plan - c_plan - load_act
    u = np.maximum(0.0, -resid)
    w = np.maximum(0.0, resid)
    return {
        "u": u, "w": w,
        "cost_plan": float(np.dot(price, g_plan) * DT),
        "cost_emerg": float(kappa * np.dot(price, u) * DT),
    }


# ---------------- 自验证：Q1 数据复现 ----------------
def _validate_q1():
    """用 Q1 内核口径（144 段、末段 SOC 固定 6000）复现问题 1 最优值 35126.95。"""
    price, load1, pv1 = load_price()
    n = T
    NG, NC, ND, NW, NS = 0, n, 2 * n, 3 * n, 4 * n
    nv = 5 * n
    c_obj = np.zeros(nv)
    c_obj[NG:NG + n] = price * DT
    rows, cols, vals = [], [], []
    rhs = np.zeros(n)
    for t in range(n):
        rows += [t, t, t, t]
        cols += [NG + t, ND + t, NC + t, NW + t]
        vals += [1.0, 1.0, -1.0, -1.0]
        rhs[t] = load1[t] - pv1[t]
    r2, c2, v2, rhs2 = _soc_rows(n, SOC0, NS, NC, ND, base=n)
    rows += r2; cols += c2; vals += v2
    rhs = np.concatenate([rhs, rhs2])
    A_eq = coo_matrix((vals, (rows, cols)), shape=(2 * n, nv)).tocsr()
    bounds = _bounds(n)
    bounds[NS + n - 1] = (SOC0, SOC0)     # s_144 = 6000 闭环
    res = linprog(c_obj, A_eq=A_eq, b_eq=rhs, bounds=bounds, method="highs")
    assert res.status == 0, res.message
    cost = float(res.fun)
    ref = 35126.948589289634
    print(f"Q1 复现：最优购电费 = {cost:.4f} 元（基准 {ref:.4f}，偏差 {abs(cost - ref):.2e}）")
    assert abs(cost - ref) < 0.05, "Q1 复现失败！"
    # 结算层自检：实际曲线 = 计划输入（附件 1）时，缺口为 0、弃光逐点等于 LP 的 w 变量
    st = settle_by_plan(price, res.x[NG:NG + n], res.x[NC:NC + n], res.x[ND:ND + n],
                        load1, pv1)
    w_lp = res.x[NW:NW + n]
    assert st["u"].sum() < 1e-6, st["u"].sum()
    assert np.abs(st["w"] - w_lp).max() < 1e-6, np.abs(st["w"] - w_lp).max()
    assert abs(st["cost_plan"] - cost) < 1e-9
    print(f"结算自检：缺口 0，弃光 {st['w'].sum() * DT:.2f} kWh（= LP 弃光变量），费用一致 ✓")
    # 运行层自检：实际曲线 = 计划输入时，重调度后缺口应为 0（g 本就按此曲线制定）
    op = solve_operation(price, res.x[NG:NG + n], load1, pv1, SOC0,
                         load1[:36], pv1[:36])
    assert op["ok"] and op["u"].sum() < 1e-6, (op.get("status"), op.get("u"))
    print(f"运行层自检：实际=预测时缺口 {op['u'].sum() * DT:.2f} kWh，"
          f"重调度末 SOC {op['s_end']:.0f} kWh ✓")
    print("内核与结算层验证通过 ✓")


if __name__ == "__main__":
    _validate_q1()
