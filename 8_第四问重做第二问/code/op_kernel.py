# -*- coding: utf-8 -*-
"""结算层内核:运行层重调度 LP(自 q2_先选型/common.py 移植,算法零改动)。

口径变化只有一处:price 参数传附件4 实际电价(波动电价的真值),紧急购电
按交易时刻实际电价的 5 倍计费;尾段电价缺省重复当日实际电价前 36 段
(与尾段负载/光伏复制当日 0-6h 的口径一致)。

结算逻辑:g 计划刚性上报,实际曲线揭示后 LP 重调度储能——缺口先取消充电
再耗 SOC(取消充电无损耗、放电有 1/eta 损耗,LP 最优次序自然实现),盈余
先充电池再弃光;尾段禁购电、缺口仍按 5 倍计价,防真实缺口甩进假尾段;
实际末 SOC 作为次日输入(滚动闭环)。
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from q4_common import DT, NT, ETA, EMIN, EMAX, PMAX, KAPPA, TAIL


def _soc_rows(n, soc0, s_off, c_off, d_off, base):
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
    """变量界:g>=0 | c,d∈[0,P_MAX] | w>=0 | s∈[SOC_MIN,SOC_MAX],块序 g,c,d,w,s。"""
    return ([(0, None)] * n + [(0, PMAX)] * n + [(0, PMAX)] * n
            + [(0, None)] * n + [(EMIN, EMAX)] * n)


def solve_operation(price, g_plan, load_act, pv_act, soc0,
                    load_tail, pv_tail, kappa=KAPPA, tail=TAIL,
                    price_tail=None):
    """结算层 LP(30h 窗口,运行层重调度):g_plan 前 144 段固定,实际曲线
    揭示后重调度储能,min sum kappa*price*u(尾段 u 同价计费,尾段 g=0)。

    price: 当日 144 段实际电价(附件4 行);price_tail: 尾段 36 段电价,
    None=重复 price 前 36 段。返回 dict(c,d,u,w,s_end,cost_emergency,
    cost_plan,status),前 144 段口径。
    """
    n = NT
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
        "cost_plan": float(np.dot(price, g_plan) * DT),
    }
