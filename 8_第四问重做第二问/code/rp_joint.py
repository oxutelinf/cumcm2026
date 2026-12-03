# -*- coding: utf-8 -*-
"""问题4 计划层 LP:价格随行割平面两阶段随机规划(波动电价)。

模型(在 q2_先选型 两阶段 SP 上只改期望紧急费的定价结构,其余口径零改动):
  第一阶段(0 点定死,情景间共享):g 购电、c/d 储能充放、s 储电量;
  第二阶段(逐情景):u^(s,t) = (N^(s,t) - z_t)+ 紧急购电量,z = g + d - c;
  目标:min sum_t E[p^s_t]*g_t*DT + sum_t DT * E[kappa*p^s_t*u^(s,t)]
  ——计划购电按交易时刻(情景)电价结算(SAA 期望价系数),紧急购电价与
  缺口在同一情景内共动(电价-负载正相依、电价-光伏负相依),期望
  E[p*u] 不能拆成 E[p]*E[u]。

割平面:对每段 t,h_t(z)=E_s[p^s_t*(N^s_t-z)+] 仍是 z 的凸分段线性函数
  (正权重 p^s 不破坏逐情景 max(0,N-z) 的凸性)。情景按 N^s_t 升序排序、
  电价随行,精确上包络由 S 条直线
    Q_t >= A_j - B_j*z_t,  A_j = (1/S)*sum_{i>=j} p_(i)N_(i),
    B_j = (1/S)*sum_{i>=j} p_(i)
  与零线(Q>=0)给出,与等权情形同构(权重 1/S -> p_(i)/S)。
  以分位割初始化、按违反度补割,收敛到全情景 LP 精确最优;
  收敛判据 max_t [E_s[p(N-z)+] - Q_t] <= tol(SAA 校验同口径)。

两个入口:
  solve_day_rp     版本一:日循环,144 段,E(0)=E(144)=6000 闭环;
  solve_plan_rp30  版本二:30h 窗口(144+36 尾段,尾段复制当日 0-6h 预测、
                   g 自由、无紧急购电概念),末段 SOC 自由,实际末 SOC 逐日滚动。
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from q4_common import DT, NT, ETA, E0, EMIN, EMAX, PMAX, KAPPA, TAIL


def knots_weighted(Ns, ps):
    """价格随行升序样本 (S,n)x(S,n) -> 全部 knot 直线 (A,B),各 (S,n)。

    j=0: B=mean(p), A=mean(p*N);j=1..S-1: 后缀加权均值。
    期望紧急费 g(z) = max(0, max_j [A_j - B_j z]),零线由 Q>=0 界承担。
    """
    S = Ns.shape[0]
    pn = ps * Ns
    sufN = np.cumsum(pn[::-1, :], axis=0)[::-1, :]
    sufP = np.cumsum(ps[::-1, :], axis=0)[::-1, :]
    A = sufN / S
    B = sufP / S
    return A, B


def init_active(S, n, init_q=129):
    """初始割集:{0} ∪ 分位点后继索引,覆盖 j=0..S-1。"""
    qs = np.unique(np.round(np.linspace(0, 1, init_q) * (S - 1)).astype(int))
    return [np.union1d([0], qs[qs <= S - 2] + 1).copy() for _ in range(n)]


def _cut_round(Ns, ps, active, z, Q, tol):
    """一轮补割:返回 (新增割数, 精确期望紧急费, 最大违反)。"""
    g_exact = (ps * np.maximum(0.0, Ns - z[None, :])).mean(axis=0)
    viol = g_exact - Q
    mv = float(viol.max())
    if mv <= tol:
        return 0, g_exact, mv
    added = 0
    for t in np.where(viol > tol)[0]:
        # A_j - B_j z 逐情景直线值(后缀和式 A/B 按激活集截取不便,
        # 用定义对全部 j 直接算,代价 O(S),仅违反段执行)
        sufN = np.cumsum((ps * Ns)[::-1, t])[::-1] / Ns.shape[0]
        sufP = np.cumsum(ps[::-1, t])[::-1] / Ns.shape[0]
        vj = sufN - sufP * z[t]
        newj = np.setdiff1d(np.where(vj > Q[t] + tol)[0], active[t])
        if newj.size:
            active[t] = np.union1d(active[t], newj)
            added += newj.size
    return added, g_exact, mv


def _soc_rows(n, soc0, s_off, c_off, d_off, base):
    """SOC 递推等式行:s_t - s_{t-1} - eta*DT*c_t + (DT/eta)*d_t = 0。"""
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


# ---------------- 版本一:日循环 ----------------
def solve_day_rp(Ns, ps, p_mean, kappa=KAPPA, maxrounds=60, tol=1e-7):
    """版本一计划层:日循环 E(0)=E(144)=6000,价格随行割平面。

    Ns (S,144) 升序净负载情景,ps (S,144) 随行情景电价,
    p_mean (144,) 逐段期望电价(计划项系数)。
    返回 dict(Pb,Pc,Pd,E,Q,obj,plan_cost_exp,e_emerg_lp,rounds,rows,
    maxviol,simult,ok,status)。
    """
    import time
    t0 = time.time()
    Ns = np.asarray(Ns, float)
    ps = np.asarray(ps, float)
    S = Ns.shape[0]
    A_all, B_all = knots_weighted(Ns, ps)
    if S == 1:
        active = [np.array([0]) for _ in range(NT)]
    else:
        active = init_active(S, NT, init_q=129)

    nv = 5 * NT
    c_obj = np.zeros(nv)
    c_obj[:NT] = DT * np.asarray(p_mean, float)
    c_obj[4 * NT:5 * NT] = DT * kappa          # 价格已并入 knot,Q 系数只剩 kappa

    lb = np.zeros(nv); ub = np.full(nv, np.inf)
    ub[:NT] = 5e4
    ub[NT:2 * NT] = PMAX; ub[2 * NT:3 * NT] = PMAX
    lb[3 * NT:4 * NT] = EMIN; ub[3 * NT:4 * NT] = EMAX
    bounds = np.column_stack([lb, ub])

    rows, cols, vals, beq = [], [], [], []
    for t in range(NT):
        r = t
        rows += [r, r, r]; cols += [3 * NT + t, NT + t, 2 * NT + t]
        vals += [1.0, -ETA * DT, DT / ETA]
        if t > 0:
            rows.append(r); cols.append(3 * NT + t - 1); vals.append(-1.0)
            beq.append(0.0)
        else:
            beq.append(E0)
    rows.append(NT); cols.append(3 * NT + NT - 1); vals.append(1.0)
    beq.append(E0)                              # 日循环末态 6000
    A_eq = coo_matrix((vals, (rows, cols)), shape=(NT + 1, nv)).tocsr()
    b_eq = np.array(beq)

    rounds, rows_n, mv = 0, 0, np.inf
    for rounds in range(1, maxrounds + 1):
        rows, cols, vals, bub = [], [], [], []
        rows_n = 0
        for t in range(NT):
            js = active[t]
            k = js.size
            idx = np.arange(rows_n, rows_n + k)
            rows.append(idx)
            cols.append(np.full(k, t)); vals.append(-B_all[js, t])       # Pb
            rows.append(idx)
            cols.append(np.full(k, NT + t)); vals.append(B_all[js, t])   # Pc
            rows.append(idx)
            cols.append(np.full(k, 2 * NT + t)); vals.append(-B_all[js, t])  # Pd
            rows.append(idx)
            cols.append(np.full(k, 4 * NT + t)); vals.append(-np.ones(k))    # Q
            bub.append(-A_all[js, t])
            rows_n += k
        A_ub = coo_matrix((np.concatenate(vals),
                           (np.concatenate(rows), np.concatenate(cols))),
                          shape=(rows_n, nv)).tocsr()
        b_ub = np.concatenate(bub)
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                      bounds=bounds, method="highs")
        assert res.status == 0, f"LP失败: {res.message}"
        x = res.x
        Pb, Pc, Pd, Q = x[:NT], x[NT:2 * NT], x[2 * NT:3 * NT], x[4 * NT:]
        z = Pb + Pd - Pc
        added, _, mv = _cut_round(Ns, ps, active, z, Q, tol)
        if mv <= tol or added == 0:
            break
    plan_cost = float(DT * np.dot(p_mean, Pb))
    e_emerg = float(DT * kappa * np.sum(Q))
    return {"Pb": Pb, "Pc": Pc, "Pd": Pd, "E": x[3 * NT:4 * NT], "Q": Q,
            "obj": float(res.fun), "plan_cost_exp": plan_cost,
            "e_emerg_lp": e_emerg, "rounds": rounds, "rows": rows_n,
            "maxviol": mv, "solve_s": time.time() - t0,
            "simult": float(np.minimum(Pc, Pd).max()), "ok": True,
            "status": res.message,
            "saa_gap": float(np.abs((ps * np.maximum(0.0, Ns - (Pb + Pd - Pc)[None, :])).mean(axis=0) - Q).max())}


# ---------------- 版本二:30h 窗口 ----------------
def solve_plan_rp30(Ns, ps, p_mean, soc0, l_tail, p_tail, kappa=KAPPA,
                    maxrounds=60, tol=1e-7):
    """版本二计划层:30h 窗口(144+36 尾段),末段 SOC 自由,价格随行割平面。

    尾段 36 段复制当日 0-6h 预测(l_tail/p_tail),g 自由、无紧急购电概念,
    仅约束尾段净负载须由购电与储能覆盖;尾段电价取 p_mean 前 36 段
    (当日 0-6h 期望价作次日 0-6h 代理,与负载/光伏尾段复制口径一致)。
    """
    import time
    t0 = time.time()
    Ns = np.asarray(Ns, float)
    ps = np.asarray(ps, float)
    S, n = Ns.shape
    m = TAIL * 6
    N = n + m
    A_all, B_all = knots_weighted(Ns, ps)
    if S == 1:
        active = [np.array([0]) for _ in range(n)]
    else:
        active = init_active(S, n, init_q=129)

    p_mean_f = np.concatenate([np.asarray(p_mean, float),
                               np.asarray(p_mean, float)[:m]])
    NG, NC, ND, NS, NQ = 0, N, 2 * N, 3 * N, 4 * N
    nv = 4 * N + n
    c_obj = np.zeros(nv)
    c_obj[NG:NG + N] = DT * p_mean_f
    c_obj[NQ:NQ + n] = DT * kappa

    bounds = ([(0, None)] * N + [(0, PMAX)] * N + [(0, PMAX)] * N
              + [(EMIN, EMAX)] * N + [(0, None)] * n)

    # SOC 递推(N 行等式,首行右端并入 soc0)
    er, ec, ev, erhs = _soc_rows(N, soc0, NS, NC, ND, base=0)
    A_eq = coo_matrix((ev, (er, ec)), shape=(N, nv)).tocsr()

    # 尾段约束:-(g+d)+c <= p_tail - l_tail(无紧急购电概念,防日末榨干 SOC)
    tail_rows = np.tile(np.arange(m), 3)
    tail_cols = np.concatenate([np.arange(NG + n, NG + N),
                                np.arange(ND + n, ND + N),
                                np.arange(NC + n, NC + N)])
    tail_vals = np.concatenate([-np.ones(m), -np.ones(m), np.ones(m)])
    tail_bub = np.asarray(p_tail, float)[:m] - np.asarray(l_tail, float)[:m]

    rounds, rows_n, mv = 0, 0, np.inf
    for rounds in range(1, maxrounds + 1):
        rows, cols, vals, bub = [], [], [], []
        rows_n = 0
        for t in range(n):
            js = active[t]
            k = js.size
            idx = np.arange(rows_n, rows_n + k)
            rows.append(idx)
            cols.append(np.full(k, NG + t)); vals.append(-B_all[js, t])
            rows.append(idx)
            cols.append(np.full(k, NC + t)); vals.append(B_all[js, t])
            rows.append(idx)
            cols.append(np.full(k, ND + t)); vals.append(-B_all[js, t])
            rows.append(idx)
            cols.append(np.full(k, NQ + t)); vals.append(-np.ones(k))
            bub.append(-A_all[js, t])
            rows_n += k
        rows.append(tail_rows + rows_n)
        cols.append(tail_cols)
        vals.append(tail_vals)
        bub.append(tail_bub)
        rows_n += m
        A_ub = coo_matrix((np.concatenate(vals),
                           (np.concatenate(rows), np.concatenate(cols))),
                          shape=(rows_n, nv)).tocsr()
        b_ub = np.concatenate(bub)
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=erhs,
                      bounds=bounds, method="highs")
        assert res.status == 0, f"LP失败: {res.message}"
        x = res.x
        g, c, d = x[NG:NG + n], x[NC:NC + n], x[ND:ND + n]
        Q = x[NQ:NQ + n]
        z = g + d - c
        added, _, mv = _cut_round(Ns, ps, active, z, Q, tol)
        if mv <= tol or added == 0:
            break
    return {"status": res.message, "ok": True,
            "g": g.copy(), "c": c.copy(), "d": d.copy(),
            "s_end": float(x[NS + n - 1]),
            "plan_cost_exp": float(DT * np.dot(p_mean, g)),
            "e_emerg_lp": float(DT * kappa * np.sum(Q)),
            "cost_window": float(res.fun),
            "rounds": rounds, "rows": rows_n, "maxviol": mv,
            "solve_s": time.time() - t0,
            "saa_gap": float(np.abs((ps * np.maximum(0.0, Ns - z[None, :])).mean(axis=0) - Q).max())}
