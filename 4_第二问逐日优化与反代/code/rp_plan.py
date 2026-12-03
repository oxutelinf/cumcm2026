# -*- coding: utf-8 -*-
"""问题 2 随机规划 · 计划层：两阶段随机规划（蒙特卡洛情景 + 期望目标 LP）

（自 q2 交接包 rp_plan.py 移植,算法零改动;删去依赖包外 rp_dists 的自测与
逐时段正态情景生成——本包情景统一由 step2_solve.sample_day 按先选型版的
逐日因果分布抽样,经 ns= 传入。）

模型（文档《问题2_随机规划建模过程.md》，结算口径运行层重调度，本层只升级
计划层的不确定性处理）：
  第一阶段（0 点定死，情景间共享）：g 购电、c/d 储能充放、s 储电量
  第二阶段（逐情景）：u(s,t) 紧急购电 = 实际值揭示后的缺口
  目标：min sum_t p(t) g(t) DT + sum_t kappa*p(t) DT * (1/S) sum_s u(s,t)
  情景平衡（逐情景取等）：g + P^s + d + u = L^s + c + w（w>=0 弃光松弛、u>=0）
  储能与窗口约束：30h 窗口（尾段 36 段复制当日 0-6h 预测，只执行前 144 段）、
  双边 90% 效率、SOC [1200,10800]、功率上限 5000 kW、SOC 滚动初值 = 昨日实际末 SOC。

算法（割平面/约束生成）：
  期望缺口 E_s[max(0, N^s(t) - z_t)]（N^s = L^s - P^s，z = g + d - c）是 z_t 的
  凸分段线性函数。将 N^s 逐列升序排序后其精确上包络由 S 条直线
    Q_t >= A_j(t) - B_j(t) * z_t，  A_j = sum_{i>=j} Ns_(i) / S，  B_j = (S-j)/S
  与 Q_t >= 0 给出。LP 从全情景展开的 14.5 万变量降为 4N + n = 864 个变量，
  以 ~129 个分位割初始化、按违反度补割，收敛到全情景 LP 的精确最优
  （SAA 校验：直接样本均值与 LP 的 Q 最大偏差 < 1e-7）。单日求解 ~0.2-0.4s。
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from common import (T, DT, ETA, SOC0, SOC_MIN, SOC_MAX, P_MAX, KAPPA, TAIL)


# ---------------- 割平面工具 ----------------
def knots_from_sorted(Ns):
    """升序样本 (S,n) -> 全部 knot 直线 (A,B)，各 (S,n)。

    j=0: B=1, A=mean；j=1..S-1: B=(S-j)/S, A=suffix_sum(j)/S。
    期望缺口 g(z) = max(0, max_j [A_j - B_j z])，零线由 Q>=0 界承担。
    """
    S = Ns.shape[0]
    suf = np.cumsum(Ns[::-1, :], axis=0)[::-1, :]
    A = suf / S
    B = np.empty_like(A)
    B[0] = 1.0
    B[1:] = (S - np.arange(1, S))[:, None] / S
    return A, B


def init_active(S, n, init_q=129):
    """初始割集：{0} ∪ 分位点后继索引，覆盖 j=0..S-1。"""
    qs = np.unique(np.round(np.linspace(0, 1, init_q) * (S - 1)).astype(int))
    return [np.union1d([0], qs[qs <= S - 2] + 1).copy() for _ in range(n)]


# ---------------- 随机规划计划层 LP（割平面） ----------------
def solve_plan_rp(price, l_scen=None, p_scen=None, soc0=SOC0, l_tail=None,
                  p_tail=None, ns=None, kappa=KAPPA, tail=TAIL, price_tail=None,
                  maxrounds=60, tol=1e-7):
    """两阶段随机规划计划层（30h 窗口，割平面求解）。

    情景只覆盖前 144 段，尾段 36 段同旧计划层（复制当日 0-6h 预测、g 自由、
    无紧急购电概念，防日末甩 SOC）。l_tail/p_tail 为尾段负载/光伏。

    情景输入二选一：l_scen/p_scen (S,144)（内部构造 Ns = sort(l - p)），或直接给
    已排序情景净负载 ns (S,144)（混合口径 step2b 用：sample_day 的输出原样
    喂入，保证与 sp 计划层同情景严格可比）。

    变量布局：g(N) | c(N) | d(N) | s(N) | Q(n)，N = 144 + 36 = 180。
    割平面（仅前 144 段）：Q_t >= A_j - B_j*(g_t + d_t - c_t)，
    收敛判据 max_t [E_s[(N^s_t - z_t)+] - Q_t] <= tol（z = g + d - c）。

    返回 dict(g,c,d,s_end,cost_plan,e_emerg_lp,cost_window,rounds,rows,status,ok)。
    e_emerg_lp 为 LP 目标中的期望紧急费（前 144 段），用于与结算层实现值对比。
    """
    if ns is None:
        ns = np.asarray(l_scen, float) - np.asarray(p_scen, float)
    Ns = np.sort(np.asarray(ns, float), axis=0)
    S, n = Ns.shape
    m = tail * 6
    N = n + m
    price_f = np.concatenate([price, price[:m] if price_tail is None else price_tail])

    A_all, B_all = knots_from_sorted(Ns)
    active = init_active(S, n, init_q=129)

    # 变量布局：g(N)=0 | c(N)=N | d(N)=2N | s(N)=3N | Q(n)=4N
    NG, NC, ND, NS, NQ = 0, N, 2 * N, 3 * N, 4 * N
    nv = 4 * N + n

    c_obj = np.zeros(nv)
    c_obj[NG:NG + N] = price_f * DT
    c_obj[NQ:NQ + n] = kappa * price[:n] * DT

    bounds = ([(0, None)] * N + [(0, P_MAX)] * N + [(0, P_MAX)] * N
              + [(SOC_MIN, SOC_MAX)] * N + [(0, None)] * n)

    # SOC 递推（N 行等式）
    erows, ecols, evals = [], [], []
    erhs = np.zeros(N)
    for t in range(N):
        erows.append(t); ecols.append(NS + t); evals.append(1.0)
        if t > 0:
            erows.append(t); ecols.append(NS + t - 1); evals.append(-1.0)
        erows.append(t); ecols.append(NC + t); evals.append(-ETA * DT)
        erows.append(t); ecols.append(ND + t); evals.append(DT / ETA)
    erhs[0] = soc0
    A_eq = coo_matrix((evals, (erows, ecols)), shape=(N, nv)).tocsr()

    # 尾段约束（常量，每轮随割行重建）：-(g + d) + c <= p_tail - l_tail，
    # 即尾段净负载须由购电与储能覆盖（无紧急购电概念），防模型把日末 SOC 榨干
    tail_rows = np.tile(np.arange(m), 3)   # 与块序 cols 对齐：每块各含 m 行
    tail_cols = np.concatenate([np.arange(NG + n, NG + N),
                                np.arange(ND + n, ND + N),
                                np.arange(NC + n, NC + N)])
    tail_vals = np.concatenate([-np.ones(m), -np.ones(m), np.ones(m)])
    tail_bub = p_tail[:m] - l_tail[:m]

    rounds, rows_n, mv = 0, 0, np.inf
    z = Q = None
    for rounds in range(1, maxrounds + 1):
        rows, cols, vals, bub = [], [], [], []
        rows_n = 0
        for t in range(n):
            js = active[t]
            k = js.size
            idx = np.arange(rows_n, rows_n + k)
            rows += [idx, idx, idx, idx]
            cols += [np.full(k, NG + t), np.full(k, NC + t),
                     np.full(k, ND + t), np.full(k, NQ + t)]
            vals += [-B_all[js, t], B_all[js, t], -B_all[js, t], -np.ones(k)]
            bub.append(-A_all[js, t])
            rows_n += k
        rows += [tail_rows + rows_n]
        cols += [tail_cols]
        vals += [tail_vals]
        bub += [tail_bub]
        rows_n += m
        A_ub = coo_matrix((np.concatenate(vals),
                           (np.concatenate(rows), np.concatenate(cols))),
                          shape=(rows_n, nv)).tocsr()
        b_ub = np.concatenate(bub)

        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=erhs,
                      bounds=bounds, method="highs")
        if res.status != 0:
            return {"status": res.message, "ok": False}
        x = res.x
        g, c, d = x[NG:NG + n], x[NC:NC + n], x[ND:ND + n]
        Q = x[NQ:NQ + n]
        z = g + d - c
        g_exact = np.maximum(0.0, Ns - z[None, :]).mean(axis=0)
        viol = g_exact - Q
        mv = float(viol.max())
        if mv <= tol:
            break
        added = 0
        for t in np.where(viol > tol)[0]:
            vals_j = A_all[:, t] - B_all[:, t] * z[t]
            newj = np.setdiff1d(np.where(vals_j > Q[t] + tol)[0], active[t])
            if newj.size:
                active[t] = np.union1d(active[t], newj)
                added += newj.size
        if added == 0:
            break

    g_full = x[NG:NG + N]
    return {
        "status": res.message, "ok": True,
        "g": x[NG:NG + n].copy(), "c": x[NC:NC + n].copy(),
        "d": x[ND:ND + n].copy(), "s_end": float(x[NS + n - 1]),
        "cost_plan": float(np.dot(price, x[NG:NG + n]) * DT),
        "e_emerg_lp": float(kappa * np.dot(price, Q) * DT),
        "cost_window": float(res.fun),
        "rounds": rounds, "rows": rows_n, "maxviol": mv,
        # SAA 校验：LP 的 Q 与直接样本均值最大偏差
        "saa_gap": float(np.abs(np.maximum(0.0, Ns - z[None, :]).mean(axis=0) - Q).max()),
    }
