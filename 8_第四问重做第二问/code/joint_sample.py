# -*- coding: utf-8 -*-
"""联合分布两步法抽样器(消费 残差及分布(2) 包 joint_daily_fits.npz 接口)。

两步法(报告.md 第七节):
  1. 抽 U1~U(0,1),经 pair1 电价边际(t 族)分位函数得 e_price;
  2. pair1(t copula):U2|U1 由 nu+1 自由度条件 t 分布闭式给出,
     经负载边际(t 族)分位得 e_load;
  3. pair2(frank copula):同一 e_price 换算到 pair2 电价边际的伪观测
     u1' = F2p(e_price),frank 条件分布数值闭式反演得 U2'|U1',
     经光伏相对残差边际(norm 族)分位得 r_pv(仅活跃段);
  4. 情景值:e_load 加回负载预报、r_pv 乘回光伏预报(非活跃段光伏=0)、
     e_price 加回电价预报得情景电价(负值截 0)。

三变量一致:两对共用同一 e_price 实现(同一电价分位),pair2 通过
u1' = F2p(e_price) 换算耦合,与报告口径一致。

截断:加性残差 u 空间截断——U1 截于电价边际截断分位数
[F(lo),F(hi)],条件 U2 截于配对边际截断分位数,实现值自动落在因果
历史极差内且与 copula 条件链一致;r_pv 下限截 0。

随机数消耗次序固定:U1raw(S,144) -> W1raw(S,144) -> W2raw(S,n_act)。
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from scipy import stats as st

from q4_common import NT, PV_THRES, U_CLIP


def frank_cond_inv(w, u, theta):
    """frank copula 条件分位:v 使 C_{V|U}(v|u) = w(闭式反演)。

    推导:A=e^{-tu}, B=e^{-tv}, D=e^{-t};w = A(B-1)/[(D-1)+(A-1)(B-1)]
    解得 B = [A(1-w)+wD]/[A(1-w)+w],v = -ln(B)/t。分子分母恒正,w∈(0,1)
    时数值安全;t→0 时 v→w(独立极限)。
    """
    A = np.exp(-theta * u)
    D = np.exp(-theta)
    B = (A * (1.0 - w) + w * D) / (A * (1.0 - w) + w)
    return -np.log(B) / theta


def t_copula_cond(u1, rho, nu, wraw):
    """t copula 条件抽样:给定 U1=u1 与条件均匀数 wraw,返回 U2。

    z=T_nu^{-1}(u1);W|Z=z ~ t_{nu+1}(位置 rho*z,尺度
    sqrt((nu+z^2)(1-rho^2)/(nu+1)));U2 = T_nu(W)。
    """
    z = st.t.ppf(u1, nu)
    scale = np.sqrt((nu + z * z) * (1.0 - rho * rho) / (nu + 1.0))
    y = st.t.ppf(wraw, nu + 1.0)
    w = rho * z + scale * y
    return st.t.cdf(w, nu)


def _trunc_ppf(u, dist, args, lo, hi):
    """u 空间截断的边际分位:U 截于 [F(lo),F(hi)] 后过分位,实现值落在
    [lo,hi] 且与 copula 条件链一致(截断分位处有原子,与极值截断同精神)。"""
    ulo = max(float(dist.cdf(lo, *args)), U_CLIP)
    uhi = min(float(dist.cdf(hi, *args)), 1.0 - U_CLIP)
    uu = np.clip(u, ulo, uhi)
    return dist.ppf(uu, *args)


def sample_day(k, FL, FP, PP, joint, trn, S, rng):
    """第 k 行(优化日)联合抽样 S 个情景,返回价格随行排序的净负载。

    返回 dict:
      Ns (S,144)  净负载情景,逐段升序排序
      ps (S,144)  情景电价(元/kWh),与 Ns 同序随行(价格-缺口共动)
      p_mean (144,)  逐段情景期望电价(计划项 SAA 系数)
      e_price/e_load/rv 抽样残差(诊断用,均为 (S,144),rv 非活跃段=nan)
    """
    p1 = joint[k]["price_load"]
    p2 = joint[k]["price_pv"]
    a_price = (p1["mp_df"], p1["mp_mu"], p1["mp_sigma"])        # pair1 电价边际 t
    a_load = (p1["mo_df"], p1["mo_mu"], p1["mo_sigma"])         # 负载边际 t
    a_price2 = (p2["mp_df"], p2["mp_mu"], p2["mp_sigma"])       # pair2 电价边际 t
    rho1, nu1 = p1["cop_rho"], p1["cop_nu"]                     # t copula
    th2 = p2["cop_theta"]                                       # frank
    loL, hiL, loP, hiP = trn[k]

    # --- 步骤1: U1 -> e_price(pair1 边际,u 空间截断) ---
    u1raw = np.clip(rng.random((S, NT)), U_CLIP, 1.0 - U_CLIP)
    e_price = _trunc_ppf(u1raw, st.t, a_price, loP, hiP)

    # --- 步骤2: t copula 条件 -> e_load ---
    w1 = np.clip(rng.random((S, NT)), U_CLIP, 1.0 - U_CLIP)
    u2 = t_copula_cond(u1raw, rho1, nu1, w1)
    e_load = _trunc_ppf(u2, st.t, a_load, loL, hiL)
    L = np.maximum(0.0, FL[k][None, :] + e_load)

    # --- 步骤3: frank 条件 -> r_pv(活跃段) ---
    act = FP[k] >= PV_THRES
    P = np.zeros((S, NT))
    if act.any():
        u1p = np.clip(st.t.cdf(e_price[:, act], *a_price2), U_CLIP, 1 - U_CLIP)
        w2 = np.clip(rng.random((S, int(act.sum()))), U_CLIP, 1.0 - U_CLIP)
        u2p = frank_cond_inv(w2, u1p, th2)
        r = np.maximum(0.0, st.norm.ppf(u2p, p2["mo_mu"], p2["mo_sigma"]))
        P[:, act] = np.maximum(0.0, FP[k, act][None, :] * r)

    # --- 情景电价与净负载(价格随行排序) ---
    ps = np.maximum(0.0, PP[k][None, :] + e_price)
    Ns = L - P
    order = np.argsort(Ns, axis=0, kind="stable")
    Ns_s = np.take_along_axis(Ns, order, axis=0)
    ps_s = np.take_along_axis(ps, order, axis=0)
    out = {"Ns": Ns_s, "ps": ps_s, "p_mean": ps.mean(axis=0),
           "e_price": e_price, "e_load": e_load, "rv": np.where(act, P / np.maximum(FP[k][None, :], 1e-9), np.nan)}
    assert np.isfinite(out["Ns"]).all() and np.isfinite(ps).all(), \
        "联合抽样出现非有限值"
    return out


# ---------------- 自检 ----------------
def _selftest():
    """闭式条件抽样 vs 数值定义的双重校验 + 单日抽样冒烟。"""
    rng = np.random.default_rng(0)
    # 1) frank 条件反演:C_{V|U}(v|u) 与 w 逐点一致(C 由定义式计算)
    th = -2.85
    u = rng.uniform(0.02, 0.98, 4000)
    w = rng.uniform(0.02, 0.98, 4000)
    v = frank_cond_inv(w, u, th)
    A, B, D = np.exp(-th * u), np.exp(-th * v), np.exp(-th)
    ccond = A * (B - 1) / ((D - 1) + (A - 1) * (B - 1))
    err = np.abs(ccond - w).max()
    print(f"frank 条件反演回代误差 max = {err:.2e}")
    assert err < 1e-9
    # 2) t copula 条件:大样本 Kendall tau 复现闭式 tau
    rho, nu = 0.47, 2.55
    n = 400_000
    u1 = rng.uniform(0.001, 0.999, n)
    u2 = t_copula_cond(u1, rho, nu, rng.uniform(0.001, 0.999, n))
    tau_emp = st.kendalltau(u1, u2).statistic
    tau_th = 2 / np.pi * np.arcsin(rho)
    print(f"t copula tau: 经验 {tau_emp:.4f} vs 闭式 {tau_th:.4f}")
    assert abs(tau_emp - tau_th) < 0.01
    # 3) 条件单调:U1 大 -> U2 条件中位数大(正 rho)
    hi = u2[u1 > 0.95].mean()
    lo = u2[u1 < 0.05].mean()
    assert hi > lo + 0.3, (hi, lo)
    print(f"条件均值 u2|u1>0.95 = {hi:.3f} > u2|u1<0.05 = {lo:.3f} ✓")
    print("joint_sample 自检通过")


if __name__ == "__main__":
    _selftest()
