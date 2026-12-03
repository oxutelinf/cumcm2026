# -*- coding: utf-8 -*-
"""联合分布(二维)公共件:伪观测、copula 候选族 log 密度与 MLE、tau/尾系数。

任务口径(承接单变量包 step2/step3):
- 两个联合分布:pair1 = (电价残差 e_price, 负载残差 e_load),全 144 段配对;
  pair2 = (电价残差 e_price, 光伏相对残差 r_pv),仅光伏活跃段(段预报>=50kW)配对;
- 边际族沿用单变量包首月选型且全年固定:e_price->t, e_load->t, r_pv->norm;
  逐日联合拟合只重估边际参数与 copula 参数,不改族;
- copula 候选族:indep(独立), gauss, t, clayton, gumbel, frank,首月 AIC 选型;
- 严格因果:第 t 天拟合只用 t-1 日及之前的残差(扩展窗口,段全部池化);
- 大窗口子样本上限:边际 12000、copula 8000(固定种子 42),控制逐日 MLE 耗时。
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from scipy import stats as st
from scipy.optimize import minimize
from scipy.special import gammaln

from common import FIXED_PV, SEED

EPS = 1e-7                     # 伪观测下/上截断
MARGIN_CAP = 12000             # 边际 MLE 子样本上限(逐日拟合)
COP_CAP = 8000                 # copula MLE 子样本上限(逐日拟合)
COP_CANDS = ("indep", "gauss", "t", "clayton", "gumbel", "frank")
COP_NAME = {"indep": "独立 copula", "gauss": "Gaussian copula",
            "t": "t copula", "clayton": "Clayton copula",
            "gumbel": "Gumbel copula", "frank": "Frank copula"}

# 每族参数命名(输出列名用)
COP_PARAMS = {"indep": (), "gauss": ("rho",), "t": ("rho", "nu"),
              "clayton": ("theta",), "gumbel": ("theta",), "frank": ("theta",)}

PAIRS = {"price_load": ("电价残差 e_price", "负载残差 e_load"),
         "price_pv": ("电价残差 e_price", "光伏相对残差 r_pv")}


def subsample(x, cap, seed=SEED):
    """超过 cap 的样本按固定种子随机子抽样(逐日 MLE 降耗时,分布不偏)。"""
    if x.size <= cap:
        return x
    rng = np.random.default_rng(seed)
    return x[rng.choice(x.size, cap, replace=False)]


def fit_margin(fam, x):
    """边际族 MLE(族固定),返回 (args, loglik);子样本上限 MARGIN_CAP。"""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    x = subsample(x, MARGIN_CAP)
    dist = getattr(st, fam)
    res = dist.fit(x, **FIXED_PV.get(fam, {}))
    args = tuple(float(v) for v in res)
    return args, float(dist.logpdf(x, *args).sum())


def pseudo_obs(x, fam, args):
    """参数化伪观测 u = F(x; args),截断到 [EPS, 1-EPS]。"""
    dist = getattr(st, fam)
    u = dist.cdf(np.asarray(x, float), *args)
    return np.clip(u, EPS, 1.0 - EPS)


# ---------------- copula log 密度 ----------------
def logc_indep(u, v, *pars):
    return np.zeros_like(np.asarray(u, float))


def logc_gauss(u, v, rho):
    z = st.norm.ppf(u)
    w = st.norm.ppf(v)
    r2 = rho * rho
    return (-0.5 * np.log1p(-r2)
            - (r2 * (z * z + w * w) - 2.0 * rho * z * w) / (2.0 * (1.0 - r2)))


def _t_logpdf1(x, nu):
    return st.t.logpdf(x, nu)


def logc_t(u, v, rho, nu):
    z = st.t.ppf(u, nu)
    w = st.t.ppf(v, nu)
    q = 1.0 + (z * z - 2.0 * rho * z * w + w * w) / (nu * (1.0 - rho * rho))
    lf2 = (gammaln((nu + 2) / 2) - gammaln(nu / 2)
           - np.log(nu * np.pi) - 0.5 * np.log1p(-rho * rho)
           - (nu + 2) / 2 * np.log(q))
    return lf2 - _t_logpdf1(z, nu) - _t_logpdf1(w, nu)


def logc_clayton(u, v, theta):
    return (np.log1p(theta) - (1 + theta) * (np.log(u) + np.log(v))
            - (2 + 1 / theta) * np.log(u ** (-theta) + v ** (-theta) - 1))


def logc_gumbel(u, v, theta):
    lu, lv = -np.log(u), -np.log(v)
    s = lu ** theta + lv ** theta
    C = np.exp(-s ** (1 / theta))
    return (np.log(C) - np.log(u) - np.log(v)
            + (theta - 1) * (np.log(lu) + np.log(lv))
            + (2 / theta - 2) * np.log(s)
            + np.log(theta - 1 + s ** (-1 / theta)))


def logc_frank(u, v, theta):
    a = np.expm1(-theta * u)
    b = np.expm1(-theta * v)
    d = np.expm1(-theta)
    den = d + a * b
    # 分子三因子 (theta)*(1-e^-th)*(1-e^-thu)*(1-e^-thv) 在 theta<0 时同为负,
    # 乘积为正,log 内取绝对值;den² 恒正
    return (np.log(abs(theta)) + np.log(abs(-d)) + np.log(np.abs(1 + a))
            + np.log(np.abs(1 + b)) - 2.0 * np.log(np.abs(den)))


_LOGC = {"indep": logc_indep, "gauss": logc_gauss, "t": logc_t,
         "clayton": logc_clayton, "gumbel": logc_gumbel, "frank": logc_frank}


def _t_init(u, v):
    """t/gauss copula 初值:normal scores 相关 + nu=8。"""
    z = st.norm.ppf(u)
    w = st.norm.ppf(v)
    if z.std() < 1e-12 or w.std() < 1e-12:
        return 0.0
    r = float(np.corrcoef(z, w)[0, 1])
    return float(np.clip(r, -0.9, 0.9))


def fit_copula(fam, u, v, warm=None):
    """指定 copula 族 MLE,返回 (params dict, loglik)。

    gauss 的 rho 有闭式 MLE(= normal scores 相关系数);其余数值优化,
    warm 提供前一日参数作初值(逐日顺序拟合加速)。
    """
    u = np.clip(np.asarray(u, float), EPS, 1 - EPS)
    v = np.clip(np.asarray(v, float), EPS, 1 - EPS)
    m = np.isfinite(u) & np.isfinite(v)
    u, v = u[m], v[m]
    sub = subsample(np.arange(u.size), COP_CAP)
    us, vs = u[sub], v[sub]
    warm = warm or {}
    if fam == "indep":
        return {}, 0.0
    if fam == "gauss":
        rho = _t_init(us, vs)
        return {"rho": float(rho)}, float(logc_gauss(us, vs, rho).sum())
    if fam == "t":
        r0 = float(warm.get("rho", _t_init(us, vs)))
        nu0 = float(warm.get("nu", 8.0))
        r0 = float(np.clip(r0, -0.9, 0.9))
        nu0 = float(np.clip(nu0, 3.0, 90.0))

        def neg(p):
            r, nu = p
            if abs(r) >= 0.98 or nu < 2.5:
                return 1e10
            val = logc_t(us, vs, r, nu)
            return -float(val.sum()) if np.isfinite(val).all() else 1e10

        res = minimize(neg, x0=[r0, nu0], method="Nelder-Mead",
                       options={"xatol": 1e-3, "fatol": 1e-2, "maxiter": 300})
        r, nu = float(res.x[0]), float(res.x[1])
        r = float(np.clip(r, -0.95, 0.95))
        nu = float(np.clip(nu, 2.5, 100.0))
        ll = float(logc_t(us, vs, r, nu).sum())
        return {"rho": r, "nu": nu}, ll
    if fam in ("clayton", "gumbel", "frank"):
        tau = float(st.kendalltau(us, vs)[0])
        if fam == "clayton":
            x0 = float(np.clip(2 * max(tau, 0.05) / (1 - max(tau, 0.05)), 0.1, 10))
            bnds = (0.02, 28.0)
        elif fam == "gumbel":
            x0 = float(np.clip(1 / (1 - min(abs(tau), 0.9)), 1.1, 10))
            bnds = (1.02, 15.0)
        else:
            if "theta" in warm:
                x0 = float(np.clip(warm["theta"], -18, 18))
            else:
                x0 = float(np.clip(6 * np.sign(tau if tau != 0 else 1),
                                   -18, 18))
            bnds = (-20.0, 20.0)

        def neg(p):
            th = p[0]
            val = _LOGC[fam](us, vs, th)
            return -float(val.sum()) if np.isfinite(val).all() else 1e10

        res = minimize(neg, x0=[x0], method="Nelder-Mead",
                       options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 400})
        th = float(np.clip(res.x[0], *bnds))
        if fam == "frank" and abs(th) < 0.02:
            th = 0.02 * np.sign(th if th != 0 else 1)
        ll = float(_LOGC[fam](us, vs, th).sum())
        return {"theta": float(th)}, ll
    raise ValueError(fam)


def kendall_tau_of(fam, params):
    """copula 参数 -> Kendall tau(闭式)。"""
    if fam == "indep":
        return 0.0
    if fam in ("gauss", "t"):
        return 2 / np.pi * np.arcsin(params["rho"])
    if fam == "clayton":
        return params["theta"] / (params["theta"] + 2)
    if fam == "gumbel":
        return 1 - 1 / params["theta"]
    if fam == "frank":
        from scipy.integrate import quad
        th = params["theta"]
        val, _ = quad(lambda s: s / np.expm1(s), 1e-12, abs(th), limit=200)
        D1 = val / abs(th)                     # Debye D1(|th|) in (0,1)
        tau_pos = 1 - 4 * (1 - D1) / abs(th)   # 正θ的 tau
        return float(np.sign(th) * tau_pos)    # tau(−θ)=−tau(θ)
    raise ValueError(fam)


def tail_dep(fam, params):
    """(下尾 lambda_L, 上尾 lambda_U) 闭式。"""
    if fam in ("indep", "gauss", "frank"):
        return 0.0, 0.0
    if fam == "t":
        r, nu = params["rho"], params["nu"]
        lam = 2 * st.t.cdf(-np.sqrt((nu + 1) * (1 - r) / (1 + r)), nu + 1)
        return float(lam), float(lam)
    if fam == "clayton":
        return float(2 ** (-1 / params["theta"])), 0.0
    if fam == "gumbel":
        return 0.0, float(2 - 2 ** (1 / params["theta"]))
    raise ValueError(fam)

