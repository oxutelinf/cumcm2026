# -*- coding: utf-8 -*-
"""问题4 步骤3a:联合分布抽样器(三层结构,详见 Q4联合分布建模.md)。

sample_day_q4(k, FL, FP, FC, wfq, S, rng, mode) -> (C, L, P) 各 (S,144):
  mode="joint" 电价条件化:日因子层 f^c|(f^L,g^P) + 时段层 r^c|(r^L,e^P),
               全部结构读 walk_fits_q4.npz 第 k 天缓存(逐日因果拟合);
  mode="naive" 独立基线:电价与负载/光伏无关,逐小时块从 e^c 边际独立抽,
               无日因子(独立性检验否决的抽法,作对照)。

负载/光伏抽样协议与 step2_solve.sample_day 同构(小时块加性/相对误差,
u 截断 [1e-6,1-1e-6],历史极差截断),在此基础上加两层协调:
  负载时段残差全天重定心,日因子严格等于抽取值;
  光伏情景日电量按活跃段重定心到日因子 (1+g^P)。
电价时段残差含条件均值与噪声,全天重定心,日级信息只由 f^c 携带(防双计)。

抽样次序固定:L1 因子 -> 负载 24 块 -> 光伏 24 块 -> 光伏重定心 -> 电价 24 块。
同一种子下 joint 与 naive 的 (L,P) 情景逐位一致,电价机制不同,可作对照。
"""
import numpy as np
import pandas as pd
from scipy import stats as st

NT = 144
PV_THRES = 50.0
U_LO, U_HI = 1e-6, 1 - 1e-6


def load_walk_q4(res_dir):
    """读缓存 -> list[334] 逐日 dict。"""
    p = res_dir / "walk_fits_q4.npz"
    return list(np.load(p, allow_pickle=True)["days"])


def load_centers(res_dir):
    """-> dates(334,), FL/FP(334,144) 优化期中心, FC(334,144) 电价中心。

    扩展预报自 2025-01-09 起,优化期中心按日期取 2025-02-01 起的 334 行;
    FC 在电价扩展预报中按日期同行对齐。
    """
    fl = pd.read_csv(res_dir / "q2_pred_rf_ext_load.csv", index_col=0)
    fp = pd.read_csv(res_dir / "q2_pred_rf_ext_pv.csv", index_col=0)
    fc = pd.read_csv(res_dir / "q4_forecasts_price_ext.csv", index_col=0)
    dfl = pd.to_datetime(fl.index.astype(str)).strftime("%Y-%m-%d")
    dfc = pd.to_datetime(fc.index.astype(str)).strftime("%Y-%m-%d")
    i0 = int(np.where(dfl == "2025-02-01")[0][0])
    assert dfc[i0] == "2025-02-01", "电价预报未覆盖优化期首日"
    pos = {d: i for i, d in enumerate(dfc)}
    sel = [pos[d] for d in dfl[i0:]]
    return (np.asarray(dfl[i0:]), fl.to_numpy(float)[i0:],
            fp.to_numpy(float)[i0:], fc.to_numpy(float)[sel])


def _ppf(fit, size, rng):
    """族 ppf 抽样,u 截断 + 历史极差截断。"""
    u = np.clip(rng.random(size), U_LO, U_HI)
    x = getattr(st, fit["family"]).ppf(u, *fit["args"])
    return np.clip(x, fit["lo"], fit["hi"])


def _pv_ppf(fit, size, rng):
    """光伏相对误差:param 族 / ecdf 插值(与 step2_solve 同法)。"""
    if fit.get("method") == "zero":
        return None
    u = np.clip(rng.random(size), U_LO, U_HI)
    if fit.get("method") == "ecdf":
        srt = np.asarray(fit["samples"])
        r = np.interp(u, (np.arange(srt.size) + 0.5) / srt.size, srt)
    else:
        r = getattr(st, fit["family"]).ppf(u, *fit["args"])
    return np.maximum(r, 0.0)


def _day_factors(fd, S, rng):
    """L1:抽 f^L, g^P,条件得 f^c。"""
    fL = _ppf(fd["fL"], S, rng)
    gP = _ppf(fd["gP"], S, rng)
    b0, bL, bP = fd["fc"]["beta"]
    fc = b0 + bL * fL + bP * gP + _ppf(fd["fc"]["resid"], S, rng)
    return fL, gP, fc


def _draw_LP(fd, FL, FP, fL, gP, S, rng):
    """负载与光伏情景(两层协调后)。"""
    rL = np.concatenate([_ppf(fd["loadblk"][h], (S, 6), rng)
                         for h in range(24)], axis=1)
    rL -= rL.mean(1, keepdims=True)              # 日内重定心
    L = np.maximum(0.0, FL[None, :] + fL[:, None] + rL)

    P = np.zeros((S, NT))
    act = (FP >= PV_THRES)[None, :]
    for h in range(24):
        cols = slice(h * 6, (h + 1) * 6)
        r = _pv_ppf(fd["pv"][h], (S, 6), rng)
        if r is None:
            continue
        P[:, cols] = np.where(act[:, cols],
                              np.maximum(0.0, FP[None, cols] * r), 0.0)
    totF = float(np.where(act, FP, 0.0).sum())
    totP = P.sum(1)
    scale = np.where(totP > 1e-9, (1.0 + gP) * totF / np.maximum(totP, 1e-9),
                     1.0)
    P = np.maximum(0.0, P * scale[:, None])
    return L, P, rL


def _price_joint(fd, FC, rL, P, FP, fc, S, rng):
    """电价条件化:时段层 r^c|(r^L,e^P) + 日因子,全天重定心。"""
    rC = np.empty((S, NT))
    for h in range(24):
        cols = slice(h * 6, (h + 1) * 6)
        pb = fd["priceblk"][h]
        a, gL, gP_ = pb["beta"]
        eP = P[:, cols] - FP[None, cols]
        mean = a + gL * rL[:, cols] + gP_ * eP
        rC[:, cols] = mean + _ppf(pb["resid"], (S, 6), rng)
    rC -= rC.mean(1, keepdims=True)
    return np.maximum(0.0, FC[None, :] + fc[:, None] + rC)


def _price_naive(fd, FC, S, rng):
    """独立基线:逐块从 e^c 边际独立抽,无日因子、无条件化。"""
    rC = np.concatenate([_ppf(fd["ecblk"][h], (S, 6), rng)
                         for h in range(24)], axis=1)
    return np.maximum(0.0, FC[None, :] + rC)


def sample_day_q4(k, FL, FP, FC, wfq, S, rng, mode="joint",
                  want_factors=False):
    """第 k 优化日 S 个三元情景组。(L,P) 与 mode 无关(同种子逐位一致)。

    want_factors=True 时附返回抽取的日因子 (fL, gP, fc),各 (S,)。
    """
    fd = wfq[k]
    fL, gP, fc = _day_factors(fd, S, rng)
    L, P, rL = _draw_LP(fd, FL[k], FP[k], fL, gP, S, rng)
    if mode == "joint":
        C = _price_joint(fd, FC[k], rL, P, FP[k], fc, S, rng)
    elif mode == "naive":
        C = _price_naive(fd, FC[k], S, rng)
    else:
        raise ValueError(mode)
    if want_factors:
        return C, L, P, (fL, gP, fc)
    return C, L, P
