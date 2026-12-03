# -*- coding: utf-8 -*-
"""抽样校准冒烟:对 3 个检验日各抽 2000 情景,做样本外校准检查。

检查项(与 q4/验证报告同精神,轻量版):
 1. 实际负载/电价/光伏曲线落入情景 5%-95% 区间的时段比例(应接近 90%);
 2. 情景内逐段 corr(e_price^s, e_load^s) 与 corr(e_price^s, r_pv^s) 中位数
    (应复现 copula 的正/负相依,与经验 tau 同号);
 3. 独立性对照:同批情景若按秩打散 e_price,corr 应坍缩到 0(验证价格
    随行排序的价值,即"价格与缺口共动"确实被抽样保留)。
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import joint_sample
import q4_common as qc

CHECK_DAYS = ["2025-03-20", "2025-06-21", "2025-09-23", "2025-12-21"]
S = 2000


def main():
    adates, Lreal, Preal = qc.load_actuals()
    apos = {d: i for i, d in enumerate(adates)}
    pdates, Pact = qc.load_price_actual()
    ppos = {d: i for i, d in enumerate(pdates)}
    fdates, FL, FP, PP = qc.load_forecasts()
    fits = qc.load_joint(fdates)
    trn, _, _ = qc.trunc_ranges(fdates, FL, FP, PP)

    for ds in CHECK_DAYS:
        k = int(np.where(fdates == ds)[0][0])
        rng = np.random.default_rng(2026 * 1000 + k)
        out = joint_sample.sample_day(k, FL, FP, PP, fits, trn, S, rng)
        e_price = out["e_price"]
        e_load = out["e_load"]
        di, pi = apos[ds], ppos[ds]
        cov = 0.0
        for mat, act in [(FL[k][None, :] + e_load, Lreal[di]),
                         (PP[k][None, :] + e_price, Pact[pi])]:
            lo, hi = np.quantile(mat, 0.05, axis=0), np.quantile(mat, 0.95, axis=0)
            cov += float(np.mean((act >= lo) & (act <= hi)))
        act_pv = Preal[di]
        act_m = FP[k] >= qc.PV_THRES
        P = np.zeros_like(e_load)
        m = act_m
        P[:, m] = FP[k][None, m] * np.nan_to_num(out["rv"][:, m], nan=0.0)
        lo, hi = np.quantile(P[:, m], 0.05, axis=0), np.quantile(P[:, m], 0.95, axis=0)
        cov_pv = float(np.mean((act_pv[m] >= lo) & (act_pv[m] <= hi)))
        cov = cov / 2 * 144 / 144  # 前两项平均
        # 相依复现(逐段 Pearson 中位)
        c1 = np.median([np.corrcoef(e_price[:, t], e_load[:, t])[0, 1]
                        for t in range(qc.NT)])
        mv = out["rv"][:, m]
        c2 = np.nanmedian([np.corrcoef(e_price[:, m][:, j], mv[:, j])[0, 1]
                           for j in range(m.sum())])
        # 打散对照
        perm = np.argsort(rng.random((S, qc.NT)), axis=0)
        ep_shuf = np.take_along_axis(e_price, perm, axis=0)
        c0 = np.median([np.corrcoef(ep_shuf[:, t], e_load[:, t])[0, 1]
                        for t in range(qc.NT)])
        print(f"{ds}  覆盖率 负载/电价 {cov:.3f} 光伏 {cov_pv:.3f} | "
              f"corr(p,L)={c1:+.3f} corr(p,rpv)={c2:+.3f} 打散后 {c0:+.3f}")


if __name__ == "__main__":
    main()
