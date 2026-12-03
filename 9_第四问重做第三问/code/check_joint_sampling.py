# -*- coding: utf-8 -*-
"""联合抽样器检验:tau 复现 / 边际对齐 / 负价比例 / 加权 knots 支持性。

检验日(优化期首、春分邻近、夏至、秋分邻近、冬至邻近):2025-02-01、03-03、
06-21、09-23、12-21,各 epoch=0 抽 2000 情景。检验项:
- pair1 经验 tau(e_price,e_load) 段级配对 vs joint_daily_params.csv 闭式 tau;
- pair2 经验 tau(e_price,r_pv) ml 源活跃段 vs 闭式 tau(diag 取真实 R);
- 边际对齐:e_price 逐小时残差 KS vs 单元 CDF(参数族/ecdf);e_load 情景
  残差中位数 vs 单元 mu(max(0,·) 截断使均值有偏,取中位数稳健);
- 负价比例:C 被截 0 的段占比(预期 ≈0);
- indep 消融对照:三秩独立时两对经验 tau 应 ≈0(边际不变);
- 加权 knots 支持性:随机 z 下 f_exact(z) >= max_j(A_j - B_j z) 逐段成立。
输出 results/联合抽样检验.csv,全部通过时打印 PASS。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q43_common as q                                        # noqa: E402

RES = q.RES
DAYS = ["2025-02-01", "2025-03-03", "2025-06-21", "2025-09-23", "2025-12-21"]
S = 2000
KNOT_DAY = 140            # knots 支持性检验日
KNOT_SEGS = [12, 50, 88, 130]


def unit_cdf_ks(fit, x):
    """排序样本 x 对单元分布的 KS 统计量(参数族解析 CDF / ecdf 插值)。"""
    x = np.sort(np.asarray(x, float))
    if x.size == 0:
        return 0.0
    if fit.get("method") == "zero":
        return float(np.max(np.abs(x)))
    if fit.get("method") == "ecdf":
        srt = np.asarray(fit["samples"])
        F = np.interp(x, srt, (np.arange(srt.size) + 1) / srt.size)
    else:
        dist = st.t if fit["family"] == "t" else getattr(st, fit["family"])
        F = dist.cdf(np.clip(x, fit["lo"], fit["hi"]), *fit["args"])
    return float(np.max(np.abs(F - np.arange(1, x.size + 1) / (x.size + 1))))


def check_day(day_k, ctx, jp, rng, scen="joint"):
    """单日 epoch=0 抽样检验,返回一行 dict。"""
    Ns, Cs, dg = q.sample_joint(day_k, 0, ctx, S, rng, scen=scen, diag=True)
    L, G, R = dg["L"], dg["G"], dg["R"]
    fPd = ctx["dfits"][str(ctx["fdates"][day_k])]
    hcols = ctx["hcols"]
    FL = ctx["FL"][day_k]
    Chat = ctx["Chat"][day_k]

    # pair1 tau:e_price 残差 vs e_load 残差(段级配对)
    ep2 = Cs - Chat
    tau1 = st.kendalltau(ep2.ravel(), (L - FL).ravel()).statistic

    # pair2 tau:e_price 残差 vs r_pv(ml 源活跃段,diag 真实 R)
    m = np.isfinite(R)
    tau2 = st.kendalltau(ep2[m], R[m]).statistic

    # 边际:e_price 逐小时残差 KS;e_load 残差中位数;r_pv 活跃段均值
    ks_max, med_diff = 0.0, 0.0
    rpv_mus = []
    for h in range(24):
        ks_max = max(ks_max,
                     unit_cdf_ks(fPd["e_price"][h], (Cs[:, hcols[h]]
                                                     - Chat[hcols[h]]).ravel()))
        fL = ctx["walk"][day_k]["load"][h]
        mu_l = fL["args"][1] if fL.get("method") == "param" else (
            float(np.mean(fL["samples"])) if fL.get("method") == "ecdf" else 0.0)
        med_diff = max(med_diff, abs(np.median(L[:, hcols[h]] - FL[hcols[h]])
                                     - mu_l))
        fP = ctx["walk"][day_k]["pv"][h]
        if fP.get("method") == "param":
            rpv_mus.append(fP["args"][0])
    rpv_mu_diff = float(np.nanmean(np.where(m, R, np.nan)) - np.mean(rpv_mus)) \
        if rpv_mus else np.nan

    neg = float((Cs <= 1e-12).mean())
    return {"date": str(ctx["fdates"][day_k]), "scen": scen, "S": S,
            "tau_emp_PL": round(tau1, 4), "tau_cop_PL": round(jp["price_load"]["tau"], 4),
            "tau_emp_PP": round(tau2, 4), "tau_cop_PP": round(jp["price_pv"]["tau"], 4),
            "ep_ks_max": round(ks_max, 4), "eload_med_diff_max": round(med_diff, 2),
            "rpv_mu_diff": round(rpv_mu_diff, 4), "zero_price_share": round(neg, 5)}


def check_knots_support(ctx, rng):
    """加权 knots 支持性:f_exact(z) >= max_j(A_j - B_j z)(违反 = pl-fe > 0)。

    z 取随机点(严格不等式,间隙大)与 knot 自身(应取等,仅浮点误差)。
    """
    Ns, Cs = q.sample_joint(KNOT_DAY, 0, ctx, 300, rng)
    Ns, Cs = q._sort_with_rider(Ns, Cs)
    A, B = q.knots_from_sorted_w(Ns, Cs)
    worst = 0.0
    zs = list(rng.uniform(-2000, 8000, 30))
    zs += [float(Ns[j, s]) for j, s in zip((0, 50, 150, 299),
                                           KNOT_SEGS)]      # knot 处应取等
    for z in zs:
        fe = (Cs * np.maximum(0.0, Ns - z)).sum(axis=0)
        pl = (A - B * z).max(axis=0)          # 全部支线的上包络(逐段)
        worst = max(worst, float((pl - fe).max() / max(1.0, abs(fe).max())))
    return worst


def main():
    ctx = q.build_ctx()
    fd = list(ctx["fdates"])
    rows = []
    for d in DAYS:
        day_k = fd.index(d)
        jp = ctx["joint"][d]
        rng = np.random.default_rng(1000 + day_k)
        rows.append(check_day(day_k, ctx, jp, rng, "joint"))
        rows.append(check_day(day_k, ctx, jp, rng, "indep"))
    worst_knot = check_knots_support(ctx, np.random.default_rng(99))
    df = pd.DataFrame(rows)
    out = RES / "联合抽样检验.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(df.to_string(index=False))
    print(f"knots 支持性最大相对违反: {worst_knot:.3e}")

    ok = True
    for _, r in df[df["scen"] == "joint"].iterrows():
        ok &= abs(r["tau_emp_PL"] - r["tau_cop_PL"]) <= 0.06
        ok &= abs(r["tau_emp_PP"] - r["tau_cop_PP"]) <= 0.08
        ok &= r["ep_ks_max"] <= 0.05
        ok &= r["zero_price_share"] <= 0.02
    for _, r in df[df["scen"] == "indep"].iterrows():
        ok &= abs(r["tau_emp_PL"]) <= 0.03 and abs(r["tau_emp_PP"]) <= 0.03
    ok &= worst_knot <= 1e-9
    print("PASS" if ok else "FAIL", "->", out)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
