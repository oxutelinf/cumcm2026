# -*- coding: utf-8 -*-
"""问题4 步骤3b:联合分布抽样验证(设计文档 §五:校准/依赖复现/离散度)。

5 个检验日(优化期 pos 0/30/100/200/333)各抽 S=2000 三元情景,
种子 SeedSequence([42, di]),对当日实际曲线做样本外检验:

  校准    实际日因子 f^L / g^P / f^c 在抽样分布中的 PIT 位次应接近均匀;
          实际曲线落入情景 5%~95% 区间的时段占比应接近 90%(C/L/P);
  依赖    情景内 corr(c̄, L̄)(即 corr(f^c, f^L))与 corr(c̄, 光伏日电量)
          应复现历史估计;joint 复现、naive 坍缩到 0;
  离散度  情景日均价 SD 对比历史 f^c SD;joint 应接近,naive 应明显低估。

历史参考一律取严格过去且预报覆盖的扩展窗口(因果口径)。
产出 results/q4_joint_validation.csv/.json 与 figures/fig_q4_joint_*.png。
复现:python code/q4_step3_validate.py   (S=2000, 数秒)
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
Q4 = HERE.parent
sys.path.insert(0, str(HERE))
from q4_joint import (load_walk_q4, load_centers, sample_day_q4, PV_THRES)

RES = Q4 / "results"
FIG = Q4 / "figures"
FIG.mkdir(exist_ok=True)

_cand = [Q4 / "data", Q4.parent / "data"]
ATT = next(p for p in _cand if (p / "附件2.xlsx").exists())

S = 2000
TEST_POS = [0, 30, 100, 200, 333]


def pit(sample, actual):
    """实际值在抽样分布中的位次 [0,1](并列取中点)。"""
    s = np.asarray(sample, float)
    return float(((s < actual).sum() + 0.5 * (s == actual).sum()) / s.size)


def cov95(sample2d, actual1d):
    """逐时段 5%~95% 区间覆盖占比。"""
    lo, hi = np.percentile(sample2d, [5, 95], axis=0)
    return float(((actual1d >= lo) & (actual1d <= hi)).mean())


def main():
    ld = pd.read_excel(ATT / "附件2.xlsx", sheet_name="小区负载")
    pv = pd.read_excel(ATT / "附件2.xlsx", sheet_name="光伏发电实际功率")
    pr = pd.read_excel(ATT / "附件4.xlsx")
    dates_a = pd.to_datetime(ld.iloc[:, 0]).dt.strftime("%Y-%m-%d").to_numpy()
    L = ld.iloc[:, 1:].to_numpy(float)
    P = pv.iloc[:, 1:].to_numpy(float)
    C = pr.iloc[:, 1:].to_numpy(float)

    dates, FL, FP, FC = load_centers(RES)
    wfq = load_walk_q4(RES)

    # 扩展预报全表(历史窗口映射用)
    ext_idx = {}
    for nm, fn in (("FL", "q2_pred_rf_ext_load.csv"),
                   ("FP", "q2_pred_rf_ext_pv.csv"),
                   ("FC", "q4_forecasts_price_ext.csv")):
        df = pd.read_csv(RES / fn, index_col=0)
        d = pd.to_datetime(df.index.astype(str)).strftime("%Y-%m-%d")
        ext_idx[nm] = {v: i for i, v in enumerate(d)}
    FLx = pd.read_csv(RES / "q2_pred_rf_ext_load.csv", index_col=0).to_numpy(float)
    FPx = pd.read_csv(RES / "q2_pred_rf_ext_pv.csv", index_col=0).to_numpy(float)
    FCx = pd.read_csv(RES / "q4_forecasts_price_ext.csv", index_col=0).to_numpy(float)

    rows = []
    for pos in TEST_POS:
        di = pos + 31
        date = str(dates[pos])
        fd = wfq[pos]

        # 严格过去 + 预报覆盖 的历史窗口
        cal = np.array([i for i in range(di) if str(dates_a[i]) in ext_idx["FL"]])
        ext = np.array([ext_idx["FL"][str(dates_a[i])] for i in cal])
        eL = L[cal] - FLx[ext]
        eC = C[cal] - FCx[ext]
        fL_h = eL.mean(1)
        fC_h = eC.mean(1)
        m_act = FPx[ext] >= PV_THRES
        num = np.where(m_act, P[cal], 0.0).sum(1)
        den = np.where(m_act, FPx[ext], 0.0).sum(1)
        ok = den > 1e-6
        gP_h = num[ok] / den[ok] - 1.0
        cbar_h = C[cal].mean(1)
        pvE_h = num[ok]
        hist = {"sd_fL": float(fL_h.std(ddof=1)),
                "sd_fC": float(fC_h.std(ddof=1)),
                "sd_gP": float(gP_h.std(ddof=1)),
                "corr_fC_fL": float(np.corrcoef(fC_h, fL_h)[0, 1]),
                "corr_cbar_pvE": float(np.corrcoef(cbar_h[ok], pvE_h)[0, 1]),
                "n_hist": int(cal.size)}
        rows.append({"date": date, "pos": pos, "mode": "hist", **hist,
                     "pit_fL": None, "pit_gP": None, "pit_fC": None,
                     "cov_C": None, "cov_L": None, "cov_P": None,
                     "sd_cbar": None})

        # 当日实际日因子
        fL_d = float((L[di] - FL[pos]).mean())
        fC_d = float((C[di] - FC[pos]).mean())
        m_d = FP[pos] >= PV_THRES
        gP_d = (float(P[di][m_d].sum() / max(FP[pos][m_d].sum(), 1e-9)) - 1.0
                if m_d.sum() > 0 else None)

        # 抽样:joint 与 naive 同种子,(L,P) 逐位一致
        Cj, Lj, Pj, (fL_s, gP_s, fc_s) = sample_day_q4(
            pos, FL, FP, FC, wfq, S,
            np.random.default_rng(np.random.SeedSequence([42, di])),
            "joint", want_factors=True)
        Cn, Ln, Pn = sample_day_q4(
            pos, FL, FP, FC, wfq, S,
            np.random.default_rng(np.random.SeedSequence([42, di])), "naive")
        assert (Ln == Lj).all() and (Pn == Pj).all(), "naive 基线 (L,P) 不一致"

        for mode, Cm in (("joint", Cj), ("naive", Cn)):
            cbar_s = Cm.mean(1)
            Lbar_s = Lj.mean(1)
            pvE_s = Pj.sum(1)
            rows.append({
                "date": date, "pos": pos, "mode": mode,
                "pit_fL": None if mode == "naive" else pit(fL_s, fL_d),
                "pit_gP": None if (mode == "naive" or gP_d is None)
                          else pit(gP_s, gP_d),
                "pit_fC": pit(cbar_s - FC[pos].mean(), fC_d),
                "cov_C": cov95(Cm, C[di]),
                "cov_L": cov95(Lj, L[di]),
                "cov_P": cov95(Pj, P[di]),
                "sd_cbar": float(cbar_s.std(ddof=1)),
                "corr_fC_fL": float(np.corrcoef(cbar_s, Lbar_s)[0, 1]),
                "corr_cbar_pvE": float(np.corrcoef(cbar_s, pvE_s)[0, 1])})

        # joint 抽样日因子 SD(设计文档口径)
        rows.append({"date": date, "pos": pos, "mode": "joint_factor",
                     "sd_fC": float(fc_s.std(ddof=1)),
                     "sd_fL": float(fL_s.std(ddof=1)),
                     "sd_gP": float(gP_s.std(ddof=1))})

    df = pd.DataFrame(rows)
    df.to_csv(RES / "q4_joint_validation.csv", index=False,
              encoding="utf-8-sig")

    # ---------- 汇总 ----------
    jr = df[(df["mode"] == "joint")]
    nr = df[(df["mode"] == "naive")]
    hr = df[(df["mode"] == "hist")]
    jf = df[(df["mode"] == "joint_factor")]
    summary = {
        "S": S, "test_dates": [str(dates[p]) for p in TEST_POS],
        "pit_fC_joint": jr["pit_fC"].tolist(),
        "pit_fC_naive": nr["pit_fC"].tolist(),
        "pit_fL": jr["pit_fL"].tolist(), "pit_gP": jr["pit_gP"].tolist(),
        "cov_C_joint": jr["cov_C"].tolist(),
        "cov_C_naive": nr["cov_C"].tolist(),
        "cov_L": jr["cov_L"].tolist(), "cov_P": jr["cov_P"].tolist(),
        "sd_fC_hist": hr["sd_fC"].tolist(),
        "sd_fC_joint": jf["sd_fC"].tolist(),
        "sd_fC_naive": nr["sd_cbar"].tolist(),
        "corr_fC_fL_hist": hr["corr_fC_fL"].tolist(),
        "corr_fC_fL_joint": jr["corr_fC_fL"].tolist(),
        "corr_fC_fL_naive": nr["corr_fC_fL"].tolist(),
        "corr_cbar_pvE_hist": hr["corr_cbar_pvE"].tolist(),
        "corr_cbar_pvE_joint": jr["corr_cbar_pvE"].tolist(),
        "corr_cbar_pvE_naive": nr["corr_cbar_pvE"].tolist(),
    }
    with open(RES / "q4_joint_validation.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    # ---------- 图 1:PIT 位次 ----------
    labels = [d[5:] for d in summary["test_dates"]]
    x = np.arange(5)
    w = 0.2
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.bar(x - 1.5 * w, summary["pit_fL"], w, label="$f^L$", color="0.55")
    ax.bar(x - 0.5 * w, summary["pit_gP"], w, label="$g^P$", color="0.75")
    ax.bar(x + 0.5 * w, summary["pit_fC_joint"], w, label="$f^c$ joint",
           color="0.15")
    ax.bar(x + 1.5 * w, summary["pit_fC_naive"], w, label="$f^c$ naive",
           facecolor="white", edgecolor="0.15", hatch="//", linewidth=0.8)
    ax.axhspan(0.05, 0.95, color="0.9", zorder=0)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("实际日因子 PIT 位次")
    ax.set_title("联合分布校准:实际值在抽样分布中的位次(S=2000)")
    ax.legend(ncol=4, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(FIG / "fig_q4_joint_pit.png", dpi=200)
    plt.close(fig)

    # ---------- 图 2:电价情景 spaghetti(检验日 pos=100) ----------
    k = 100
    di = k + 31
    Ck, _, _ = sample_day_q4(
        k, FL, FP, FC, wfq, S,
        np.random.default_rng(np.random.SeedSequence([42, di])), "joint")
    t = np.arange(144) / 6.0
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for s in range(100):
        ax.plot(t, Ck[s], color="0.7", lw=0.4, alpha=0.5)
    ax.plot(t, C[di], color="black", lw=1.4, label="实际")
    ax.plot(t, FC[k], color="black", lw=1.0, ls="--", label="点预报")
    ax.set_xlabel("时刻 (h)")
    ax.set_ylabel("电价 (元/kWh)")
    ax.set_title(f"联合抽样电价情景 100 条({dates[k]},灰)与实际曲线(黑)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_q4_joint_spaghetti.png", dpi=200)
    plt.close(fig)

    # ---------- 图 3:依赖复现 ----------
    m1 = [np.mean(summary["corr_fC_fL_hist"]),
          np.mean(summary["corr_fC_fL_joint"]),
          np.mean(summary["corr_fC_fL_naive"])]
    m2 = [np.mean(summary["corr_cbar_pvE_hist"]),
          np.mean(summary["corr_cbar_pvE_joint"]),
          np.mean(summary["corr_cbar_pvE_naive"])]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    x = np.arange(2)
    w = 0.24
    for i, (lab, col, h) in enumerate((("历史", "0.35", 0),
                                       ("joint", "0.6", 1),
                                       ("naive", "0.85", 2))):
        vals = [m1[i], m2[i]]
        ax.bar(x + (i - 1) * w, vals, w, label=lab,
               color=col, hatch="" if i < 2 else "//",
               edgecolor="0.2" if i == 2 else col, linewidth=0.8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, ["corr($f^c$, $f^L$)", "corr(日均价, 光伏日电量)"])
    ax.set_ylabel("相关系数(5 检验日均值)")
    ax.set_title("依赖复现:joint 复现历史相关,naive 坍缩到 0")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_q4_joint_depend.png", dpi=200)
    plt.close(fig)

    print(json.dumps({k: (round(float(np.mean(v)), 4)
                          if isinstance(v, list) and v else v)
                      for k, v in summary.items()
                      if k not in ("test_dates",)}, ensure_ascii=False,
                     indent=1, default=float))
    print("图 3 张 -> figures/, 数值 -> results/q4_joint_validation.csv/.json")


if __name__ == "__main__":
    main()
