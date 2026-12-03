# -*- coding: utf-8 -*-
"""残差及分布 包公共件:路径、三变量残差构造、族拟合约定、SCI 风格。

口径(与 q2/walk_fits.py、q4/walk_fits_q4.py 逐条对齐):
- 残差在 10 分钟段级构造,拟合时逐小时 6 段池化:
  负载 e = 实际 − 预报 (kW);电价 e = 实际 − 预报 (元/kWh);
  光伏 r = 实际/预报,段预报 >= 50 kW 活跃段,下限 1e-3,非活跃段记 nan;
- 严格因果:拟合第 t 天只用日历上严格早于 t 的预报覆盖日(2025-01-09 起),
  即 t-1 日及之前的残差;
- 族集:加性残差 {norm, laplace, logistic, t}(与 walk_fits_q4.FAMS 同);
  光伏相对残差 {gamma, weibull_min, lognorm, norm},前三族 floc=0,
  单元样本 n<30 转 ecdf,无样本记 zero(与 walk_fits.fit_pv_q2 同);
- 拟合单元 = (日, 小时):该小时 6 段 x 全部过去日,与 walk_fits 同;
- 族由第一个月(1/9-1/31)残差 AIC 选型一次定死,逐日只重估参数。
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[1]          # 残差及分布/
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
DATA = ROOT / "data"                                # 附件副本(打包时自足化,内容与原件逐位一致)
ATT2 = DATA / "附件2.xlsx"
ATT4 = DATA / "附件4.xlsx"

SEED = 42
PV_THRES = 50.0
PV_FLOOR = 1e-3
ECDF_MIN = 30
# 加性残差四族 / 光伏相对残差四族(前三族固定 floc=0)
FAMS_ADD = ("norm", "laplace", "logistic", "t")
FAMS_PV = ("gamma", "weibull_min", "lognorm", "norm")
FIXED_PV = {"gamma": {"floc": 0}, "weibull_min": {"floc": 0},
            "lognorm": {"floc": 0}}

# 各族参数命名(scipy .fit 返回顺序)与列名映射
FAM_PARAMS = {
    "norm": ("mu", "sigma"), "laplace": ("mu", "sigma"),
    "logistic": ("mu", "sigma"), "t": ("df", "mu", "sigma"),
    "gamma": ("shape", "mu", "sigma"), "weibull_min": ("shape", "mu", "sigma"),
    "lognorm": ("shape", "mu", "sigma"),
}

# Okabe-Ito(校验图用);演化图另用 q1 家族浅蓝/砖红
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9",
      "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2",
      "verm": "#D55E00", "purple": "#CC79A7"}
BLUE, RED = "#5B8DB8", "#B5493B"                    # q1 图家族:浅蓝/砖红
PURPLE = "#8067AF"                                  # 第三参数色(ν 面板)

VARS = {"e_load": ("负载残差", "kW", FAMS_ADD),
        "e_price": ("电价残差", "元/kWh", FAMS_ADD),
        "r_pv": ("光伏相对残差", "实际/预报", FAMS_PV)}


def setup_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
        "font.size": 10.5,
        "axes.titlesize": 11.0,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "figure.dpi": 110,
        "savefig.dpi": 300,
    })
    return plt


def save_fig(fig, name):
    """png(300dpi) + pdf 双格式落盘 figures/,并关闭 figure。"""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")
    fig.savefig(FIGURES / f"{name}.pdf")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"  图已落盘: figures/{name}.png/.pdf", flush=True)


def _tod_key(c):
    """附件4 列头排序键:'0:00(+1)'=段 t=143(24:00),其余 time 直接换秒。"""
    if isinstance(c, str):
        assert c.replace("+1", "").strip() == "0:00", c
        return 86400
    return c.hour * 3600 + c.minute * 60 + getattr(c, "second", 0)


def _read_144(path):
    """读 365x144 表(首列日期,其余 144 个时刻列按段序排列)。"""
    df = pd.read_excel(path)
    cols = list(df.columns[1:])
    order = np.argsort([_tod_key(c) for c in cols])
    cols = [cols[i] for i in order]
    dates = pd.to_datetime(df.iloc[:, 0]).dt.strftime("%Y-%m-%d").to_numpy()
    return dates, df[cols].to_numpy(float)


def load_actuals():
    """附件2 实际负载/光伏 (365,144) kW + 日期列表。"""
    ld = pd.read_excel(ATT2, sheet_name="小区负载")
    pv = pd.read_excel(ATT2, sheet_name="光伏发电实际功率")
    dates = pd.to_datetime(ld.iloc[:, 0]).dt.strftime("%Y-%m-%d").to_numpy()
    assert (dates == pd.to_datetime(pv.iloc[:, 0]).dt.strftime(
        "%Y-%m-%d").to_numpy()).all()
    return dates, ld.iloc[:, 1:].to_numpy(float), pv.iloc[:, 1:].to_numpy(float)


def load_price_actual():
    """附件4 实际电价 (365,144) 元/kWh + 日期列表。"""
    dates, P = _read_144(ATT4)
    assert np.isfinite(P).all(), "附件4 存在缺失电价"
    return dates, P


def read_preds():
    """本包 results/ 下的三份 RF 预测(step1_collect.py 复制), (357,144)。"""
    FL = pd.read_csv(RESULTS / "q2_pred_rf_ext_load.csv", index_col=0)
    FP = pd.read_csv(RESULTS / "q2_pred_rf_ext_pv.csv", index_col=0)
    PP = pd.read_csv(RESULTS / "q4_forecasts_price_ext.csv", index_col=0)
    dts = pd.to_datetime(FL.index).strftime("%Y-%m-%d").to_numpy()
    assert (dts == pd.to_datetime(FP.index).strftime(
        "%Y-%m-%d").to_numpy()).all(), "负载/光伏预报日期不一致"
    assert (dts == pd.to_datetime(PP.index).strftime(
        "%Y-%m-%d").to_numpy()).all(), "负载与电价预报日期不一致"
    return dts, FL.to_numpy(float), FP.to_numpy(float), PP.to_numpy(float)


def date_pos(dates_all, dts_sub):
    """子序列日期在 365 天日历中的行索引。"""
    pos = {d: i for i, d in enumerate(dates_all)}
    return np.array([pos[d] for d in dts_sub])


def resid_slots():
    """三变量段级残差 (357,144):e_load, r_pv(非活跃=nan), e_price。

    r_pv 下限 1e-3(walk_fits 同);e = 实际 − 预报。
    """
    adates, L, G = load_actuals()
    _, P = load_price_actual()
    dts, FLx, FPx, PPx = read_preds()
    rows = date_pos(adates, dts)
    e_load = L[rows] - FLx
    active = FPx >= PV_THRES
    with np.errstate(divide="ignore", invalid="ignore"):
        r_pv = np.where(active, G[rows] / np.maximum(FPx, 1e-9), np.nan)
    r_pv = np.maximum(r_pv, PV_FLOOR)
    e_price = P[rows] - PPx
    return dts, e_load, r_pv, e_price


def fit_fixed(fam, x):
    """指定族 MLE 拟合,返回 (args, loglik);光伏三族固定 floc=0。"""
    dist = getattr(st, fam)
    res = dist.fit(x, **FIXED_PV.get(fam, {}))
    return tuple(float(v) for v in res), float(dist.logpdf(x, *res).sum())


def fit_cell(vkey, fam, x):
    """单 (日,小时) 单元拟合,返回 walk_fits 消费 schema 的 dict。

    加性残差:固定族 MLE + 历史极差 lo/hi(截断用)。
    光伏:n>=30 固定族参数(floc=0 口径),否则 ecdf,无样本 zero。
    """
    if vkey == "r_pv":
        if x.size >= ECDF_MIN:
            try:
                args, _ = fit_fixed(fam, x)
                return {"method": "param", "family": fam,
                        "args": list(args), "lo": float(x.min()),
                        "hi": float(x.max())}
            except Exception:
                pass
        if x.size > 0:
            return {"method": "ecdf",
                    "samples": [round(float(v), 6) for v in np.sort(x)],
                    "n": int(x.size)}
        return {"method": "zero", "n": 0}
    args, _ = fit_fixed(fam, x)
    return {"method": "param", "family": fam, "args": list(args),
            "lo": float(x.min()), "hi": float(x.max()), "n": int(x.size)}
