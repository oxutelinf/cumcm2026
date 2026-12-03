# -*- coding: utf-8 -*-
"""问题2 随机规划 公共模块:路径、常数、数据加载、画图中文字体。

口径(与《问题2_随机规划建模过程.md》一致):
- 10分钟一段,t=0..143,标签为段末时刻(t=0 即 00:00-00:10);
- 储能双边效率90%:E(t)=E(t-1)+0.9*Pc*DT-(Pd/0.9)*DT;
- SOC∈[1200,10800] kWh,日循环 E(0)=E(144)=6000,充放功率≤5000 kW;
- 紧急购电价 = 交易时刻电价的5倍(题面口径)。
"""
from pathlib import Path
import numpy as np
import pandas as pd

# 2026-09-11 本地适配：原为基线机器路径 (本地数据目录)，
# 现指向本仓库 PKG（附件在 data/，终选预测在 results/），算法与口径未动
ROOT = Path(__file__).resolve().parents[1]          # PKG/
ATT = ROOT.parent / "附件"                     # 附件1/2,打包指向顶层附件目录
FCST_DIR = ROOT / "results"                          # q2_forecasts_*.csv 终选
SP_DIR = ROOT / "问题2随机规划"
RES = SP_DIR / "结果"
CKPT = RES / "checkpoint"
FIG = RES / "figures"

DT = 1 / 6          # h
NT = 144            # 每天时段数
ETA = 0.9
E0 = 6000.0
EMIN, EMAX = 1200.0, 10800.0
PMAX = 5000.0
KAPPA = 5.0
PV_THRES = 50.0     # 光伏相对误差建模的预报功率门槛(kW),低于门槛情景光伏=0


def setup_font():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def load_price():
    """附件1 电价 (144,),第t行=时段t(段末(t+1)*10min)电价,元/kWh;题面:每天电价相同。"""
    a1 = pd.read_excel(ATT / "附件1.xlsx")
    a1.columns = ["时间", "电价", "小区负载", "光伏预测"]
    return a1["电价"].to_numpy(float)


def load_actuals():
    """附件2 实际负载/光伏 (365,144) + 日期列表['2025-01-01'...]。"""
    ld = pd.read_excel(ATT / "附件2.xlsx", sheet_name="小区负载")
    pv = pd.read_excel(ATT / "附件2.xlsx", sheet_name="光伏发电实际功率")
    dates = pd.to_datetime(ld.iloc[:, 0]).dt.strftime("%Y-%m-%d").to_numpy()
    return dates, ld.iloc[:, 1:].to_numpy(float), pv.iloc[:, 1:].to_numpy(float)


def _read_fc(f):
    df = pd.read_csv(FCST_DIR / f)
    cols = list(df.columns[1:])
    order = np.argsort([int(c) for c in cols])
    cols = [cols[i] for i in order]
    dates = pd.to_datetime(df.iloc[:, 0]).dt.strftime("%Y-%m-%d").to_numpy()
    return dates, df[cols].to_numpy(float)


def load_forecasts(model=None):
    """终选ML滚动预测。model=None 用终选文件 q2_forecasts_*.csv;否则 q2_pred_{model}_*.csv。"""
    if model is None:
        dL, FL = _read_fc("q2_forecasts_load.csv")
        dP, FP = _read_fc("q2_forecasts_pv.csv")
    else:
        dL, FL = _read_fc(f"q2_pred_{model}_load.csv")
        dP, FP = _read_fc(f"q2_pred_{model}_pv.csv")
    assert (dL == dP).all(), "负荷/光伏预测日期不一致"
    return dL, FL, FP


def hour_cols():
    """24 小时各自的10分钟段索引:小时 h 覆盖 t=6h..6h+5(t=0 即 00:00-00:10)。"""
    return [np.arange(h * 6, h * 6 + 6) for h in range(24)]
