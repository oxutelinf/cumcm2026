# -*- coding: utf-8 -*-
"""问题2 随机规划 公共模块:路径、常数、数据加载、画图中文字体。

口径(与 q2 交接包一致,先选型版仅改预报源):
- 10分钟一段,t=0..143,标签为段末时刻(t=0 即 00:00-00:10);
- 储能双边效率90%:E(t)=E(t-1)+0.9*Pc*DT-(Pd/0.9)*DT;
- SOC∈[1200,10800] kWh,日循环 E(0)=E(144)=6000,充放功率≤5000 kW;
- 紧急购电价 = 交易时刻电价的5倍(题面口径)。

先选型版预报源:扩展重训预报 q2_pred_rf_ext_*.csv(357 天,2025-01-09 起)。
q2 包情景中心用终选预报 q2_forecasts_*.csv(仅 334 优化日),而本包误差分布
由 残差及分布 包对扩展预报的残差拟合(残差 = 实际 − 扩展预报),情景中心必须
与其同源,否则扰动口径错位。优化日仍为 2025-02-01..12-31 共 334 天。
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]          # 包根 q2_先选型
ATT = ROOT.parent / "附件"                     # 附件1/2,打包指向顶层附件目录
FCST_DIR = ROOT / "results"                          # 扩展预报 + 拟合缓存输入
RES = ROOT / "结果"
CKPT = RES / "checkpoint"
FIG = RES / "figures"
DATA = ROOT / "data"                                 # 逐日结算产物(交付镜像)

DT = 1 / 6          # h
NT = 144            # 每天时段数
ETA = 0.9
E0 = 6000.0
EMIN, EMAX = 1200.0, 10800.0
PMAX = 5000.0
KAPPA = 5.0
PV_THRES = 50.0     # 光伏相对误差建模的预报功率门槛(kW),低于门槛情景光伏=0

OPT_START = "2025-02-01"   # 优化期首日(q2 同口径 334 天)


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


def load_forecasts():
    """扩展重训预报(357,144),日期 2025-01-09..12-31,与拟合缓存同源。"""
    dL, FL = _read_fc("q2_pred_rf_ext_load.csv")
    dP, FP = _read_fc("q2_pred_rf_ext_pv.csv")
    assert (dL == dP).all(), "负荷/光伏预测日期不一致"
    assert len(dL) == 357 and dL[0] == "2025-01-09", (len(dL), dL[0])
    return dL, FL, FP


def opt_start_pos(fdates):
    """优化期首日在预报日期表中的行号(2025-02-01 应为 23)。"""
    hit = np.where(fdates == OPT_START)[0]
    assert hit.size == 1, f"预报日期表缺少优化期首日 {OPT_START}"
    return int(hit[0])


def hour_cols():
    """24 小时各自的10分钟段索引:小时 h 覆盖 t=6h..6h+5(t=0 即 00:00-00:10)。"""
    return [np.arange(h * 6, h * 6 + 6) for h in range(24)]
