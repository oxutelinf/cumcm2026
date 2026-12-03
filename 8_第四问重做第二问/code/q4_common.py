# -*- coding: utf-8 -*-
"""问题4下重解问题2 公共模块:路径、常数、数据加载、联合分布缓存、截断极差。

口径(问题4 波动电价,用户 2026-09-13 拍板"全实时价"):
- 外网电价实时波动(附件4),全部购电按交易时刻实际电价结算;
- 紧急购电价 = 交易时刻电价的 5 倍(KAPPA);
- 计划层 SP 目标:计划项用逐段情景期望价 E[p^s](SAA),
  紧急项用价格随行割平面 E[kappa*p^s*(N^s-z)_+](价格与缺口共动);
- 10 分钟一段 t=0..143,储能双边效率 90%,SOC∈[1200,10800] kWh。

联合分布接口(残差及分布(2) 包产物,results/ 副本):
- joint_daily_fits.npz:714 行 = 357 天 x 2 对(pair1=电价-负载,pair2=电价-光伏),
  逐日因果拟合(第 t 天只用 t-1 日及之前残差),行含 mp_*(电价边际 t 族)、
  mo_*(配对变量边际)、cop_*(copula 参数);pair1 全 144 段池化,pair2 仅
  活跃段(段预报>=50kW);边际族全年固定(e_price t、e_load t、r_pv norm),
  copula 族首月 AIC 定死(pair1 t、pair2 frank),逐日只重估参数;
- 情景中心:三份扩展重训 RF 预测(357 天),与残差同源。

抽样截断口径:加性残差(e_price、e_load)截断于该日因果历史极差(扩展窗,
全段池化的逐日标量极差),与 q2_先选型 的单元历史极差截断同精神;实现取
u 空间截断(截断分位数内抽样),保证 copula 条件链与截断后的实现值一致。
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]          # 包根 q4_2
ATT = ROOT / "data"                                  # 附件1/2/4 + 附件5模板
FCST_DIR = ROOT / "results"                          # 预报 + 联合缓存输入
RES = ROOT / "结果"
CKPT = RES / "checkpoint"
FIG = ROOT / "figures"
DATA = ROOT / "data"                                 # 逐日结算产物(交付镜像)

DT = 1 / 6          # h
NT = 144            # 每天时段数
ETA = 0.9
E0 = 6000.0
EMIN, EMAX = 1200.0, 10800.0
PMAX = 5000.0
KAPPA = 5.0
PV_THRES = 50.0     # 光伏相对误差建模的预报功率门槛(kW),低于门槛情景光伏=0
TAIL = 6            # 30h 窗口尾段小时数(36 段)

OPT_START = "2025-02-01"   # 优化期首日(q2 同口径 334 天)
U_CLIP = 1e-6              # 均匀随机数防 ppf 病态的双侧截断


def setup_font():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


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


def load_price():
    """附件1 目录电价 (144,),每天相同(题面口径;波动电价下仅作对照基准)。"""
    a1 = pd.read_excel(ATT / "附件1.xlsx")
    a1.columns = ["时间", "电价", "小区负载", "光伏预测"]
    return a1["电价"].to_numpy(float)


def load_actuals():
    """附件2 实际负载/光伏 (365,144) kW + 日期列表['2025-01-01'...]。"""
    ld = pd.read_excel(ATT / "附件2.xlsx", sheet_name="小区负载")
    pv = pd.read_excel(ATT / "附件2.xlsx", sheet_name="光伏发电实际功率")
    dates = pd.to_datetime(ld.iloc[:, 0]).dt.strftime("%Y-%m-%d").to_numpy()
    return dates, ld.iloc[:, 1:].to_numpy(float), pv.iloc[:, 1:].to_numpy(float)


def load_price_actual():
    """附件4 实际电价 (365,144) 元/kWh + 日期列表(波动电价的真值)。"""
    dates, P = _read_144(ATT / "附件4.xlsx")
    assert np.isfinite(P).all(), "附件4 存在缺失电价"
    return dates, P


def _read_fc(f):
    df = pd.read_csv(FCST_DIR / f, index_col=0)
    cols = list(df.columns)
    def _cnum(c):
        return int(c[1:]) if isinstance(c, str) and c[:1] == "t" else int(c)
    order = np.argsort([_cnum(c) for c in cols])
    cols = [cols[i] for i in order]
    dates = pd.to_datetime(df.index).strftime("%Y-%m-%d").to_numpy()
    return dates, df[cols].to_numpy(float)


def load_forecasts():
    """三份扩展重训 RF 预报 (357,144),日期 2025-01-09..12-31,逐行对齐。

    负载/光伏与 q2_先选型 同源;电价 q4_forecasts_price_ext.csv 与残差
    及分布(2) 的电价残差同源(情景中心必须同源)。
    """
    dL, FL = _read_fc("q2_pred_rf_ext_load.csv")
    dP, FP = _read_fc("q2_pred_rf_ext_pv.csv")
    dC, PP = _read_fc("q4_forecasts_price_ext.csv")
    assert (dL == dP).all() and (dL == dC).all(), "三份预报日期不一致"
    assert len(dL) == 357 and dL[0] == "2025-01-09", (len(dL), dL[0])
    return dL, FL, FP, PP


def opt_start_pos(fdates):
    """优化期首日在预报日期表中的行号(2025-02-01 应为 23)。"""
    hit = np.where(fdates == OPT_START)[0]
    assert hit.size == 1, f"预报日期表缺少优化期首日 {OPT_START}"
    return int(hit[0])


def load_joint(fdates):
    """联合分布缓存对齐预报行序 -> list[dict],第 k 项含两对参数。

    每项 {'price_load': {...}, 'price_pv': {...}},行字段与
    joint_daily_params.csv 一致(mp_* 电价边际、mo_* 配对变量边际、
    cop_* copula 参数、fallback/n_samples 等)。优化期逐日齐备。
    """
    rows = np.load(FCST_DIR / "joint_daily_fits.npz",
                   allow_pickle=True)["rows"]
    bydate = {}
    for r in rows:
        bydate.setdefault(str(r["date"]), {})[str(r["pair"])] = {
            k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()
            if k not in ("date", "pair", "pair_label")}
    out = [bydate.get(str(d)) for d in fdates]
    i0 = opt_start_pos(fdates)
    missing = [fdates[k] for k in range(i0, len(fdates))
               if out[k] is None or set(out[k]) != {"price_load", "price_pv"}]
    assert not missing, f"优化日缺联合拟合缓存或对不齐: {missing[:5]}..."
    print(f"联合缓存: {len(bydate)} 天 {min(bydate)}..{max(bydate)}, "
          f"优化期 {len(fdates) - i0} 天两对齐备")
    return out


def trunc_ranges(fdates, FL, FP, PP):
    """加性残差因果历史极差 (357,2):第 k 行 = 严格早于第 k 日的全段极差。

    残差按联合分布同源口径现算:e_load = 实际负载 − RF 预报,
    e_price = 附件4 实际电价 − RF 电价预报(357 天,残差及分布(2) 同式)。
    第 k 日截断区间 = [min, max](前 k 行展开窗的标量极差),与前 k-1 日
    联合拟合窗口一致;前 23 行(1 月)不消费,填 nan。
    """
    adates, Lreal, Preal = load_actuals()
    pdates, Pact = load_price_actual()
    apos = {d: i for i, d in enumerate(adates)}
    ppos = {d: i for i, d in enumerate(pdates)}
    rows = np.array([apos[d] for d in fdates])
    e_load = Lreal[rows] - FL
    e_price = Pact[[ppos[d] for d in fdates]] - PP
    out = np.full((len(fdates), 4), np.nan)   # lo_load hi_load lo_price hi_price
    for k in range(1, len(fdates)):
        out[k] = (e_load[:k].min(), e_load[:k].max(),
                  e_price[:k].min(), e_price[:k].max())
    return out, e_load, e_price
