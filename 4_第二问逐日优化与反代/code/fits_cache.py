# -*- coding: utf-8 -*-
"""先选型版 拟合缓存加载:读 残差及分布 包的两级产物(q2 交接包 walk_fits.py 的替代)。

两级产物(由 残差及分布/code 生成,副本在本包 results/):
  family_selected.json  首月(2025-01-09..01-31)池化残差 AIC 选型,族全年固定:
                        e_load→t, r_pv→norm(电价残差为问题4口径,Q2 不消费);
  daily_fits.npz        356 个逐日 dict(2025-01-10..12-31),对预报覆盖第 j 日
                        只用严格早于该日的残差按定族重估参数;
                        单元 = (日,小时) 6 段池化,schema:
                          load: {method:param, family, args, lo, hi, n}
                                (加性残差,lo/hi=历史极差,抽样截断用)
                          pv:   {method:param|ecdf|zero, ...}
                                (相对残差,n<30 转 ecdf,无活跃样本记 zero)

与 q2 包 walk_fits.npz 的差异只有一条:族不再逐日 AIC 重选,参数逐日重估。
对优化流程的接口保持不变:load_fits(fdates) 返回按预报行序对齐的列表,
sample_day 仍以 fits["_walk"][k] 取第 k 行日期的分布。
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sp_common as sc  # noqa: E402


def fit_path(name):
    """包内 results/ 下的缓存文件路径,缺文件时报错并提示同步来源。"""
    p = sc.FCST_DIR / name
    if not p.exists():
        raise FileNotFoundError(
            f"{p} 不存在。本包输入取自 残差及分布/results/,请从那里复制 "
            f"family_selected.json、daily_fits.npz、q2_pred_rf_ext_load.csv、"
            f"q2_pred_rf_ext_pv.csv 四个文件到本包 results/(README 第四节有同步说明)")
    return p


def load_selection():
    """首月选型结果 {e_load:..., r_pv:..., _meta:...}(供日志/自检展示)。"""
    with open(fit_path("family_selected.json"), encoding="utf-8") as f:
        return json.load(f)


def load_fits(fdates):
    """逐日拟合缓存对齐预报行序 -> {"use_model": None, "_walk": list。

    返回列表与 fdates 等长:第 k 项 = 第 k 行日期的 {"load":[24],"pv":[24]},
    优化期(2025-02-01 起)逐日齐备;优化期前(1 月)无对应拟合(缓存自 01-10 起
    且优化不消费)记 None。sample_day 对 None 显式报错,防止误用非因果分布。
    """
    days = list(np.load(fit_path("daily_fits.npz"),
                        allow_pickle=True)["days"])
    # daily_fits 键名 e_load/r_pv/e_price -> 消费口径 load/pv(电价为 Q4 口径,不载入)
    bydate = {d["date"]: {"date": d["date"],
                          "load": d["e_load"], "pv": d["r_pv"]}
              for d in days}
    sel = load_selection()
    fams = {k: v["family"] for k, v in sel.items() if k != "_meta"}
    walk = [bydate.get(str(d)) for d in fdates]
    i0 = sc.opt_start_pos(fdates)
    missing = [fdates[k] for k in range(i0, len(fdates)) if walk[k] is None]
    assert not missing, f"优化日缺拟合缓存: {missing[:5]}..."
    n_load = sum(1 for c in walk[i0]["load"] if c["method"] != "param")
    print(f"拟合缓存: {len(days)} 天 {days[0]['date']}..{days[-1]['date']}, "
          f"选型 {fams}, 优化期 {len(fdates) - i0} 天 "
          f"(首日 {fdates[i0]} 非param负载单元 {n_load}/24)")
    return {"use_model": None, "_walk": walk, "_sel": sel}
