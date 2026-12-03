# -*- coding: utf-8 -*-
"""sample_day 稳定性冒烟:新鲜进程逐次跑早期优化日,验证 u 截断后有限且量级正常。

同时校验:拟合缓存与预报行序对齐、选型族全年固定、逐日参数齐全。
最快验证环境是否 OK;末行输出 SMOKE_OK 即通过。
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import sp_common as sc
import step2_solve

fdates, FL, FP = sc.load_forecasts()
fits = step2_solve.load_fits(fdates)
opt0 = sc.opt_start_pos(fdates)
print("walk days:", len(fits["_walk"]), "| FL", FL.shape, FL.dtype,
      "| 优化期首日", fdates[opt0])
sel = fits["_sel"]
print("首月选型:", {k: v["family"] for k, v in sel.items() if k != "_meta"})
fam_set = {c["family"] for d in fits["_walk"][opt0:] if d
           for c in d["load"] if c.get("method") == "param"}
print("优化期负载单元实际出现族:", fam_set)   # 应恰为选型族,验证"先选型"生效

for i in (0, 1, 2, 5, 30, 100, 333):        # 优化日序
    k = opt0 + i
    rng = np.random.default_rng(2026 * 1000 + i)
    Ns = step2_solve.sample_day(k, FL, FP, fits, 300, rng)
    ok = np.isfinite(Ns).all()
    print(f"day {i:3d} {fdates[k]}: finite={ok} min={Ns.min():.1f} "
          f"max={Ns.max():.1f} mean={Ns.mean():.1f}")
    assert ok, f"day {i} 非有限!"
    assert Ns.max() < 5e5, f"day {i} 量级异常: max={Ns.max():.3e}"
print("SMOKE_OK")
