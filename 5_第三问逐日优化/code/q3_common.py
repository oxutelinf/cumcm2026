# -*- coding: utf-8 -*-
"""问题3 滚动随机规划 公共模块(先选型 + 95% 胜出门控版):口径、情景、门控、LP。

架构沿用 国赛3 定版口径(q3_common.py v2 信息协议),两处系统性改造:
- 先选型:误差分布族不再逐日 AIC 选型。负载/光伏RF源消费 残差及分布 包
  daily_fits.npz(首月 1/9-1/31 定族 e_load→t、r_pv→norm,参数逐日重估),
  附件3 两路由 walk_fits.py(本包先选型版)首月定族 + 逐日重估;
  缓存 schema 与定版 walk_fits.npz 一致,情景抽样主体逐行沿用;
- 95% 胜出门控:调整时刻(6/12/18)LP 求出候选曲线 a 后,不直接生效——
  同批情景对 换(a) 与 不换(当前选中曲线 a_cur) 各做本块(36 段)情景执行,
  费用 = 偏差罚款(相对 0 点计划 g 的 α/β 净额,结算口径与调整路径无关)
  + κ 紧急费;仅当胜率 ≥ P_THRES(默认 0.95)才替换 a_cur,否则保持。

其余口径与定版一致:
- 0 点计划层与问题 2 同构(同一 ML 预报、同一情景分布、同一 SAA-LP),
  三版消融分别复用 sp 计划(刚性 V2)或 30h 窗口混合计划(混合 V3);
  日循环 E(0)=E(144)=6000、SOC∈[1200,10800]、充放功率≤5000 kW;
- 6/12/18 点信息补充:负载 = Q2 ML 预报 + 当日已揭示段"实测-预报"
  中位数偏移(做差,分布重新定心);光伏 = 按(决策时刻,目标小时)逐日选源
  (Q2 ML 隔夜 / 附件3 当日新发布 / 等权混合),各源配各自的误差分布;
- 6/12/18 点调整层:生效购电 a 相对 0 点计划 g 的不对称偏差费(上调 1.5c、
  下调 0.5c),期望紧急购电费按情景均值以割平面精确计入;
- 断点端口:调整层日末钉 0 点计划末值(混合机制,中间断点钉取消);
- 只冻购电量:储能不计费,段内在端口之间自由重调度;
- 结算:调整费按最终生效曲线相对 0 点计划净额计费一次,与调整路径无关;
  执行 = 逐段实时贪心(SOC 沿实际演化,误差线由下一调整层校正)。

情景抽样主种子 42,逐日 SeedSequence([42, day]) 派生,三时刻按固定顺序抽样。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats as st
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]          # q3_先选型/
SP_DIR = ROOT / "问题2随机规划"
sys.path.insert(0, str(SP_DIR))

import sp_common as sc                              # noqa: E402
from step2_solve import knots_from_sorted, solve_day_lp   # noqa: E402

RES = ROOT / "results"
CKPT = RES / "checkpoint"
FIG = ROOT / "figures"
DT = sc.DT
NT = sc.NT
ETA = sc.ETA
E0 = sc.E0
EMIN, EMAX = sc.EMIN, sc.EMAX
PMAX = sc.PMAX
KAPPA = sc.KAPPA
PV_THRES = sc.PV_THRES

ALPHA, BETA = 1.5, 0.5            # 调整结算倍数:上调 1.5c、下调 0.5c
GAMMA = 1.00                      # 调整层紧急单价校准系数 kappa_eff = GAMMA*KAPPA
EPOCHS = (0, 6, 12, 18)           # 决策时刻(小时)
NK = {0: 0, 6: 36, 12: 72, 18: 108}     # 时刻 k 前已执行完的段数
PINS = {6: (71, 107), 12: (107,), 18: ()}   # 保留定版字段(本口径不使用)
SEED = 42
S = 300                           # 默认蒙特卡洛情景数(测试用 --S 50)
P_THRES = 0.95                    # 门控胜率阈值:胜率≥P_THRES 才换
R_MAX = 2.5                       # 光伏相对误差物理截尾上限(小分母组重尾控制)
A_UB = 5e4                        # 购电/偏差功率上界(不起约束作用,防退化)


def load_pv_fcst3():
    """附件3 -> (dates(365,), F3(365,4,24))。

    F3[d,k,j-1] = d 日 k 时点发布的提前 j 小时整点预报,目标小时 k+j-1
    (含当前小时、跨日滚动,step1 中做对齐校验)。
    """
    df = pd.read_excel(sc.ATT / "附件3.xlsx")
    df["日期"] = df["日期"].ffill()
    dates = pd.to_datetime(df["日期"]).dt.strftime("%Y-%m-%d").to_numpy()
    tmap = {"0:00": 0, "6:00": 1, "12:00": 2, "18:00": 3}
    kep = df["预报时刻"].map(tmap).to_numpy(int)
    vals = df.iloc[:, 2:2 + 24].to_numpy(float)     # 预报1小时..预报24小时
    nd = len(set(dates))
    F3 = np.full((nd, 4, 24), np.nan)
    dpos = {d: i for i, d in enumerate(dict.fromkeys(dates))}
    for r in range(vals.shape[0]):
        F3[dpos[dates[r]], kep[r], :] = vals[r]
    f3dates = np.array(list(dpos.keys()))
    assert np.isfinite(F3).all(), "附件3 存在缺失预报值"
    return f3dates, F3


def hourly_pv_actual():
    """附件2 实际光伏按小时聚合 (365,24),小时内 6 段取均值。"""
    _, _, pv = sc.load_actuals()
    return np.stack([pv[:, cols].mean(axis=1) for cols in sc.hour_cols()], axis=1)


def solve_adjust_lp(Ns, price, g_seg, e_start, pin_pairs, alpha=ALPHA, beta=BETA,
                    kappa=KAPPA, init_q=129, maxrounds=60, tol=1e-7, e_end=None):
    """调整层割平面 LP(定版 §6.2-6.4,逐行沿用)。

    变量(每段):a 生效购电 | u+ | u- | Pc | Pd | E | Q 期望紧急电量,n 段共 7n 个。
    目标:min Σ c(α·u+ − β·u-)Δt + κΣ c·Q·Δt,已承诺项为常数不入目标。
    等式:u+ − u- = a − g(α>β 使最优拆分恰为 min 运算,无需 0-1 变量);
          储能动态(初值 e_start 为执行值);E(末段)=E0 日循环
          (e_end 给出时改钉该值,本口径钉 0 点计划末值)。
    割平面:Q_t >= A_j − B_j(a + Pd − Pc),与 0 点层同法收敛到精确 SAA。

    返回 dict(a,up,um,Pc,Pd,E,Q,obj,fee_adj,fee_emerg,rounds,rows,maxviol,simult)。
    """
    Ns = np.sort(np.asarray(Ns, float), axis=0)
    S_, n = Ns.shape
    price = np.asarray(price, float)
    g_seg = np.asarray(g_seg, float)

    A_all, B_all = knots_from_sorted(Ns)
    if S_ == 1:
        active = [np.array([0]) for _ in range(n)]
    else:
        qs = np.unique(np.round(np.linspace(0, 1, init_q) * (S_ - 1)).astype(int))
        init_ids = np.union1d([0], qs[qs <= S_ - 2] + 1)
        active = [init_ids.copy() for _ in range(n)]

    IA, IUP, IUM, IPC, IPD, IE, IQ = 0, n, 2 * n, 3 * n, 4 * n, 5 * n, 6 * n
    nv = 7 * n
    c_obj = np.zeros(nv)
    c_obj[IUP:IUP + n] = alpha * price * DT
    c_obj[IUM:IUM + n] = -beta * price * DT
    c_obj[IQ:IQ + n] = kappa * price * DT
    bounds = ([(0, A_UB)] * n + [(0, A_UB)] * n + [(0, A_UB)] * n
              + [(0, PMAX)] * n + [(0, PMAX)] * n
              + [(EMIN, EMAX)] * n + [(0, None)] * n)

    # 等式:偏差拆分 | 储能动态 | 日循环 | 断点端口
    rows, cols, vals, beq = [], [], [], []
    r = 0
    for i in range(n):
        rows += [r, r, r]
        cols += [IUP + i, IUM + i, IA + i]
        vals += [1.0, -1.0, -1.0]
        beq.append(-g_seg[i])
        r += 1
    for i in range(n):
        rows += [r, r, r]
        cols += [IE + i, IPC + i, IPD + i]
        vals += [1.0, -ETA * DT, DT / ETA]
        if i > 0:
            rows.append(r)
            cols.append(IE + i - 1)
            vals.append(-1.0)
            beq.append(0.0)
        else:
            beq.append(float(e_start))
        r += 1
    rows.append(r)
    cols.append(IE + n - 1)
    vals.append(1.0)
    beq.append(E0 if e_end is None else float(e_end))
    r += 1
    for i_local, v in pin_pairs:
        rows.append(r)
        cols.append(IE + i_local)
        vals.append(1.0)
        beq.append(float(v))
        r += 1
    A_eq = sparse.coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    b_eq = np.array(beq)

    rounds, rows_n, mv = 0, 0, np.inf
    for rounds in range(1, maxrounds + 1):
        rows, cols, vals, bub = [], [], [], []
        rows_n = 0
        for i in range(n):
            js = active[i]
            k = js.size
            idx = np.arange(rows_n, rows_n + k)
            rows += [idx, idx, idx, idx]
            cols += [np.full(k, IA + i), np.full(k, IPC + i),
                     np.full(k, IPD + i), np.full(k, IQ + i)]
            vals += [-B_all[js, i], B_all[js, i], -B_all[js, i], -np.ones(k)]
            bub.append(-A_all[js, i])
            rows_n += k
        A_ub = sparse.coo_matrix((np.concatenate(vals),
                                  (np.concatenate(rows), np.concatenate(cols))),
                                 shape=(rows_n, nv)).tocsr()
        b_ub = np.concatenate(bub)
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                      bounds=bounds, method="highs")
        assert res.status == 0, f"调整层 LP 失败: {res.message}"
        x = res.x
        a, pc, pdd, Q = x[IA:IA + n], x[IPC:IPC + n], x[IPD:IPD + n], x[IQ:IQ + n]
        z = a + pdd - pc
        g_exact = np.maximum(0.0, Ns - z[None, :]).mean(axis=0)
        viol = g_exact - Q
        mv = float(viol.max())
        if mv <= tol:
            break
        added = 0
        for i in np.where(viol > tol)[0]:
            vals_j = A_all[:, i] - B_all[:, i] * z[i]
            newj = np.setdiff1d(np.where(vals_j > Q[i] + tol)[0], active[i])
            if newj.size:
                active[i] = np.union1d(active[i], newj)
                added += newj.size
        if added == 0:
            break

    fee_adj = float(np.sum(price * (alpha * x[IUP:IUP + n]
                                    - beta * x[IUM:IUM + n])) * DT)
    fee_emerg = float(kappa * np.sum(price * Q) * DT)
    return {"a": a, "up": x[IUP:IUP + n], "um": x[IUM:IUM + n],
            "Pc": pc, "Pd": pdd, "E": x[IE:IE + n], "Q": Q,
            "obj": float(res.fun), "fee_adj": fee_adj, "fee_emerg": fee_emerg,
            "rounds": rounds, "rows": rows_n, "maxviol": mv,
            "simult": float(np.minimum(pc, pdd).max())}


# ------------------------------------------------------- v2 信息协议(因果化)

def load_q2_sp_plan(day_k):
    """问题 2 sp checkpoint 的 0 点计划(刚性口径 V2 复用,与问题 2 最优解同构)。"""
    z = np.load(sc.CKPT / "sp" / f"day_{day_k:03d}.npz", allow_pickle=True)
    return {k: z[k] for k in ("Pb", "Pc", "Pd", "E", "Q", "date", "plan_cost")}


def build_ctx():
    """汇总情景生成所需的全部数据与逐日因果拟合(一次加载,只读)。"""
    import walk_fits
    walk = walk_fits.load_all()
    fdates, FL, FP = sc.load_forecasts(None)
    adates, Lact, Pact_all = sc.load_actuals()
    apos = {d: i for i, d in enumerate(adates)}
    Lact = Lact[[apos[d] for d in fdates]]                 # (334,144)
    Pact = Pact_all[[apos[d] for d in fdates]]             # (334,144)
    f3dates, F3 = load_pv_fcst3()
    hcols = sc.hour_cols()
    FP_h = np.stack([FP[:, c].mean(axis=1) for c in hcols], axis=1)
    return {"fdates": fdates, "FL": FL, "FP": FP, "FP_h": FP_h, "Lact": Lact,
            "Pact": Pact,
            "F3": F3, "f3pos": {d: i for i, d in enumerate(f3dates)},
            "hcols": hcols, "walk": walk}


def make_scen_raw(day_k, epoch, ctx, S_, rng, force_home=False, lam=1.0):
    """v2 口径:时刻 epoch 的情景净负载 (S, n),**不排序**(执行模拟保段序)。

    分布取第 day_k 天的因果(扩展窗口)拟合缓存 ctx["walk"][day_k](先选型):
    负载:Q2 ML 当日预报 + 当日已揭示段(0..NK[epoch]-1)实测-预报中位数偏移
          (做差=信息补充/分布重新定心,force_home 时取 0)+ 逐小时误差分布逐段抽样;
    光伏:按(时点,目标小时)逐日选源(df["smap"]):
          ml    -> Q2 ML 段级预报 × 逐小时相对误差(逐段抽样,阈值按段);
          f3    -> 附件3 当日新发布整点预报 × (时点,提前期)相对误差(小时内共享);
          blend -> 0.5*(ML小时均 + 附件3) × 混合源相对误差(逐日重估,小时内共享);
          阈值 50 kW 以下情景光伏取 0。
    force_home=True 退回 0 点同分布情景(无偏移、全 ml),用于无新信息复现诊断。
    """
    df = ctx["walk"][day_k]
    off = NK[epoch]
    n = NT - off
    L = np.empty((S_, n))
    G = np.zeros((S_, n))
    hcols = ctx["hcols"]
    if off > 0 and not force_home:
        delta = lam * float(np.median(ctx["Lact"][day_k, :off]
                                      - ctx["FL"][day_k, :off]))
    else:
        delta = 0.0
    FLc = ctx["FL"][day_k] + delta
    date = str(ctx["fdates"][day_k])
    for h in range(epoch, 24):
        cols = hcols[h] - off
        j = h - epoch + 1
        fL = df["load"][h]
        uL = np.clip(rng.random((S_, 6)), 1e-6, 1 - 1e-6)   # u 截断防 ppf 病态尾
        e = st.t.ppf(uL, *fL["args"]) if fL["family"] == "t" \
            else getattr(st, fL["family"]).ppf(uL, *fL["args"])
        e = np.clip(e, fL["lo"], fL["hi"])   # 极端重尾截断(fits 记录极差)
        L[:, cols] = np.maximum(0.0, FLc[hcols[h]][None, :] + e)
        src = "ml" if force_home else df["smap"][f"{epoch}_{h}"]["source"]
        if src == "ml":
            fP = df["pv"][h]
            if fP.get("method") == "zero":
                continue
            u = np.clip(rng.random((S_, 6)), 1e-6, 1 - 1e-6)
            if fP.get("method") == "ecdf":
                srt = np.asarray(fP["samples"])
                r = np.interp(u, (np.arange(srt.size) + 0.5) / srt.size, srt)
            else:
                r = getattr(st, fP["family"]).ppf(u, *fP["args"])
            r = np.maximum(r, 0.0)
            fp_seg = ctx["FP"][day_k, hcols[h]]
            msk = fp_seg >= PV_THRES
            G[:, cols] = np.where(msk, np.maximum(0.0, fp_seg[None, :] * r), 0.0)
        else:
            g3 = ctx["F3"][ctx["f3pos"][date], EPOCHS.index(epoch), j - 1]
            ghat = g3 if src == "f3" else 0.5 * (ctx["FP_h"][day_k, h] + g3)
            if ghat < PV_THRES:
                continue
            fit = df["pv_kj"][f"{epoch}_{j}"] if src == "f3" \
                else df["smap"][f"{epoch}_{h}"]["fit"]
            if fit.get("method") == "zero":
                continue
            u = np.clip(rng.random(S_), 1e-6, 1 - 1e-6)
            if fit["method"] == "ecdf":
                srt = np.asarray(fit["samples"])
                r = np.interp(u, (np.arange(srt.size) + 0.5) / srt.size, srt)
            else:
                r = getattr(st, fit["family"]).ppf(u, *fit["args"])
            r = np.clip(r, 0.0, R_MAX)
            G[:, cols] = ghat * r[:, None]
    return L - G


def make_scenarios2(day_k, epoch, ctx, S_, rng, force_home=False, lam=1.0):
    """v2 口径情景净负载,按列升序(LP 割平面口径,定版同构)。"""
    return np.sort(make_scen_raw(day_k, epoch, ctx, S_, rng,
                                 force_home=force_home, lam=lam), axis=0)


# ---------------------------------------------- 执行模拟与 95% 胜出门控

def respond_exec_batch(a, N, soc0):
    """respond_exec 的情景批量版:逐段 S 维向量化,规则与单条版逐条一致。

    a (S,n) 各情景生效购电((n,) 自动广播为同一曲线),N (S,n) 情景净负载
    (未排序,保段序),soc0 标量当前实际起点。每段规则:缺口(need>0)停充、
    放电覆盖(功率与 SOC 允许)、残余缺口紧急购电;盈余停放、充电吸纳、弃光。
    S 条情景各自独立演化 SOC。返回 u,w,c,d (S,n) 与 s_end (S,)。
    """
    a = np.atleast_2d(np.asarray(a, float))
    N = np.atleast_2d(np.asarray(N, float))
    if a.shape[0] == 1 and N.shape[0] > 1:
        a = np.broadcast_to(a, N.shape)
    S_, n = N.shape
    u = np.zeros((S_, n))
    w = np.zeros((S_, n))
    c = np.zeros((S_, n))
    d = np.zeros((S_, n))
    soc = np.full(S_, float(soc0))
    for t in range(n):
        need = N[:, t] - a[:, t]
        pos = need > 0
        d_t = np.where(pos, np.minimum(np.minimum(need, PMAX),
                                       np.maximum(soc - EMIN, 0.0) * ETA / DT),
                       0.0)
        sup = np.where(pos, 0.0, -need)
        c_t = np.minimum(np.minimum(sup, PMAX),
                         np.maximum(EMAX - soc, 0.0) / (ETA * DT))
        u[:, t] = np.where(pos, need - d_t, 0.0)
        c[:, t] = c_t
        d[:, t] = d_t
        w[:, t] = sup - c_t
        soc = soc + ETA * DT * c_t - DT * d_t / ETA
    return u, w, c, d, soc


def gate_block(price_blk, g_blk, a_cur_blk, a_new_blk, N_blk, soc,
               alpha=ALPHA, beta=BETA):
    """块内擂台:同批情景下 换(a_new) vs 不换(a_cur) 的本块(36 段)费用对比。

    每情景费用 = 偏差罚款(生效曲线相对 0 点计划 g 的 α/β 净额,结算口径
    与调整路径无关) + κ 紧急购电费(结算价 κ=5,非 LP 校准价);情景执行
    走 respond_exec_batch,SOC 从当前实际值出发各自演化。
    胜率 = #{C_swap < C_keep} / S,≥ P_THRES 才换。
    返回 dict(win,S_,rate,swap,c_swap,c_keep)(费用为逐情景向量)。
    """
    S_ = N_blk.shape[0]
    u_sw = respond_exec_batch(a_new_blk, N_blk, soc)[0]
    u_kp = respond_exec_batch(a_cur_blk, N_blk, soc)[0]
    p2 = np.asarray(price_blk, float)[None, :]
    g2 = np.asarray(g_blk, float)[None, :]

    def _fee(a_blk, u):
        a2 = np.broadcast_to(np.atleast_2d(np.asarray(a_blk, float)),
                             (S_, u.shape[1]))
        adj = np.sum(p2 * (alpha * np.maximum(a2 - g2, 0.0)
                           - beta * np.maximum(g2 - a2, 0.0)), axis=1) * DT
        return adj + KAPPA * np.sum(p2 * u, axis=1) * DT

    c_swap = _fee(a_new_blk, u_sw)
    c_keep = _fee(a_cur_blk, u_kp)
    win = int(np.sum(c_swap < c_keep))
    rate = win / S_
    return {"win": win, "S_": S_, "rate": rate, "swap": bool(rate >= P_THRES),
            "c_swap": c_swap, "c_keep": c_keep}


def load_hybrid_plan(day_k, sub="rp_hybrid"):
    """0 点计划加载(混合口径 V3 与刚性 V2 共用入口,schema 与定版一致)。

    sub="sp":问题 2 sp checkpoint(同日窗口计划),g=Pb、s_end_plan=E0
    (sp 计划为日循环闭环,末态恒 6000)、u=Q(LP 期望紧急功率)、w=0;
    sub="rp_hybrid":问题 2 混合口径(30h 窗口 + 重调度结算)的 0 点计划。
    """
    if sub == "sp":
        z = np.load(sc.CKPT / "sp" / f"day_{day_k:03d}.npz", allow_pickle=True)
        return {"g": np.asarray(z["Pb"], float),
                "c_plan": np.asarray(z["Pc"], float),
                "d_plan": np.asarray(z["Pd"], float),
                "s_end_plan": float(E0), "soc0": float(E0),
                "u": np.asarray(z["Q"], float), "w": np.zeros(NT),
                "c_op": np.asarray(z["Pc"], float),
                "d_op": np.asarray(z["Pd"], float), "s_end_op": float(E0),
                "plan_cost": float(z["plan_cost"]),
                "e_emerg_lp": float(z["exp_emerg_cost"]), "date": str(z["date"])}
    z = np.load(sc.CKPT / sub / f"day_{day_k:03d}.npz", allow_pickle=True)
    return {k: z[k] for k in ("g", "c_plan", "d_plan", "s_end_plan", "soc0",
                              "u", "w", "c_op", "d_op", "s_end_op",
                              "plan_cost", "e_emerg_lp", "date")}


def v2_point(day_k, epoch, ctx, lam=1.0):
    """v2 信息下的当前点预报(执行控制器前瞻用),覆盖段 NK[epoch]..143。"""
    off = NK[epoch]
    L_pt = ctx["FL"][day_k].copy()
    if off > 0:
        delta = lam * float(np.median(ctx["Lact"][day_k, :off]
                                      - ctx["FL"][day_k, :off]))
        L_pt = L_pt + delta
    P_pt = ctx["FP"][day_k].copy()
    if epoch > 0:
        date = str(ctx["fdates"][day_k])
        smap = ctx["walk"][day_k]["smap"]
        ke = EPOCHS.index(epoch)
        for h in range(epoch, 24):
            src = smap[f"{epoch}_{h}"]["source"]
            if src == "ml":
                continue
            j = h - epoch + 1
            g3 = ctx["F3"][ctx["f3pos"][date], ke, j - 1]
            ghat = g3 if src == "f3" else 0.5 * (ctx["FP_h"][day_k, h] + g3)
            P_pt[ctx["hcols"][h]] = ghat
    return L_pt[off:], P_pt[off:]


def respond_exec(a, L, P, soc0):
    """实时执行模拟(单条,定版逐段贪心,规则见 respond_exec_batch)。"""
    n = len(a)
    u = np.zeros(n)
    w = np.zeros(n)
    c = np.zeros(n)
    d = np.zeros(n)
    s = np.empty(n)
    soc = float(soc0)
    for t in range(n):
        need = L[t] - P[t] - a[t]          # 储能须净供给 = need
        if need > 0:                       # 缺口:停充 -> 放电 -> 紧急
            c[t] = 0.0
            d[t] = min(need, PMAX, (soc - EMIN) * ETA / DT)
            u[t] = need - d[t]
        else:                              # 盈余:停放 -> 充电 -> 弃光
            d[t] = 0.0
            sup = -need
            c[t] = min(sup, PMAX, (EMAX - soc) / (ETA * DT))
            w[t] = sup - c[t]
        soc += ETA * DT * c[t] - DT * d[t] / ETA
        s[t] = soc
    return {"u": u, "w": w, "c": c, "d": d, "s": s}


def solve_op_window(price, a, L, P, soc0, L_tail, P_tail, kappa=KAPPA,
                    price_tail=None):
    """结算理想化执行(滑动窗口版,定版沿用,cv 对照用)。"""
    n = len(a)
    m = 36
    N = n + m
    price_f = np.concatenate([price, price[:m] if price_tail is None else price_tail])
    a_f = np.concatenate([a, np.zeros(m)])
    L_f = np.concatenate([L, L_tail])
    P_f = np.concatenate([P, P_tail])
    NU, NC, ND, NW, NS_ = 0, N, 2 * N, 3 * N, 4 * N
    nv = 5 * N
    c_obj = np.zeros(nv)
    c_obj[NU:NU + N] = kappa * price_f * DT
    bounds = ([(0, None)] * N + [(0, PMAX)] * N + [(0, PMAX)] * N
              + [(0, None)] * N + [(EMIN, EMAX)] * N)
    rows, cols, vals = [], [], []
    rhs = np.zeros(2 * N)
    for t in range(N):
        rows += [t, t, t, t]
        cols += [NU + t, ND + t, NC + t, NW + t]
        vals += [1.0, 1.0, -1.0, -1.0]
        rhs[t] = L_f[t] - P_f[t] - a_f[t]
        r = N + t
        rows += [r, r]
        cols += [NS_ + t, NC + t]
        vals += [1.0, -ETA * DT]
        rows.append(r)
        cols.append(ND + t)
        vals.append(DT / ETA)
        if t > 0:
            rows.append(r)
            cols.append(NS_ + t - 1)
            vals.append(-1.0)
        else:
            rhs[r] = soc0
    A_eq = sparse.coo_matrix((vals, (rows, cols)), shape=(2 * N, nv)).tocsr()
    res = linprog(c_obj, A_eq=A_eq, b_eq=rhs, bounds=bounds, method="highs")
    assert res.status == 0, f"执行窗口 LP 失败: {res.message}"
    return {"u": res.x[NU:NU + n], "w": res.x[NW:NW + n],
            "c": res.x[NC:NC + n], "d": res.x[ND:ND + n],
            "s": res.x[NS_:NS_ + n], "s_end": float(res.x[NS_ + n - 1])}
