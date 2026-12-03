# -*- coding: utf-8 -*-
"""问题4-3 波动电价滚动随机规划 公共模块(联合分布蒙特卡洛版):口径、情景、LP、门控。

架构沿用 q3_先选型 定版口径(q3_common.py v2 信息协议 + 胜率门控),一处系统性改造:
电价由附件1 确定性分时价改为随机过程进入(题目问题4:外网电价实时波动,附件4):
- 情景三元组 (C, L, G) 联合抽样:电价残差 e_price 与负载残差 e_load 为 pair1
  t copula(秩条件抽样闭式),与光伏相对残差 r_pv 为 pair2 frank copula(条件
  分布闭式反演),两对共用同一 U1(同一电价分位实现三变量一致情景,接口文档
  §7 两步法);copula 逐日参数取 残差及分布 包 joint_daily_params.csv
  (按 date+pair 取行,因果:第 t 天参数只用 t-1 日及之前残差拟合);
- 边际沿用 daily_fits.npz 小时级单元(与 Q3 定版情景模型同源):copula 只改
  秩相依、不改边际(τ 不随边际变);披露:copula 由全天池化样本估计,假设
  小时内相依与全天平均一致;
- 电价点预报 q4_forecasts_price_ext.csv(逐日重训因果 RF,预测第 t 天只用
  t-1 日及之前),结算用 附件4 实际价(365 天 x 144 段宽表);
- 6/12/18 信息补充把已揭示段"实测-预报"做差定心协议同构扩展到电价
  (delta_c 中位偏移,Q4联合分布建模.md §六既定设计);
- 割平面期望 E[κĉ_t Q_t] 扩展为 E[κc⁽ˢ⁾_t Q⁽ˢ⁾_t]:knots_from_sorted_w
  情景净负载升序、电价随行加权(仍是分段线性,支持线即支线);调整层 u± 为
  here-and-now,系数用情景均值价(期望因子外提),Q 系数为 κ·Δt(价在 knots 内);
- --scen indep 消融:三秩独立均匀抽(边际不变、相依归零),量化联合分布收益。

其余口径与 q3_先选型 逐行一致:
- 0 点计划层 sp_joint(本包 q43_plan.py,联合情景 + 加权割平面)或旧 sp
  (附件1 价计划,对照用);门控 6/12/18 擂台、实时贪心执行、结算规则、
  断点端口、种子协议(滚动 SeedSequence([42, day]) 三时刻定序、
  计划层 2026*1000+k)全部沿用;
- 结算(附件4 实际价 c_act):计划费 Σc_act·g·Δt、调整费 Σc_act(1.5·up−0.5·dn)·Δt、
  紧急费 Σ5·c_act·u·Δt;决策端(LP/门控)用情景价,结算端用实际价。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats as st
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]          # q4_3/
SP_DIR = ROOT / "问题2随机规划"
sys.path.insert(0, str(SP_DIR))

import sp_common as sc                              # noqa: E402

RES = ROOT / "results"
CKPT = RES / "checkpoint"
SP_RES = SP_DIR / "结果"                            # 旧 sp checkpoint 与 walk_fits.npz
DT = sc.DT
NT = sc.NT
ETA = sc.ETA
E0 = sc.E0
EMIN, EMAX = sc.EMIN, sc.EMAX
PMAX = sc.PMAX
KAPPA = sc.KAPPA
PV_THRES = sc.PV_THRES

ALPHA, BETA = 1.5, 0.5            # 调整结算倍数:上调 1.5c、下调 0.5c(交易时刻价)
GAMMA = 1.00                      # 调整层紧急单价校准系数 kappa_eff = GAMMA*KAPPA
EPOCHS = (0, 6, 12, 18)           # 决策时刻(小时)
NK = {0: 0, 6: 36, 12: 72, 18: 108}     # 时刻 k 前已执行完的段数
SEED = 42
S = 300                           # 默认蒙特卡洛情景数(测试用 --S 50)
P_THRES = 0.95                    # 门控胜率阈值:胜率≥P_THRES 才换
R_MAX = 2.5                       # 光伏相对误差物理截尾上限(小分母组重尾控制)
A_UB = 5e4                        # 购电/偏差功率上界(不起约束作用,防退化)
U_EPS = 1e-6                      # 秩抽样下/上截断(防 ppf 病态尾)


# ------------------------------------------------------- 数据加载

def load_pv_fcst3():
    """附件3 -> (dates(365,), F3(365,4,24)),与 q3_common.load_pv_fcst3 逐行一致。"""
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


def load_price_actual():
    """附件4 实际电价 (365,144) + 日期列表,布局与附件2 同构(每天一行 x 144 段)。"""
    df = pd.read_excel(sc.ATT / "附件4.xlsx")
    dates = pd.to_datetime(df.iloc[:, 0]).dt.strftime("%Y-%m-%d").to_numpy()
    C = df.iloc[:, 1:1 + NT].to_numpy(float)
    assert C.shape == (365, NT) and np.isfinite(C).all() and C.min() >= 0
    return dates, C


def load_price_fcst():
    """电价 RF 因果点预报 (357,144) + 日期列表(2025-01-09..12-31,残差及分布 包归集)。"""
    df = pd.read_csv(RES / "q4_forecasts_price_ext.csv", index_col=0,
                     encoding="utf-8-sig")
    dates = pd.to_datetime(df.index).strftime("%Y-%m-%d").to_numpy()
    C = df.to_numpy(float)
    assert C.shape[1] == NT and np.isfinite(C).all() and C.min() >= 0
    return dates, C


def load_joint_params():
    """joint_daily_params.csv -> {date: {"price_load": {rho,nu}, "price_pv": {theta}}}。

    只留 copula 参数(边际走小时级单元,见模块 docstring);族为包级一次选定
    (pair1 t、pair2 frank),遇其他族在抽样处显式报错。
    """
    df = pd.read_csv(RES / "joint_daily_params.csv", encoding="utf-8-sig")
    out = {}
    for _, r in df.iterrows():
        d = str(r["date"])
        out.setdefault(d, {})[r["pair"]] = {
            "family": str(r["cop_family"]),
            "rho": float(r["cop_rho"]), "nu": float(r["cop_nu"]),
            "theta": float(r["cop_theta"]),
            "tau": float(r["tau"])}
    assert out, "joint_daily_params.csv 为空"
    return out


def build_ctx():
    """汇总情景生成所需的全部数据与逐日因果拟合(一次加载,只读)。"""
    walk = list(np.load(SP_RES / "walk_fits.npz", allow_pickle=True)["days"])
    fdates, FL, FP = sc.load_forecasts(None)
    assert len(walk) == len(fdates) and all(str(w["date"]) == str(d)
                                            for w, d in zip(walk, fdates))
    adates, Lact, Pact_all = sc.load_actuals()
    apos = {d: i for i, d in enumerate(adates)}
    Lact = Lact[[apos[d] for d in fdates]]                 # (334,144)
    Pact = Pact_all[[apos[d] for d in fdates]]             # (334,144)
    cdates, Cact_all = load_price_actual()
    capos = {d: i for i, d in enumerate(cdates)}
    Cact = Cact_all[[capos[d] for d in fdates]]            # (334,144)
    pdates, Chat_all = load_price_fcst()
    ppos = {d: i for i, d in enumerate(pdates)}
    Chat = Chat_all[[ppos[d] for d in fdates]]             # (334,144)
    dfits = {str(d["date"]): d for d in np.load(
        RES / "daily_fits.npz", allow_pickle=True)["days"]}
    f3dates, F3 = load_pv_fcst3()
    hcols = sc.hour_cols()
    FP_h = np.stack([FP[:, c].mean(axis=1) for c in hcols], axis=1)
    return {"fdates": fdates, "FL": FL, "FP": FP, "FP_h": FP_h, "Lact": Lact,
            "Pact": Pact, "Cact": Cact, "Chat": Chat,
            "F3": F3, "f3pos": {d: i for i, d in enumerate(f3dates)},
            "hcols": hcols, "walk": walk, "dfits": dfits,
            "joint": load_joint_params()}


# ------------------------------------------------------- 联合抽样

def unit_ppf(fit, u):
    """误差单元分位函数:参数族 ppf / ecdf 排序样本线性插值 / zero -> 0。

    fit 为 walk_fits.npz / daily_fits.npz 单元 dict(method/family/args/samples),
    与 q3_common.make_scen_raw 的抽样分支逐条一致;u 形状任意。
    """
    if fit.get("method") == "zero":
        return np.zeros_like(np.asarray(u, float))
    if fit.get("method") == "ecdf":
        srt = np.asarray(fit["samples"])
        return np.interp(u, (np.arange(srt.size) + 0.5) / srt.size, srt)
    fam = fit["family"]
    if fam == "t":
        return st.t.ppf(u, *fit["args"])
    return getattr(st, fam).ppf(u, *fit["args"])


def cond_rank_t(u1, rho, nu, rng):
    """t copula 条件秩 U2|U1=u1(闭式)。

    联合 t_ν 下 z2|z1 ~ t_{ν+1}(均值 ρz1,尺度 sqrt((ν+z1²)(1-ρ²)/(ν+1))),
    U2 = t_ν(z2);边际仍均匀,copula 只注入秩相依。
    """
    z1 = st.t.ppf(u1, nu)
    w = st.t.rvs(nu + 1, size=np.shape(u1), random_state=rng)
    z2 = rho * z1 + np.sqrt((nu + z1 ** 2) * (1.0 - rho ** 2) / (nu + 1.0)) * w
    return st.t.cdf(z2, nu)


def cond_rank_frank(u1, theta, p):
    """frank copula 条件分布反演(闭式):C(u2|u1)=p -> u2。

    ∂C/∂u1 = A·m/(K+(A-1)m),A=e^{-θu1},m=e^{-θu2}-1,K=e^{-θ}-1;
    解得 m = pK/(A(1-p)+p),u2 = -ln(1+m)/θ(θ<0 时 = ln(1+m)/|θ|)。
    θ<0 时 u1 越大 u2 条件分位越低,复现"高价-高出力残差为负"的负相依。
    """
    A = np.exp(-theta * np.asarray(u1, float))
    K = np.expm1(-theta)
    m = p * K / (A * (1.0 - p) + p)
    return np.log1p(m) / abs(theta)


def _cond_ranks(u1, jp1, jp2, rng, scen):
    """同一段的三秩 (u1, u2L, u2P):joint 两对共用 U1 条件抽样,indep 独立均匀。"""
    if scen == "indep":
        u2L = np.clip(rng.random(np.shape(u1)), U_EPS, 1 - U_EPS)
        u2P = np.clip(rng.random(np.shape(u1)), U_EPS, 1 - U_EPS)
        return u2L, u2P
    if jp1["family"] != "t" or jp2["family"] != "frank":
        raise ValueError(f"copula 族不支持: pair1={jp1['family']}, "
                         f"pair2={jp2['family']}")
    u2L = cond_rank_t(u1, jp1["rho"], jp1["nu"], rng)
    p2 = np.clip(rng.random(np.shape(u1)), U_EPS, 1 - U_EPS)
    u2P = cond_rank_frank(u1, jp2["theta"], p2)
    return u2L, u2P


def sample_joint(day_k, epoch, ctx, S_, rng, scen="joint", force_home=False,
                 diag=False):
    """波动电价 v2 口径:时刻 epoch 的情景净负载 (S,n) 与电价 (S,n),**不排序**。

    diag=True 时额外返回 {"L","G","R"}:原始负载/光伏情景与 ml 源逐段相对
    残差(非活跃段 nan,检验脚本用于 tau 复现)。

    分布取第 day_k 天因果缓存:负载/光伏单元 walk[day_k](与 Q3 定版同源),
    电价单元 daily_fits.npz 同日(先选型族,截断 lo/hi),copula 参数
    joint[date](pair1 t:rho,nu;pair2 frank:theta):
    负载:L = max(0, FL + 已揭示段做差定心 + 逐小时单元 e_load 逐段抽样);
    电价:C = max(0, ĉ + 已揭示段做差定心(delta_c,同构扩展) + e_price 逐段抽样);
    光伏:按(时点,目标小时)逐日选源(walk smap):
          ml    -> Q2 ML 段级预报 × 逐段相对误差(条件秩 u2P);
          f3    -> 附件3 当日新发布整点预报 × 小时内共享相对误差
                   (条件秩取该小时 6 段 U1 均值;披露:将 ML 源拟合的
                   pair2 copula 迁移到附件3 两路);
          blend -> 0.5*(ML小时均 + 附件3) × 混合源相对误差(共享同上);
          阈值 50 kW 以下情景光伏取 0;
    epoch=0 全 ml(与 Q3 计划层 sample_day 同口径);scen="indep" 三秩独立
    (消融:边际不变、相依归零)。
    返回 (Ns_raw, Cs):净负载与电价情景,均未排序(执行模拟保段序)。
    """
    wk = ctx["walk"][day_k]
    date = str(ctx["fdates"][day_k])
    jp = ctx["joint"][date]
    jp1, jp2 = jp["price_load"], jp["price_pv"]
    fPd = ctx["dfits"][date]                     # e_price 单元所在(逐日重估)
    off = NK[epoch]
    n = NT - off
    L = np.empty((S_, n))
    G = np.zeros((S_, n))
    C = np.empty((S_, n))
    R = np.full((S_, n), np.nan) if diag else None
    hcols = ctx["hcols"]
    if off > 0 and not force_home:
        delta = float(np.median(ctx["Lact"][day_k, :off]
                                - ctx["FL"][day_k, :off]))
        delta_c = float(np.median(ctx["Cact"][day_k, :off]
                                  - ctx["Chat"][day_k, :off]))
    else:
        delta, delta_c = 0.0, 0.0
    FLc = ctx["FL"][day_k] + delta
    Chatc = ctx["Chat"][day_k] + delta_c
    for h in range(epoch, 24):
        cols = hcols[h] - off
        u1 = np.clip(rng.random((S_, 6)), U_EPS, 1 - U_EPS)   # 电价秩,两对共用
        u2L, u2P = _cond_ranks(u1, jp1, jp2, rng, scen)
        fL = wk["load"][h]
        e = unit_ppf(fL, u2L)
        e = np.clip(e, fL["lo"], fL["hi"])     # 极端重尾截断(fits 记录极差)
        L[:, cols] = np.maximum(0.0, FLc[hcols[h]][None, :] + e)
        fC = fPd["e_price"][h]
        ec = np.clip(unit_ppf(fC, u1), fC["lo"], fC["hi"])
        C[:, cols] = np.maximum(0.0, Chatc[hcols[h]][None, :] + ec)
        src = "ml" if (epoch == 0 or force_home) \
            else wk["smap"][f"{epoch}_{h}"]["source"]
        if src == "ml":
            fP = wk["pv"][h]
            if fP.get("method") == "zero":
                continue                       # G 初始化为 0,cols 显式置零
            r = np.maximum(unit_ppf(fP, u2P), 0.0)
            fp_seg = ctx["FP"][day_k, hcols[h]]
            msk = fp_seg >= PV_THRES
            G[:, cols] = np.where(msk, np.maximum(0.0, fp_seg[None, :] * r), 0.0)
            if diag:
                R[:, cols] = np.where(msk, r, np.nan)
        else:
            j = h - epoch + 1
            g3 = ctx["F3"][ctx["f3pos"][date], EPOCHS.index(epoch), j - 1]
            ghat = g3 if src == "f3" else 0.5 * (ctx["FP_h"][day_k, h] + g3)
            if ghat < PV_THRES:
                continue
            fit = wk["pv_kj"][f"{epoch}_{j}"] if src == "f3" \
                else wk["smap"][f"{epoch}_{h}"]["fit"]
            if fit.get("method") == "zero":
                continue
            u1h = u1.mean(axis=1)              # 小时内共享,条件秩取 6 段均值
            p2h = np.clip(rng.random(S_), U_EPS, 1 - U_EPS)
            u2Ph = cond_rank_frank(u1h, jp2["theta"], p2h) if scen == "joint" \
                else p2h
            r = np.clip(unit_ppf(fit, u2Ph), 0.0, R_MAX)
            G[:, cols] = ghat * r[:, None]
    assert np.isfinite(L).all() and np.isfinite(C).all()
    if diag:
        return L - G, C, {"L": L, "G": G, "R": R}
    return L - G, C


# ------------------------------------------------------- 电价加权割平面 LP

def knots_from_sorted_w(Ns, W):
    """升序样本+随行权重 -> 全部 knot 直线 (A,B)。

    f_t(z) = (1/S)Σ_s W_s,t(N_s,t − z)⁺ 的精确支线:在 [N_(j-1), N_(j)] 上
    f(z) = A_j − B_j·z,B_j = (1/S)Σ_{s≥j} W_s(后缀和,j=0 行 B=mean(W) 而非 1),
    A_j = (1/S)Σ_{s≥j} W_s·N_s;零线由 Q>=0 界给出。E[κc(N−z)⁺] 的割平面期望
    由 E[κĉQ] 扩展而来,价随行排序后仍是分段线性(Q4联合分布建模.md §六)。
    """
    S_ = Ns.shape[0]
    sufW = np.cumsum(W[::-1], axis=0)[::-1] / S_           # sufW[i]=Σ_{j>=i} W_j
    sufWN = np.cumsum((W * Ns)[::-1], axis=0)[::-1] / S_
    return sufWN, sufW


def _sort_with_rider(Ns, Cs):
    """逐段按净负载升序排序,电价 Cs 随行配对(加权 knots 口径)。"""
    idx = np.argsort(Ns, axis=0, kind="stable")
    return np.take_along_axis(Ns, idx, axis=0), np.take_along_axis(Cs, idx, axis=0)


def solve_adjust_lp_joint(Ns, Cs, g_seg, e_start, pin_pairs, alpha=ALPHA,
                          beta=BETA, kappa=KAPPA, init_q=129, maxrounds=60,
                          tol=1e-7, e_end=None):
    """调整层割平面 LP(电价情景版,q3_common.solve_adjust_lp 改造三处)。

    变量与约束逐行沿用(每段 a|u+|u-|Pc|Pd|E|Q 共 7n 个);三处改造:
    (1) u± 为 here-and-now,目标系数用情景均值价 cbar_t = mean_s Cs(s,t)
        (期望因子外提);(2) Q 系数为 κ·Δt(电价已进 knots);(3) knots 加权
        (电价随行)。收敛检验 g_exact 同步加权。
    返回 dict(a,up,um,Pc,Pd,E,Q,obj,fee_adj,fee_emerg,rounds,rows,maxviol,simult)。
    """
    Ns, Cs = _sort_with_rider(np.asarray(Ns, float), np.asarray(Cs, float))
    S_, n = Ns.shape
    cbar = Cs.mean(axis=0)
    g_seg = np.asarray(g_seg, float)

    A_all, B_all = knots_from_sorted_w(Ns, Cs)
    if S_ == 1:
        active = [np.array([0]) for _ in range(n)]
    else:
        qs = np.unique(np.round(np.linspace(0, 1, init_q) * (S_ - 1)).astype(int))
        init_ids = np.union1d([0], qs[qs <= S_ - 2] + 1)
        active = [init_ids.copy() for _ in range(n)]

    IA, IUP, IUM, IPC, IPD, IE, IQ = 0, n, 2 * n, 3 * n, 4 * n, 5 * n, 6 * n
    nv = 7 * n
    c_obj = np.zeros(nv)
    c_obj[IUP:IUP + n] = alpha * cbar * DT
    c_obj[IUM:IUM + n] = -beta * cbar * DT
    c_obj[IQ:IQ + n] = kappa * DT          # 电价在 knots 内,系数只留 κ·Δt
    bounds = ([(0, A_UB)] * n + [(0, A_UB)] * n + [(0, A_UB)] * n
              + [(0, PMAX)] * n + [(0, PMAX)] * n
              + [(EMIN, EMAX)] * n + [(0, None)] * n)

    # 等式:偏差拆分 | 储能动态 | 日循环 | 断点端口(逐行沿用定版)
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
        g_exact = (np.maximum(0.0, Ns - z[None, :]) * Cs).mean(axis=0)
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

    fee_adj = float(np.sum(cbar * (alpha * x[IUP:IUP + n]
                                   - beta * x[IUM:IUM + n])) * DT)
    fee_emerg = float(kappa * np.sum(Q) * DT)      # 期望已含电价(加权 knots)
    return {"a": a, "up": x[IUP:IUP + n], "um": x[IUM:IUM + n],
            "Pc": pc, "Pd": pdd, "E": x[IE:IE + n], "Q": Q,
            "obj": float(res.fun), "fee_adj": fee_adj, "fee_emerg": fee_emerg,
            "cbar": cbar,
            "rounds": rounds, "rows": rows_n, "maxviol": mv,
            "simult": float(np.minimum(pc, pdd).max())}


def solve_day_lp_joint(Ns, Cs, init_q=129, maxrounds=60, tol=1e-7):
    """计划层 SAA-LP(电价情景版,step2_solve.solve_day_lp 改造,供 q43_plan)。

    目标 min Σ Δt·cbar_t·Pb + Σ Δt·κ·E_s[c_s,t·(N_s,t − z_t)⁺],变量
    Pb|Pc|Pd|E|Q 共 5n 个,约束与割平面框架逐行沿用,knots/收敛检验加权。
    """
    Ns, Cs = _sort_with_rider(np.asarray(Ns, float), np.asarray(Cs, float))
    S_ = Ns.shape[0]
    cbar = Cs.mean(axis=0)
    A_all, B_all = knots_from_sorted_w(Ns, Cs)
    if S_ == 1:
        active = [np.array([0]) for _ in range(NT)]
    else:
        qs = np.unique(np.round(np.linspace(0, 1, init_q) * (S_ - 1)).astype(int))
        init_ids = np.union1d([0], qs[qs <= S_ - 2] + 1)
        active = [init_ids.copy() for _ in range(NT)]

    nv = 5 * NT
    c = np.zeros(nv)
    c[:NT] = DT * cbar
    c[4 * NT:5 * NT] = DT * KAPPA
    lb = np.zeros(nv); ub = np.full(nv, np.inf)
    lb[2 * NT:3 * NT] = 0.0; ub[:NT] = 5e4
    ub[NT:2 * NT] = PMAX; ub[2 * NT:3 * NT] = PMAX
    lb[3 * NT:4 * NT] = EMIN; ub[3 * NT:4 * NT] = EMAX
    bounds = np.column_stack([lb, ub])

    rows, cols, vals, beq = [], [], [], []
    for t in range(NT):
        r = t
        rows += [r, r, r]; cols += [3 * NT + t, NT + t, 2 * NT + t]
        vals += [1.0, -ETA * DT, DT / ETA]
        if t > 0:
            rows.append(r); cols.append(3 * NT + t - 1); vals.append(-1.0)
            beq.append(0.0)
        else:
            beq.append(E0)
    rows.append(NT); cols.append(3 * NT + NT - 1); vals.append(1.0)
    beq.append(E0)
    A_eq = sparse.coo_matrix((vals, (rows, cols)), shape=(NT + 1, nv)).tocsr()
    b_eq = np.array(beq)

    rounds, rows_n = 0, 0
    for rounds in range(1, maxrounds + 1):
        rows, cols, vals, bub = [], [], [], []
        rows_n = 0
        for t in range(NT):
            js = active[t]
            k = js.size
            idx = np.arange(rows_n, rows_n + k)
            rows.append(idx)
            cols.append(np.full(k, t)); vals.append(-B_all[js, t])          # Pb
            rows.append(idx)
            cols.append(np.full(k, NT + t)); vals.append(B_all[js, t])      # Pc
            rows.append(idx)
            cols.append(np.full(k, 2 * NT + t)); vals.append(-B_all[js, t])  # Pd
            rows.append(idx)
            cols.append(np.full(k, 4 * NT + t)); vals.append(-np.ones(k))   # Q
            bub.append(-A_all[js, t])
            rows_n += k
        A_ub = sparse.coo_matrix((np.concatenate(vals),
                                  (np.concatenate(rows), np.concatenate(cols))),
                                 shape=(rows_n, nv)).tocsr()
        b_ub = np.concatenate(bub)
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                      bounds=bounds, method="highs")
        assert res.status == 0, f"计划层 LP 失败: {res.message}"
        x = res.x
        Pb, Pc, Pd, Q = x[:NT], x[NT:2 * NT], x[2 * NT:3 * NT], x[4 * NT:]
        z = Pb + Pd - Pc
        g_exact = (np.maximum(0.0, Ns - z[None, :]) * Cs).mean(axis=0)
        viol = g_exact - Q
        mv = float(viol.max())
        if mv <= tol:
            break
        added = 0
        for t in np.where(viol > tol)[0]:
            vals_j = A_all[:, t] - B_all[:, t] * z[t]
            newj = np.setdiff1d(np.where(vals_j > Q[t] + tol)[0], active[t])
            if newj.size:
                active[t] = np.union1d(active[t], newj)
                added += newj.size
        if added == 0:
            break
    plan_cost = float(DT * np.sum(cbar * Pb))
    exp_emerg = float(DT * KAPPA * np.sum(Q))
    return {"Pb": Pb, "Pc": Pc, "Pd": Pd, "E": x[3 * NT:4 * NT], "Q": Q,
            "obj": float(res.fun), "plan_cost": plan_cost,
            "exp_emerg_cost": exp_emerg, "rounds": rounds, "rows": rows_n,
            "maxviol": mv, "simult": float(np.minimum(Pc, Pd).max())}


# ------------------------------------------------------- 执行模拟与门控

def respond_exec_batch(a, N, soc0):
    """respond_exec 的情景批量版(纯物理,与 q3_common 逐行一致)。"""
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


def gate_block_joint(Cs_blk, g_blk, a_cur_blk, a_new_blk, N_blk, soc,
                     alpha=ALPHA, beta=BETA):
    """块内擂台(电价情景版):同批情景下 换(a_new) vs 不换(a_cur) 的本块费用。

    每情景费用 = Σ_t Cs[s,t]·(α(a−g)⁺ − β(g−a)⁺)·Δt(偏差罚款按交易时刻
    情景价) + κ·Σ_t Cs[s,t]·u[s,t]·Δt(紧急费按情景价);执行走
    respond_exec_batch,SOC 从当前实际值出发各自演化。
    胜率 = #{C_swap < C_keep}/S,≥ P_THRES 才换(阈值读模块级 P_THRES)。
    """
    S_ = N_blk.shape[0]
    u_sw = respond_exec_batch(a_new_blk, N_blk, soc)[0]
    u_kp = respond_exec_batch(a_cur_blk, N_blk, soc)[0]
    C2 = np.asarray(Cs_blk, float)
    g2 = np.asarray(g_blk, float)[None, :]
    K2 = KAPPA * C2 * DT

    def _fee(a_blk, u):
        a2 = np.broadcast_to(np.atleast_2d(np.asarray(a_blk, float)),
                             (S_, u.shape[1]))
        adj = np.sum(C2 * (alpha * np.maximum(a2 - g2, 0.0)
                           - beta * np.maximum(g2 - a2, 0.0)), axis=1) * DT
        return adj + np.sum(K2 * u, axis=1)

    c_swap = _fee(a_new_blk, u_sw)
    c_keep = _fee(a_cur_blk, u_kp)
    win = int(np.sum(c_swap < c_keep))
    rate = win / S_
    return {"win": win, "S_": S_, "rate": rate, "swap": bool(rate >= P_THRES),
            "c_swap": c_swap, "c_keep": c_keep}


def load_plan(day_k, sub="sp_joint"):
    """0 点计划加载:sp_joint=本包联合情景计划;sp=旧附件1 价计划(对照用)。

    两版 checkpoint 同构(Pb/Pc/Pd/E/Q/date/plan_cost),g=Pb、日循环闭环
    s_end_plan=E0、u=Q(LP 期望紧急功率)、w=0,与 q3_common.load_hybrid_plan
    sp 分支一致。
    """
    base = CKPT / sub if sub in ("sp_joint", "sp_indep") \
        else SP_RES / "checkpoint" / sub
    z = np.load(base / f"day_{day_k:03d}.npz", allow_pickle=True)
    return {"g": np.asarray(z["Pb"], float),
            "c_plan": np.asarray(z["Pc"], float),
            "d_plan": np.asarray(z["Pd"], float),
            "s_end_plan": float(E0), "soc0": float(E0),
            "u": np.asarray(z["Q"], float), "w": np.zeros(NT),
            "c_op": np.asarray(z["Pc"], float),
            "d_op": np.asarray(z["Pd"], float), "s_end_op": float(E0),
            "plan_cost": float(z["plan_cost"]),
            "e_emerg_lp": float(z["exp_emerg_cost"]), "date": str(z["date"])}


def respond_exec(a, L, P, soc0):
    """实时执行模拟(单条,定版逐段贪心,与 q3_common 逐行一致)。"""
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
    """结算理想化执行(滑动窗口版,与 q3_common 逐行一致;cv 对照用,价用实际)。"""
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
