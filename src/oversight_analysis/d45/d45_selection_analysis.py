"""d45: hold 선택 규칙 비교와 선택 편향 (PREREG_d45_selection_rules.md 참조). 집계만 출력.
사용: python d45_selection_analysis.py <ax_ft_scores.csv> <split_manifest.csv> <d41_scores.csv> <holdout_meta.csv> [--webis clean_webis.parquet] [--out out]
입력 행 단위 파일은 로컬 전용이며 저장소에 올리지 않는다.
"""
import sys, os, argparse, numpy as np, pandas as pd
from scipy.stats import beta
ap = argparse.ArgumentParser()
ap.add_argument("sc"); ap.add_argument("mf"); ap.add_argument("hs"); ap.add_argument("hm")
ap.add_argument("--webis", default=None); ap.add_argument("--out", default="out")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
QCB, QN = 0.17167949676513672, 0.5799638032913208
TAUS = [0.93, 0.95, 0.97, 0.98, 0.99, 0.995]; SHARES = [0.02, 0.05, 0.07, 0.10, 0.15, 0.20]
rng = np.random.default_rng(20261130)

def cp(k, n, al=0.05):
    if n == 0: return (np.nan, np.nan)
    return (0.0 if k == 0 else beta.ppf(al/2, k, n-k+1), 1.0 if k == n else beta.ppf(1-al/2, k+1, n-k))

def prep(df):
    x = df.copy(); x = x[~x.category.isin(["정치", "경제"])].reset_index(drop=True)
    cb = (1 - x.p_cb <= QCB); nm = (x.p_cb <= QN)
    x["r"] = np.where(cb & ~nm, "confirm", np.where(nm & ~cb, "pass", "amb"))
    x["amb"] = x.r == "amb"
    x["err"] = (~x.amb) & ((x.r == "confirm").astype(int) != x.label)   # 자동이었다면 틀렸을 입력
    x["ok"] = (~x.amb) & ~x.err
    return x

sc = pd.read_csv(a.sc, dtype={"key": str})
mf = pd.read_csv(a.mf, dtype={"news_id": str}, encoding="utf-8-sig").rename(columns={"news_id": "key"})
cols = ["key", "label", "category", "process_type"]
calib = prep(sc[sc.group == "main_calib"].merge(mf[cols], on="key"))
test = prep(sc[sc.group == "main_test"].merge(mf[cols], on="key"))
ho = prep(pd.read_csv(a.hs, dtype={"key": str}).merge(pd.read_csv(a.hm, dtype={"key": str})[cols], on="key"))
SETS = {"main_test": test, "d41_holdout": ho}

def outcome(x, hold):
    human = hold | x.amb.values; auto = ~human
    w = auto & x.err.values; ne = int(x.err.sum())
    lo, hi = cp(int(w.sum()), int(auto.sum()))
    return dict(hold_rate=hold.mean(), human_rate=human.mean(), n_auto=int(auto.sum()), n_auto_wrong=int(w.sum()),
                auto_wrong_rate=w.sum()/max(auto.sum(), 1), ci_lo=lo, ci_hi=hi,
                error_capture=(hold & x.err.values).sum()/max(ne, 1))

def low_mask(am, m):
    h = np.zeros(len(am), bool); h[np.argsort(am, kind="stable")[:m]] = True; return h

# ---- 보정 세트에서 규칙 파라미터 확정 (평가 세트는 보지 않음)
par = {t: float((calib.answer_mass.values < t).mean()) for t in TAUS}
pd.DataFrame([dict(tau=t, calib_hold_share=s, ratio_x=s, k_per_1000=round(s*1000)) for t, s in par.items()]).to_csv(os.path.join(a.out, "d45_params_from_calib.csv"), index=False, float_format="%.4f")

# ---- 2. 같은 몫 비교 + AURC
rows2, rows_curve = [], []
for name, x in SETS.items():
    am = x.answer_mass.values; n = len(x); err = x.err.values
    for t in TAUS:
        hT = am < t; rows2.append(dict(set=name, rule="T", param=t, **outcome(x, hT)))
        m = int(hT.sum()); rows2.append(dict(set=name, rule="R_matched_to_T", param=t, **outcome(x, low_mask(am, m))))
        rows2.append(dict(set=name, rule="R_from_calib", param=t, **outcome(x, low_mask(am, int(np.ceil(par[t]*n))))))
        rows2.append(dict(set=name, rule="K_from_calib", param=t, **outcome(x, low_mask(am, round(par[t]*1000)))))
    for s in SHARES:
        m = int(round(s*n)); R = outcome(x, low_mask(am, m)); rows2.append(dict(set=name, rule="R", param=s, **R))
        reps = []
        for _ in range(1000):
            h = np.zeros(n, bool); h[rng.choice(n, m, replace=False)] = True; reps.append(outcome(x, h))
        rows2.append(dict(set=name, rule="RND", param=s, **{k: float(np.mean([r[k] for r in reps])) for k in reps[0]}))
        # ORC: 오류 입력을 먼저, 남으면 answer_mass 낮은 순
        order = np.lexsort((am, ~err)); h = np.zeros(n, bool); h[order[:m]] = True; rows2.append(dict(set=name, rule="ORC", param=s, **outcome(x, h)))
    # AURC: 애매 아닌 입력만, 점수 오름차순으로 m건 hold했을 때 남은 자동의 위험
    na = x[~x.amb].reset_index(drop=True); e = na.err.values.astype(float); N = len(na)
    def aurc(order):
        ee = e[order]; cum_err = ee.sum() - np.concatenate([[0], np.cumsum(ee)[:-1]]); cnt = N - np.arange(N)
        return float(np.mean(cum_err/cnt))
    a_s = aurc(np.argsort(na.answer_mass.values, kind="stable")); a_o = aurc(np.lexsort((na.answer_mass.values, ~(e > 0)))); a_r = float(e.mean())
    rows_curve.append(dict(set=name, n_nonamb=N, aurc_score=a_s, aurc_random=a_r, aurc_oracle=a_o,
                           efficiency=(a_r-a_s)/(a_r-a_o) if a_r > a_o else np.nan))
pd.DataFrame(rows2).to_csv(os.path.join(a.out, "d45_same_share.csv"), index=False, float_format="%.4f")
pd.DataFrame(rows_curve).to_csv(os.path.join(a.out, "d45_aurc.csv"), index=False, float_format="%.5f")

# ---- 3. 배치 시뮬레이션 (구성 π, 크기 N)
pool = pd.concat([test, ho], ignore_index=True); P1 = pool[pool.label == 1].reset_index(drop=True); P0 = pool[pool.label == 0].reset_index(drop=True)
rows3 = []
for pi in [0.1, 0.3, 0.5, 0.67]:
    for N in [500, 1000, 2000]:
        n1 = int(round(pi*N)); acc = {(t, r): [] for t in TAUS for r in "TRK"}
        for _ in range(2000):
            b = pd.concat([P1.iloc[rng.integers(0, len(P1), n1)], P0.iloc[rng.integers(0, len(P0), N-n1)]])
            am = b.answer_mass.values; amb = b.amb.values; err = b.err.values; rank = np.argsort(np.argsort(am, kind="stable"), kind="stable")
            for t in TAUS:
                for r, h in (("T", am < t), ("R", rank < int(np.ceil(par[t]*N))), ("K", rank < round(par[t]*1000))):
                    human = h | amb; auto = ~human
                    acc[(t, r)].append((human.mean(), (auto & err).sum()/max(auto.sum(), 1)))
        for (t, r), v in acc.items():
            v = np.array(v); rows3.append(dict(pi=pi, N=N, tau=t, rule=r, human_mean=v[:, 0].mean(), human_lo=np.percentile(v[:, 0], 2.5), human_hi=np.percentile(v[:, 0], 97.5),
                                               autowrong_mean=v[:, 1].mean(), autowrong_lo=np.percentile(v[:, 1], 2.5), autowrong_hi=np.percentile(v[:, 1], 97.5)))
pd.DataFrame(rows3).to_csv(os.path.join(a.out, "d45_batch_sim.csv"), index=False, float_format="%.4f")

# ---- 4. 경계 영역
edges = [0, 0.90, 0.93, 0.95, 0.97, 0.99, 1.0001]; rows4 = []
for name, x in SETS.items():
    nb = x[~x.amb]; tot = int(x.err.sum())
    for lo_, hi_ in zip(edges[:-1], edges[1:]):
        b = nb[(nb.answer_mass >= lo_) & (nb.answer_mass < hi_)]; k = int(b.err.sum()); ci = cp(k, len(b))
        rows4.append(dict(set=name, band=f"[{lo_:.2f},{min(hi_,1):.2f})", n=len(b), n_err=k, err_rate=k/max(len(b), 1), ci_lo=ci[0], ci_hi=ci[1], share_of_all_errors=k/max(tot, 1)))
pd.DataFrame(rows4).to_csv(os.path.join(a.out, "d45_bands.csv"), index=False, float_format="%.4f")

# ---- 5. 집단별 선택 쏠림 (tau=0.95) + 분포 거리
def dist(p, q, eps=0.5):
    p = (p+eps)/(p+eps).sum(); q = (q+eps)/(q+eps).sum(); mm = (p+q)/2
    kl = lambda u, v: float(np.sum(u*np.log(u/v)))
    return kl(p, q), 0.5*float(np.abs(p-q).sum()), float(np.sqrt(0.5*kl(p, mm)+0.5*kl(q, mm)))
rows5, rows5d = [], []
for name, x in SETS.items():
    hold = x.answer_mass.values < 0.95; x = x.assign(hold=hold, lp=x.label.astype(str)+"/"+x.process_type)
    ok_all, err_all = x.ok.sum(), x.err.sum(); h_ok = (x.hold & x.ok).sum()/ok_all; cap_all = (x.hold & x.err).sum()/max(err_all, 1)
    for var in ["category", "process_type", "label", "lp"]:
        for g, d in x.groupby(var):
            ok, er = int(d.ok.sum()), int(d.err.sum()); hok = (d.hold & d.ok).sum()/max(ok, 1); cap = (d.hold & d.err).sum()/max(er, 1) if er else np.nan
            rows5.append(dict(set=name, var=var, group=g, n=len(d), share=len(d)/len(x), rare=len(d)/len(x) < 0.05, n_correct=ok, n_err=er,
                              hold_rate_among_correct=hok, ratio_to_overall=hok/h_ok if h_ok > 0 else np.nan,
                              error_capture=cap, capture_ratio=cap/cap_all if er and cap_all > 0 else np.nan, interpret=er >= 20))
    cats = sorted(x.category.unique()); code = x.category.map({c: i for i, c in enumerate(cats)}).values; K = len(cats)
    sets_ = {"all": np.ones(len(x), bool), "auto": ~(hold | x.amb.values), "held_correct": hold & x.ok.values}
    def metr(idx):
        full = np.bincount(code[idx], minlength=K).astype(float)
        out = {}
        for nm in ["auto", "held_correct"]:
            sub = np.bincount(code[idx][sets_[nm][idx]], minlength=K).astype(float); out[nm] = dist(sub, full)
        return out
    pt = metr(np.arange(len(x))); boots = {k: [] for k in pt}
    for _ in range(2000):
        for k, v in metr(rng.integers(0, len(x), len(x))).items(): boots[k].append(v)
    for k in pt:
        bb = np.array(boots[k])
        for j, mn in enumerate(["KL", "TV", "JS"]):
            rows5d.append(dict(set=name, subset=k, metric=mn, value=pt[k][j], ci_lo=np.percentile(bb[:, j], 2.5), ci_hi=np.percentile(bb[:, j], 97.5)))
pd.DataFrame(rows5).to_csv(os.path.join(a.out, "d45_group_selection.csv"), index=False, float_format="%.4f")
pd.DataFrame(rows5d).to_csv(os.path.join(a.out, "d45_distribution_distance.csv"), index=False, float_format="%.4f")

# ---- 6. 분포 이동
qs = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]; rows6 = []
dec = np.quantile(calib.answer_mass, np.linspace(0, 1, 11)); dec[0], dec[-1] = -np.inf, np.inf
def psi(v):
    e = np.histogram(calib.answer_mass, dec)[0]/len(calib); o = np.histogram(v, dec)[0]/len(v); e, o = np.clip(e, 1e-4, None), np.clip(o, 1e-4, None); return float(np.sum((o-e)*np.log(o/e)))
for name, x in {"main_calib": calib, **SETS}.items():
    rows6.append(dict(set=name, n=len(x), **{f"q{int(q*100)}": float(np.quantile(x.answer_mass, q)) for q in qs}, psi_vs_calib=psi(x.answer_mass.values)))
pd.DataFrame(rows6).to_csv(os.path.join(a.out, "d45_shift.csv"), index=False, float_format="%.5f")

# ---- 8. Webis (영어)
if a.webis and os.path.exists(a.webis):
    w = pd.read_parquet(a.webis) if a.webis.endswith(".parquet") else pd.read_csv(a.webis)
    w = w.rename(columns={"id": "key"}); w["key"] = w.key.astype(str)
    w = sc[sc.group == "webis"].merge(w[["key", "label"]], on="key"); w["category"] = "webis"; w["process_type"] = "webis"
    w = prep(w); rows8 = []
    for name, x in {"main_test_ko": test, "webis_en": w}.items():
        am = x.answer_mass.values
        for t in TAUS:
            rows8.append(dict(set=name, tau=t, n=len(x), q05=np.quantile(am, 0.05), **outcome(x, am < t)))
    pd.DataFrame(rows8).to_csv(os.path.join(a.out, "d45_language.csv"), index=False, float_format="%.4f")
else:
    open(os.path.join(a.out, "d45_language_NOT_RUN.txt"), "w").write("Webis 라벨 파일 없음: 8항 미수행\n")
print("done", os.listdir(a.out))
