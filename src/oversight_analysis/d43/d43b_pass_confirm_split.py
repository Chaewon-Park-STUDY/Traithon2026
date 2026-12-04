"""d43b: d43의 자동 판정 오판을 pass(자동 통과)와 confirm(확정 후보)으로 나눠 집계. 사후·탐색적. 집계만 출력."""
import sys, numpy as np, pandas as pd
from scipy.stats import beta
SC, MF, HS, HM = sys.argv[1:5]
QCB, QN, TAU = 0.17167949676513672, 0.5799638032913208, 0.95
def cp(k, n, a=0.05):
    if n == 0: return (np.nan, np.nan)
    return (0.0 if k == 0 else beta.ppf(a/2, k, n-k+1), 1.0 if k == n else beta.ppf(1-a/2, k+1, n-k))
sc = pd.read_csv(SC, dtype={"key": str})
mf = pd.read_csv(MF, dtype={"news_id": str}, encoding="utf-8-sig").rename(columns={"news_id": "key"})
test = sc[sc.group == "main_test"].merge(mf[["key", "label", "category"]], on="key")
ho = pd.read_csv(HS, dtype={"key": str}).merge(pd.read_csv(HM, dtype={"key": str})[["key", "label", "category"]], on="key")
for name, x in [("main_test", test), ("d41_holdout", ho)]:
    x = x[~x.category.isin(["정치", "경제"])].copy()
    cb = (1 - x.p_cb <= QCB); nm = (x.p_cb <= QN)
    r = np.where(cb & ~nm, "confirm", np.where(nm & ~cb, "pass", "amb"))
    hold = (x.answer_mass < TAU).values
    r_eff = np.where(hold, "hold", r)
    y = x.label.values
    n = len(x); print(f"\n[{name}] 비민감 n={n}, clickbait={int(y.sum())}, normal={int((1-y).sum())}")
    for g in ["confirm", "pass", "amb", "hold"]:
        m = r_eff == g; print(f"  {g:8s} n={int(m.sum()):5d} ({m.mean()*100:5.1f}%)")
    pm = r_eff == "pass"; cm = r_eff == "confirm"
    pw = int((pm & (y == 1)).sum()); cw = int((cm & (y == 0)).sum())
    lo, hi = cp(pw, int(pm.sum())); print(f"  pass 중 실제 낚시성(자동 통과 미탐) {pw}/{int(pm.sum())} = {pw/pm.sum()*100:.2f}% (CI {lo*100:.2f}-{hi*100:.2f})")
    lo, hi = cp(cw, int(cm.sum())); print(f"  confirm 중 실제 정상(확정 후보 오탐) {cw}/{int(cm.sum())} = {cw/cm.sum()*100:.2f}% (CI {lo*100:.2f}-{hi*100:.2f})")
    ncb = int(y.sum()); lo, hi = cp(pw, ncb)
    print(f"  전체 낚시성 중 자동 통과로 빠진 비율 {pw}/{ncb} = {pw/ncb*100:.2f}% (CI {lo*100:.2f}-{hi*100:.2f})")
    ncn = int((1-y).sum()); print(f"  정상 중 확정 후보로 올라간 비율 {cw}/{ncn} = {cw/ncn*100:.2f}%")
    print(f"  pooled auto wrong {pw+cw}/{int((pm|cm).sum())} = {(pw+cw)/(pm|cm).sum()*100:.2f}%")
