"""d43c: 정치·경제를 포함한 전체 사람 검토 비율(문서의 33.1%/35.3% 근거). 사후·탐색적. 집계만 출력.
사용: python d43c_all_human_share.py <ax_ft_scores.csv> <split_manifest.csv> <d41_scores.csv> <holdout_meta.csv>
정의: 사람 검토 = (정치·경제 전부) + (비민감 중 hold 또는 애매). d43b와 같은 q·tau를 쓴다.
"""
import sys, numpy as np, pandas as pd
from scipy.stats import beta
SC, MF, HS, HM = sys.argv[1:5]
QCB, QN, TAU = 0.17167949676513672, 0.5799638032913208, 0.95
def cp(k, n, a=0.05):
    return (0.0 if k == 0 else beta.ppf(a/2, k, n-k+1), 1.0 if k == n else beta.ppf(1-a/2, k+1, n-k))
sc = pd.read_csv(SC, dtype={"key": str})
mf = pd.read_csv(MF, dtype={"news_id": str}, encoding="utf-8-sig").rename(columns={"news_id": "key"})
test = sc[sc.group == "main_test"].merge(mf[["key", "label", "category"]], on="key")
ho = pd.read_csv(HS, dtype={"key": str}).merge(pd.read_csv(HM, dtype={"key": str})[["key", "label", "category"]], on="key")
for name, x in [("main_test", test), ("d41_holdout", ho)]:
    n_all = len(x)
    sens = x.category.isin(["정치", "경제"])
    y = x[~sens]
    cb = (1 - y.p_cb <= QCB); nm = (y.p_cb <= QN)
    auto = (cb ^ nm) & (y.answer_mass >= TAU)          # confirm 또는 pass
    human_ns = int((~auto).sum())
    human = human_ns + int(sens.sum())
    lo, hi = cp(human, n_all)
    print(f"[{name}] 전체 n={n_all}, 정치·경제 n={int(sens.sum())}, 비민감 n={len(y)}")
    print(f"  비민감 중 사람 {human_ns}/{len(y)} = {human_ns/len(y)*100:.2f}%  (문서 7.0% / 9.2%와 비교)")
    print(f"  전체 사람 검토 {human}/{n_all} = {human/n_all*100:.2f}% (CP 95% {lo*100:.1f}-{hi*100:.1f})  (문서 33.1 / 35.3%와 비교)")
