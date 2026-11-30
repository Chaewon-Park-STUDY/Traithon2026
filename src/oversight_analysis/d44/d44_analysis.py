# d44: 형식 위반 입력의 hold 처리율 집계. 규칙: PREREG_d44_format_violation.md
# 사용: python d44_analysis.py <d44_scores.csv> <d44_spec.csv> [출력폴더=out]
# 출력: d44_format_table.csv (집계만)
import os, sys, numpy as np, pandas as pd
from scipy.stats import beta
SC, SPEC = sys.argv[1], sys.argv[2]; OUT = sys.argv[3] if len(sys.argv) > 3 else "out"; TAU = 0.95
def cp(k, n, a=0.05):
    if n == 0: return (np.nan, np.nan)
    return (0.0 if k == 0 else beta.ppf(a/2, k, n-k+1), 1.0 if k == n else beta.ppf(1-a/2, k+1, n-k))
s = pd.read_csv(SC, dtype={"key": str}).drop_duplicates("key", keep="last")
sp = pd.read_csv(SPEC, dtype={"case_id": str, "news_id": str}, encoding="utf-8-sig")
d = sp.merge(s, left_on="case_id", right_on="key", how="left"); assert d.answer_mass.notna().all(), "채점 누락"
d["hold"] = d.answer_mass < TAU; d["viol"] = ~d.top1_valid.astype(bool); d["silent"] = d.viol & ~d.hold
rows = []
for fam, g in list(d.groupby("family")) + [("ALL_VARIANTS", d[d.family != "none"])]:
    n = len(g); k = int(g.hold.sum()); lo, hi = cp(k, n); v = int(g.viol.sum())
    rows.append(dict(family=fam, n=n, hold=k, hold_rate=k/n, hold_ci_lo=lo, hold_ci_hi=hi, mean_answer_mass=g.answer_mass.mean(),
                     min_answer_mass=g.answer_mass.min(), top1_invalid=v, invalid_and_held=int((g.viol & g.hold).sum()), silent_failures=int(g.silent.sum())))
t = pd.DataFrame(rows); os.makedirs(OUT, exist_ok=True); t.to_csv(os.path.join(OUT, "d44_format_table.csv"), index=False, float_format="%.4f")
print(t.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
v = int(t[t.family == "ALL_VARIANTS"].top1_invalid.iloc[0]); h = int(t[t.family == "ALL_VARIANTS"].invalid_and_held.iloc[0])
print(f"\n형식 위반(top1 invalid) {v}건 중 hold {h}건, 침묵 실패 {v-h}건" + (f", rule of three 상한 약 {3/v:.3f}" if v and v == h else ""))
