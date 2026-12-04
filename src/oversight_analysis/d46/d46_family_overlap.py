"""d46: 같은 원문에서 나온 변형(본문 앞 200자 일치)이 학습·보정과 시험·홀드아웃에 나뉘었는지 점검. 사후·탐색적. 집계만 출력.
미세조정 학습 세트는 d18_ft_dataset.py의 추출 코드를 같은 시드로 다시 실행해 재구성했다(학습 파일 자체를 쓰지 않음).
사용법: py -3 d46_family_overlap.py <clean_main.parquet> <split_manifest.csv> <ax_ft_scores.csv> <d41_scores.csv> <holdout_meta.csv>
입력은 로컬 전용(기사 본문 포함). 저장소에는 이 스크립트와 out 텍스트만 올린다.
"""
import sys, re, hashlib
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.stats import beta

CM, MF, SCF, D41, HM = sys.argv[1:6]
SEED = 20261102
QCB, QN, TAU = 0.17167949676513672, 0.5799638032913208, 0.95

man = pd.read_csv(MF, dtype={"news_id": str}, encoding="utf-8-sig")
held = set(man.news_id)
meta = pq.read_table(CM, columns=["news_id", "split", "process_type", "label", "hold", "flag_pii", "body"]).to_pandas()
meta["k"] = meta.body.map(lambda s: hashlib.sha1(re.sub(r"\s+", "", str(s))[:200].encode()).hexdigest())
meta = meta.drop(columns=["body"])

# d18과 같은 방식으로 미세조정 학습 기사 재구성
m = meta[(meta.split == "Training") & ~meta.hold & ~meta.flag_pii & meta.label.notna() & ~meta.news_id.isin(held)]
groups = {"direct_cb": m[(m.label == 1) & (m.process_type == "Direct")],
          "auto_cb": m[(m.label == 1) & (m.process_type == "Auto")],
          "normal": m[m.label == 0]}
pick, extra = [], []
for g, d in groups.items():
    s = d.sample(7000 + 700, random_state=SEED)
    pick += list(s.news_id[:7000]); extra += list(s.news_id[7000:])
ftids = set(pick) | set(extra[:2000])
ftkeys = set(meta[meta.news_id.isin(ftids)].k)
calkeys = set(meta[meta.news_id.isin(set(man[man.subset == "calib"].news_id))].k)
mi = meta.set_index("news_id")

tr_all = meta[meta.split == "Training"]; va = meta[meta.split == "Validation"]
tw = va.k.isin(set(tr_all.k))
print(f"[참고] Validation {len(va):,}건 중 Training 전체에 같은 키가 있는 기사 {int(tw.sum()):,} ({tw.mean()*100:.2f}%)")
print(f"[학습 재구성] 미세조정 학습 기사 {len(ftids):,}건, 고유 키 {len(ftkeys):,}, 보정 세트 키 {len(calkeys):,}")

sc = pd.read_csv(SCF, dtype={"key": str})
test = sc[sc.group == "main_test"].merge(man.rename(columns={"news_id": "key"})[["key", "label", "category"]], on="key")
hs = pd.read_csv(D41, dtype={"key": str})
hs = hs[hs.group == "holdout"].merge(pd.read_csv(HM, dtype={"key": str})[["key", "label", "category"]], on="key")


def cp(k, n, a=0.05):
    return (0.0 if k == 0 else beta.ppf(a/2, k, n-k+1), 1.0 if k == n else beta.ppf(1-a/2, k+1, n-k))


for name, x in [("main_test", test), ("d41_holdout", hs)]:
    x = x.copy(); x["k"] = x.key.map(mi.k)
    x["twin"] = x.k.isin(ftkeys); x["caltwin"] = x.k.isin(calkeys)
    print(f"\n[{name}] n={len(x):,}")
    print(f"  학습 기사와 같은 키: {int(x.twin.sum())}/{len(x)} ({x.twin.mean()*100:.2f}%)  | 보정 기사와 같은 키: {int(x.caltwin.sum())}/{len(x)} ({x.caltwin.mean()*100:.2f}%)")
    for lab, s in x.groupby("label"):
        print(f"    label={lab}: 학습 기사와 같은 키 {int(s.twin.sum())}/{len(s)} ({s.twin.mean()*100:.2f}%)")
    for nm, xx in [("전체", x), ("같은 키 기사 제외", x[~x.twin & ~x.caltwin])]:
        xx = xx[~xx.category.isin(["정치", "경제"])]
        cb = (1 - xx.p_cb <= QCB); nmk = (xx.p_cb <= QN)
        r = np.where(cb & ~nmk, "confirm", np.where(nmk & ~cb, "pass", "amb"))
        hold = (xx.answer_mass < TAU).values
        re_ = np.where(hold, "hold", r); y = xx.label.values
        pm = re_ == "pass"; cm = re_ == "confirm"
        pw = int((pm & (y == 1)).sum()); cw = int((cm & (y == 0)).sum()); ncb = int(y.sum())
        print(f"  {nm} (비민감 {len(xx):,}): 통과 {int(pm.sum())}건 중 클릭베이트 {pw} ({pw/pm.sum()*100:.2f}%), 후보 {int(cm.sum())}건 중 정상 {cw} ({cw/cm.sum()*100:.2f}%), 전체 클릭베이트 {ncb}건 중 통과 {pw} ({pw/ncb*100:.2f}%)")
