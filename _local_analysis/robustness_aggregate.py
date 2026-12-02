"""집계표 기반 추가 점검: 다중검정 보정, Lee(2009) 경계(탈락), E-value(미관측 교란)."""
import math, numpy as np, pandas as pd
from scipy import stats
x = pd.read_excel("source_기초분석_결과.xlsx", sheet_name=None)
c = x["연차별_집단비교"]

# 1) Holm 보정 (15개 연차×결과변수 검정). p가 0으로 반올림된 값은 t로 재계산
t = c["Welch_t"].to_numpy(); df = c["자유도"].to_numpy()
p = 2 * stats.t.sf(np.abs(t), df)
order = np.argsort(p); m = len(p); holm = np.empty(m); run = 0
for rank, i in enumerate(order):
    run = max(run, min(1, (m - rank) * p[i])); holm[i] = run
c2 = c[["연차", "결과변수"]].copy(); c2["p_재계산"] = p; c2["p_Holm"] = holm
print("1) Holm 보정 후 최대 p:", f"{holm.max():.2e}", "→ 15개 모두 유의" if holm.max() < .05 else "→ 일부 비유의")

# 2) Lee bounds (정규직 비율 결과, 관측률 차이로 인한 선택)
tot1, tot0 = 1374, 427
r = c[c["결과변수"] == "정규직 비율"]
rows = []
for _, q in r.iterrows():
    n1, n0, p1, p0 = q["N_정규직출발"], q["N_비정규직출발"], q["평균_정규직출발"], q["평균_비정규직출발"]
    s1, s0 = n1 / tot1, n0 / tot0
    if s1 >= s0:   # 정규직 출발 집단을 트림
        tr = (s1 - s0) / s1
        lo = max(0.0, (p1 - tr) / (1 - tr)) - p0      # 상위(정규직=1)부터 제거 → 하한
        hi = min(1.0, p1 / (1 - tr)) - p0
    else:          # 비정규직 출발 집단을 트림
        tr = (s0 - s1) / s0
        lo = p1 - min(1.0, p0 / (1 - tr))
        hi = p1 - max(0.0, (p0 - tr) / (1 - tr))
    rows.append(dict(연차=int(q["연차"]), 트림비율=tr, 점추정=p1 - p0, Lee하한=lo, Lee상한=hi))
lee = pd.DataFrame(rows)
print("\n2) Lee 경계 (정규직 비율 격차)\n", lee.round(3).to_string(index=False))

# 3) E-value (표준화 평균차 d ≈ 로그격차 / 통합 SD, 근사)
sd_pool = math.sqrt((0.289**2 * 4205 + 0.324**2 * 1280) / 5485)   # 기초통계의 집단별 통합 SD
ev = []
for _, q in c[c["결과변수"] == "로그실질임금"].iterrows():
    d = q["차이(정규-비정규)"] / sd_pool; dl = q["차이_95%CI하한"] / sd_pool
    f = lambda d: (lambda rr: rr + math.sqrt(rr * (rr - 1)))(math.exp(0.91 * d)) if d > 0 else 1.0
    ev.append(dict(연차=int(q["연차"]), d=d, E값_점추정=f(d), E값_CI하한=f(dl)))
ev = pd.DataFrame(ev)
print(f"\n3) E-value (통합 SD={sd_pool:.3f} 근사)\n", ev.round(2).to_string(index=False))

with pd.ExcelWriter("results/robustness_aggregate.xlsx") as xw:
    c2.to_excel(xw, sheet_name="Holm", index=False)
    lee.to_excel(xw, sheet_name="Lee경계", index=False)
    ev.to_excel(xw, sheet_name="E값", index=False)
