"""집계표(기초분석_결과.xlsx)만으로 가능한 심화 분석.

원자료(개인 단위 패널)가 없으므로 RE 모형·통제변수 회귀는 불가능하다.
여기서는 집계표에서 정확히 계산 가능한 것만 한다.
  A. 집계표 내부 일관성 점검
  B. 격차 수렴의 통계적 검정 (1년차 vs 5년차, 연차 추세 메타회귀)
  C. 수렴의 분해: 정규직 출발 집단의 이탈 vs 비정규직 출발 집단의 이동(디딤돌)
  D. 임금 격차의 % 환산
  E. 처치집단 간 관측 가능 특성 불균형(표준화 평균차)
  F. 연차별 잔존율(탈락 편의 신호)
"""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SRC = HERE / "source_기초분석_결과.xlsx"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
C1, C0 = "#1f77b4", "#d95f02"

x = pd.read_excel(SRC, sheet_name=None)
cmp_ = x["연차별_집단비교"]
st = x["기초통계"]
res = {}  # 보고서용 수치

# ---------- A. 일관성 ----------
chk = []
for _, r in cmp_.iterrows():
    t = r["차이(정규-비정규)"] / r["차이_표준오차"]
    chk.append(abs(t - r["Welch_t"]))
chk_t = max(chk)
# 연차별 평균·N으로 통합 평균 재구성
pool = {}
for g, gname in [(1, "첫 일자리 정규직"), (0, "첫 일자리 비정규직")]:
    for var, lab in [("정규직 비율", "연차 통합 정규직 여부(1=정규직)"), ("로그실질임금", "로그실질임금(2020년 가격)")]:
        col_n = "N_정규직출발" if g else "N_비정규직출발"
        col_m = "평균_정규직출발" if g else "평균_비정규직출발"
        s = cmp_[cmp_["결과변수"] == var]
        rebuilt = (s[col_n] * s[col_m]).sum() / s[col_n].sum()
        rep = st[(st["집단"] == gname) & (st["변수"] == lab)]["평균"].iloc[0]
        n_rep = st[(st["집단"] == gname) & (st["변수"] == lab)]["관측치수"].iloc[0]
        pool[(gname, var)] = (rebuilt, rep, int(s[col_n].sum()), int(n_rep))
res["chk_t"] = chk_t
res["pool"] = pool

# ---------- 보조 데이터 ----------
w = cmp_[cmp_["결과변수"] == "로그실질임금"].set_index("연차")
r_ = cmp_[cmp_["결과변수"] == "정규직 비율"].set_index("연차")
m = cmp_[cmp_["결과변수"] == "실질임금(2020년 만원)"].set_index("연차")
K = np.arange(1, 6)

# ---------- B. 수렴 검정 ----------
def diff_test(a, b, sa, sb):
    d = a - b
    se = math.hypot(sa, sb)
    z = d / se
    return d, se, z, 2 * (1 - stats.norm.cdf(abs(z)))

conv = []
for lab, tab, scale in [("로그임금 격차", w, 1), ("정규직 비율 격차(%p)", r_, 100), ("임금 격차(만원)", m, 1)]:
    g = tab["차이(정규-비정규)"].to_numpy() * scale
    se = tab["차이_표준오차"].to_numpy() * scale
    d, sed, z, p = diff_test(g[0], g[4], se[0], se[4])
    # 가중 최소제곱 메타회귀: gap_k = a + b*k (연차 간 상관 무시 → 표준오차 다소 보수적/불확실)
    Wt = 1 / se**2
    X = np.c_[np.ones(5), K]
    cov = np.linalg.inv(X.T @ (X * Wt[:, None]))
    beta = cov @ X.T @ (Wt * g)
    sb_ = math.sqrt(cov[1, 1])
    conv.append({
        "지표": lab, "1년차": g[0], "5년차": g[4], "변화(5-1)": -d, "변화_SE": sed,
        "z": -z, "p": p, "연차당 기울기": beta[1], "기울기_SE": sb_,
        "기울기_p": 2 * (1 - stats.norm.cdf(abs(beta[1] / sb_))),
    })
conv = pd.DataFrame(conv)

# ---------- C. 수렴 분해 ----------
dec = []
p1 = r_["평균_정규직출발"].to_numpy(); n1 = r_["N_정규직출발"].to_numpy()
p0 = r_["평균_비정규직출발"].to_numpy(); n0 = r_["N_비정규직출발"].to_numpy()
se1 = np.sqrt(p1 * (1 - p1) / n1); se0 = np.sqrt(p0 * (1 - p0) / n0)
ch1 = p1[4] - p1[0]; ch0 = p0[4] - p0[0]
se_ch1 = math.hypot(se1[0], se1[4]); se_ch0 = math.hypot(se0[0], se0[4])
gap_change = (p1[4] - p0[4]) - (p1[0] - p0[0])
share_catchup = ch0 / (-gap_change)
res["dec"] = dict(ch1=ch1, ch0=ch0, se_ch1=se_ch1, se_ch0=se_ch0, gap_change=gap_change, share_catchup=share_catchup,
                  z1=ch1 / se_ch1, z0=ch0 / se_ch0)
# 비정규직 출발자의 정규직 전환 속도(연차별 증가분)
step = np.diff(p0)
res["step"] = step

# ---------- D. % 환산 ----------
pct = pd.DataFrame({
    "연차": K,
    "로그격차": w["차이(정규-비정규)"].to_numpy(),
    "격차_%": (np.exp(w["차이(정규-비정규)"].to_numpy()) - 1) * 100,
    "CI하한_%": (np.exp(w["차이_95%CI하한"].to_numpy()) - 1) * 100,
    "CI상한_%": (np.exp(w["차이_95%CI상한"].to_numpy()) - 1) * 100,
    "격차_만원": m["차이(정규-비정규)"].to_numpy(),
    "비정규직 평균 대비_%": m["차이(정규-비정규)"].to_numpy() / m["평균_비정규직출발"].to_numpy() * 100,
})

# ---------- E. 불균형 ----------
pers = st[st["단위"] == "개인"]
rows = []
vars_ = ["성별(여성=1)", "졸업 당시 나이", "학력 코드(1=전문대, 2=4년제, 3=대학원)",
         "대학 소재지 수도권(1=수도권, 0=비수도권/결측)",
         "첫 일자리 기업규모 코드(0=결측, 1=1~29, 2=30~299, 3=300+)", "졸업연도"]
short = {"성별(여성=1)": "여성", "졸업 당시 나이": "졸업 당시 나이",
         "학력 코드(1=전문대, 2=4년제, 3=대학원)": "학력 코드",
         "대학 소재지 수도권(1=수도권, 0=비수도권/결측)": "수도권 대학",
         "첫 일자리 기업규모 코드(0=결측, 1=1~29, 2=30~299, 3=300+)": "첫 직장 기업규모 코드",
         "졸업연도": "졸업연도"}
for v in vars_:
    a = pers[(pers["집단"] == "첫 일자리 정규직") & (pers["변수"] == v)].iloc[0]
    b = pers[(pers["집단"] == "첫 일자리 비정규직") & (pers["변수"] == v)].iloc[0]
    sp = math.sqrt((a["표준편차"] ** 2 + b["표준편차"] ** 2) / 2)
    smd = (a["평균"] - b["평균"]) / sp
    se = math.sqrt(a["표준편차"] ** 2 / a["관측치수"] + b["표준편차"] ** 2 / b["관측치수"])
    t = (a["평균"] - b["평균"]) / se
    rows.append({"변수": short[v], "정규직 출발": a["평균"], "비정규직 출발": b["평균"], "SMD": smd,
                 "t": t, "p": 2 * (1 - stats.norm.cdf(abs(t)))})
bal = pd.DataFrame(rows)

# ---------- F. 잔존율 ----------
tot1, tot0 = 1374, 427
ret = pd.DataFrame({
    "연차": K,
    "정규직 출발 관측률": n1 / tot1,
    "비정규직 출발 관측률": n0 / tot0,
})
zs, ps = [], []
for a, b in zip(n1, n0):
    pp = (a + b) / (tot1 + tot0)
    se = math.sqrt(pp * (1 - pp) * (1 / tot1 + 1 / tot0))
    z = (a / tot1 - b / tot0) / se
    zs.append(z); ps.append(2 * (1 - stats.norm.cdf(abs(z))))
ret["z"] = zs; ret["p"] = ps

# ---------- 저장 ----------
with pd.ExcelWriter(OUT / "deep_results.xlsx") as xw:
    conv.to_excel(xw, sheet_name="B_수렴검정", index=False)
    pd.DataFrame({"연차": K, "정규직출발_정규직비율": p1, "비정규직출발_정규직비율": p0,
                  "SE1": se1, "SE0": se0}).to_excel(xw, sheet_name="C_전환경로", index=False)
    pct.to_excel(xw, sheet_name="D_임금격차_환산", index=False)
    bal.to_excel(xw, sheet_name="E_불균형", index=False)
    ret.to_excel(xw, sheet_name="F_잔존율", index=False)

# ---------- 그림 ----------
# 1) 임금 격차 % + CI
fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=160)
ax.errorbar(K, pct["격차_%"], yerr=[pct["격차_%"] - pct["CI하한_%"], pct["CI상한_%"] - pct["격차_%"]],
            marker="o", lw=2, capsize=3, color=C1)
for k, v in zip(K, pct["격차_%"]):
    ax.annotate(f"{v:.1f}%", (k, v), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
ax.set_xticks(K, [f"{k}년차" for k in K]); ax.set_ylabel("정규직 출발 - 비정규직 출발 임금격차(%)")
ax.set_title("그림 A. 연차별 임금 격차(로그격차를 %로 환산, 95% CI)"); ax.grid(axis="y", alpha=.25)
ax.set_ylim(0, None); fig.tight_layout(); fig.savefig(OUT / "A_임금격차_퍼센트.png"); plt.close(fig)

# 2) 정규직 전환 경로
fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=160)
for p, s, c, lab in [(p1, se1, C1, "정규직 출발"), (p0, se0, C0, "비정규직 출발")]:
    ax.errorbar(K, p * 100, yerr=1.96 * s * 100, marker="o", lw=2, capsize=3, color=c, label=lab)
    for k, v in zip(K, p):
        ax.annotate(f"{v*100:.0f}", (k, v * 100), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color=c)
ax.set_ylim(0, 105); ax.set_xticks(K, [f"{k}년차" for k in K]); ax.set_ylabel("해당 연차 정규직 비율(%)")
ax.set_title("그림 B. 정규직 비율 경로: 수렴은 대부분 비정규직 출발자의 전환에서 나온다")
ax.legend(frameon=False, loc="lower right"); ax.grid(axis="y", alpha=.25)
fig.tight_layout(); fig.savefig(OUT / "B_정규직전환경로.png"); plt.close(fig)

# 3) 불균형 love plot
fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=160)
b2 = bal.iloc[::-1]
ax.barh(b2["변수"], b2["SMD"], color=[C0 if abs(v) >= 0.1 else "#999" for v in b2["SMD"]])
ax.axvline(0, color="k", lw=.8)
for v in (-0.1, 0.1): ax.axvline(v, color="gray", ls="--", lw=.8)
ax.set_xlabel("표준화 평균차 (정규직 출발 - 비정규직 출발)")
ax.set_title("그림 C. 처치집단 간 관측 특성 불균형 (|SMD| ≥ 0.1 강조)")
fig.tight_layout(); fig.savefig(OUT / "C_불균형_SMD.png"); plt.close(fig)

# 4) 잔존율
fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
ax.plot(K, ret["정규직 출발 관측률"] * 100, marker="o", lw=2, color=C1, label="정규직 출발")
ax.plot(K, ret["비정규직 출발 관측률"] * 100, marker="o", lw=2, color=C0, label="비정규직 출발")
ax.set_ylim(40, 75); ax.set_xticks(K, [f"{k}년차" for k in K]); ax.set_ylabel("해당 연차 임금 관측 비율(%)")
ax.set_title("그림 D. 연차별 관측 비율 (집단 총인원 대비)"); ax.legend(frameon=False); ax.grid(axis="y", alpha=.25)
fig.tight_layout(); fig.savefig(OUT / "D_관측률.png"); plt.close(fig)

# ---------- 콘솔 ----------
pd.set_option("display.width", 220, "display.max_columns", 30)
print("A. max|t - diff/SE| =", round(chk_t, 4))
for k, v in pool.items(): print("   통합평균 재구성", k, "재구성 %.4f 보고 %.4f | N %d vs %d" % v)
print("\nB.\n", conv.round(4).to_string(index=False))
print("\nC.", {k: round(v, 4) for k, v in res["dec"].items()}, "\n   연차별 비정규직출발자 증가분(%p):", (step * 100).round(1))
print("\nD.\n", pct.round(2).to_string(index=False))
print("\nE.\n", bal.round(3).to_string(index=False))
print("\nF.\n", ret.round(4).to_string(index=False))
