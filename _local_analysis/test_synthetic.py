"""panel_models.py 검증용. **합성 자료이며 연구 결과가 아니다.**"""
import numpy as np
import pandas as pd
from panel_models import pooled_ols, random_effects, bp_lm, dense_gls_check

rng = np.random.default_rng(20261202)
n = 1800
female = rng.binomial(1, .49, n)
reg1 = rng.binomial(1, 1 / (1 + np.exp(-(1.2 - .35 * female))))
u = rng.normal(0, .20, n)
rows = []
for i in range(n):
    ks = [k for k in range(1, 6) if rng.random() < .6]
    for k in ks:
        # 참값: reg1 격차 0.20 - 0.03*(k-1), 연차효과 0.04*(k-1), 여성 -0.05
        y = 5.0 + (.20 - .03 * (k - 1)) * reg1[i] + .04 * (k - 1) - .05 * female[i] + u[i] + rng.normal(0, .20)
        rows.append((i, k, reg1[i], female[i], y))
d = pd.DataFrame(rows, columns=["pid", "k", "reg1", "female", "y"])
d = d[d.groupby("pid")["pid"].transform("size") >= 1]
print(f"합성 표본: {d.pid.nunique()}명, {len(d)}관측치")

kd = pd.get_dummies(d["k"], prefix="k", drop_first=True).astype(float)
inter = kd.mul(d["reg1"], axis=0).add_suffix("_x_reg1")
X = pd.concat([pd.Series(1.0, index=d.index, name="const"), d[["reg1", "female"]], kd, inter], axis=1)
names = list(X.columns)
tv = [names.index(c) for c in names if c.startswith("k_")]
y = d["y"].to_numpy(); Xm = X.to_numpy(); g = d["pid"].to_numpy()

po = pooled_ols(y, Xm, g, names)
re, comp = random_effects(y, Xm, g, names, tv)
lm, p_lm = bp_lm(y - Xm @ np.linalg.lstsq(Xm, y, rcond=None)[0], g)
print(f"BP LM={lm:.1f} (p={p_lm:.3g}); σ_u²={comp['sigma_u2']:.4f} (참 0.04), σ_e²={comp['sigma_e2']:.4f} (참 0.04), ρ={comp['rho']:.3f} (참 0.5)")

truth = {"reg1": .20, "female": -.05, "k_2": .04, "k_3": .08, "k_4": .12, "k_5": .16,
         "k_2_x_reg1": -.03, "k_3_x_reg1": -.06, "k_4_x_reg1": -.09, "k_5_x_reg1": -.12}
print("\n계수 복원 (RE):")
ok = True
for k, t in truth.items():
    r = re.loc[k]; inside = r["CI하한"] <= t <= r["CI상한"]
    ok &= inside
    print(f"  {k:12s} 참 {t:+.3f} | 추정 {r['계수']:+.3f} [{r['CI하한']:+.3f},{r['CI상한']:+.3f}] {'OK' if inside else 'MISS'}")
print("95% CI 모두 참값 포함:", ok, "(10개 중 0~1개 이탈은 우연으로 가능)")

# 밀집 GLS와 일치 (소표본)
sub = d[d.pid < 120].reset_index(drop=True)
kd2 = pd.get_dummies(sub["k"], prefix="k", drop_first=True).astype(float)
X2 = pd.concat([pd.Series(1.0, index=sub.index, name="const"), sub[["reg1", "female"]], kd2], axis=1)
n2 = list(X2.columns); tv2 = [n2.index(c) for c in n2 if c.startswith("k_")]
re2, c2 = random_effects(sub["y"].to_numpy(), X2.to_numpy(), sub["pid"].to_numpy(), n2, tv2)
b_gls = dense_gls_check(sub["y"].to_numpy(), X2.to_numpy(), sub["pid"].to_numpy(), c2["sigma_e2"], c2["sigma_u2"])
print("\n밀집 GLS vs 구현 RE 최대 계수차:", float(np.abs(b_gls - re2["계수"].to_numpy()).max()))
