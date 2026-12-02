"""README 1-2 설계대로 주모형·강건성을 돌리는 스크립트 (개인 단위 패널 CSV 필요).

사용:  python run_main_models.py <klips_panel_unbalanced.csv> [--out DIR]
열(브랜치 코드북 기준): pid, k, reg1, reg_t, ln_rwage, female, age_g, edu3, major,
                        capital_univ, firm_size3, grad_y   (선택: year, weight)
산출: 계수표(xlsx)와 콘솔 요약. 결과는 연관성이며 인과효과가 아니다.

모형
  M1  Pooled OLS (개인 집락-강건 SE)        - 기준선
  M2  RE (Swamy-Arora, 집락-강건 SE)         - 주모형, BP LM으로 Pooled 대비 검정
  M3  RE + 통제변수                          - 성별·졸업연령·학력·전공·소재지·기업규모·졸업연도[·조사연도]
  M4  RE + 통제 + reg1×연차                   - 격차 궤적(H1의 '시간이 지나며 줄어드는가')
결과변수: ln_rwage(H1), reg_t(H2, 선형확률모형)
강건성: 균형패널(T=5) / 결측범주 없는 표본 / 이질성(성별·학력별)
FE는 reg1이 시간불변이라 식별 불가 → 쓰지 않음(README와 동일).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from panel_models import pooled_ols, random_effects, bp_lm


def design(df: pd.DataFrame, controls: bool, interact: bool):
    cols = [pd.Series(1.0, index=df.index, name="const"), df["reg1"].astype(float)]
    kd = pd.get_dummies(df["k"], prefix="k", drop_first=True).astype(float)
    cols.append(kd)
    if interact:
        cols.append(kd.mul(df["reg1"], axis=0).add_suffix("_x_reg1"))
    if controls:
        cols.append(df["female"].astype(float))
        cols.append(df["age_g"].astype(float).rename("age_g"))
        for v in ["edu3", "major", "firm_size3", "grad_y"]:
            cols.append(pd.get_dummies(df[v], prefix=v, drop_first=True).astype(float))
        cols.append(df["capital_univ"].astype(float))
        if "year" in df:
            cols.append(pd.get_dummies(df["year"], prefix="yr", drop_first=True).astype(float))
    X = pd.concat(cols, axis=1)
    X = X.loc[:, (X.std() > 1e-12) | (X.columns == "const")]
    return X


def fit(df, y_col, controls, interact, w_col=None):
    X = design(df, controls, interact)
    names = list(X.columns)
    tv = [i for i, c in enumerate(names) if c.startswith("k_") or c.startswith("yr_")]
    y = df[y_col].to_numpy(float); Xm = X.to_numpy(float); g = df["pid"].to_numpy()
    w = df[w_col].to_numpy(float) if w_col and w_col in df else None
    po = pooled_ols(y, Xm, g, names, w)
    re, comp = random_effects(y, Xm, g, names, tv, w)
    b = np.linalg.lstsq(Xm, y, rcond=None)[0]
    lm, p = bp_lm(y - Xm @ b, g)
    return po, re, comp, lm, p


def main():
    if len(sys.argv) < 2 or not Path(sys.argv[1]).is_file():
        sys.exit("CSV 경로를 인자로 주세요. 예: python run_main_models.py D:/klips/klips_panel_unbalanced.csv")
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(__file__).parent / "results_microdata"
    out.mkdir(exist_ok=True, parents=True)
    df = pd.read_csv(sys.argv[1], encoding="utf-8-sig")
    need = {"pid", "k", "reg1", "reg_t", "ln_rwage", "female", "age_g", "edu3", "major", "capital_univ", "firm_size3", "grad_y"}
    miss = need - set(df.columns)
    if miss:
        sys.exit(f"필수 열 누락: {sorted(miss)}")
    df = df[df["k"].between(1, 5)].dropna(subset=["pid", "k", "reg1"]).copy()
    print(f"표본: {df.pid.nunique():,}명, {len(df):,}관측치 (브랜치 기준 1,801명·5,485)")
    wc = "weight" if "weight" in df else None
    samples = {
        "전체(비균형)": df,
        "균형패널(T=5)": df[df.groupby("pid")["k"].transform("nunique") == 5],
        "결측범주 제외": df[(df["major"] != 0) & (df["firm_size3"] != 0)],
        "여성": df[df["female"] == 1], "남성": df[df["female"] == 0],
        "전문대": df[df["edu3"] == 1], "4년제 이상": df[df["edu3"] >= 2],
    }
    rows = []
    for y_col, lab in [("ln_rwage", "로그실질임금(H1)"), ("reg_t", "정규직 여부(H2, LPM)")]:
        for sname, sdf in samples.items():
            sdf = sdf.dropna(subset=[y_col])
            for mname, (ctrl, inter) in {"M2 RE": (False, False), "M3 RE+통제": (True, False), "M4 RE+통제+연차교호": (True, True)}.items():
                if sname != "전체(비균형)" and mname == "M4 RE+통제+연차교호" and sname not in ("전체(비균형)",):
                    continue
                try:
                    po, re, comp, lm, p = fit(sdf, y_col, ctrl, inter, wc)
                except Exception as e:  # 소표본 등에서 열 부족
                    print("  건너뜀", y_col, sname, mname, e); continue
                for term in [c for c in re.index if c == "reg1" or c.endswith("_x_reg1")]:
                    r = re.loc[term]
                    rows.append(dict(결과변수=lab, 표본=sname, 모형=mname, 항=term, 계수=r["계수"], SE=r["SE(집락강건)"],
                                     p=r["p"], CI하한=r["CI하한"], CI상한=r["CI상한"], N관측=re.attrs["n_obs"],
                                     N개인=re.attrs["n_groups"], rho=comp["rho"], BP_LM=lm, BP_p=p,
                                     PooledOLS_계수=po.loc[term, "계수"]))
    res = pd.DataFrame(rows)
    res.to_excel(out / "main_models.xlsx", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(res[(res["항"] == "reg1") & res["모형"].isin(["M2 RE", "M3 RE+통제"])].round(4).to_string(index=False))
    print("저장:", out / "main_models.xlsx")


if __name__ == "__main__":
    main()
