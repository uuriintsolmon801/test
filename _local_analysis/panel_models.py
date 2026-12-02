"""패널 추정 도구 (numpy/scipy만 사용).

statsmodels/linearmodels를 이 환경(Python 3.15 arm64)에서 설치할 수 없어 직접 구현했다.
  - 집락(개인)-강건 표준오차를 쓰는 Pooled OLS
  - Swamy-Arora 확률효과(RE) FGLS 추정 + 집락-강건 표준오차 (비균형패널 지원)
  - Breusch-Pagan LM 검정 (비균형패널 형태)
검증: test_synthetic.py (밀집 GLS와의 일치, 모수 복원).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats


def _cluster_cov(X: np.ndarray, u: np.ndarray, g: np.ndarray, bread: np.ndarray) -> np.ndarray:
    """CR1 집락-강건 공분산."""
    N, K = X.shape
    ids, inv = np.unique(g, return_inverse=True)
    G = len(ids)
    Xu = X * u[:, None]
    S = np.zeros((G, K))
    np.add.at(S, inv, Xu)
    meat = S.T @ S
    c = (G / (G - 1)) * ((N - 1) / (N - K))
    return c * bread @ meat @ bread


def _result(names, beta, V, n_obs, n_groups, extra=None):
    se = np.sqrt(np.diag(V))
    z = beta / se
    p = 2 * (1 - stats.norm.cdf(np.abs(z)))
    lo, hi = beta - 1.96 * se, beta + 1.96 * se
    tab = pd.DataFrame({"계수": beta, "SE(집락강건)": se, "z": z, "p": p, "CI하한": lo, "CI상한": hi}, index=names)
    tab.attrs.update(dict(n_obs=n_obs, n_groups=n_groups, **(extra or {})))
    return tab


def pooled_ols(y, X, groups, names, w=None):
    y = np.asarray(y, float); X = np.asarray(X, float); g = np.asarray(groups)
    if w is not None:
        s = np.sqrt(np.asarray(w, float)); y = y * s; X = X * s[:, None]
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    V = _cluster_cov(X, u, g, XtX_inv)
    return _result(names, beta, V, len(y), len(np.unique(g)))


def _within(M: np.ndarray, inv: np.ndarray, G: int, T: np.ndarray) -> np.ndarray:
    sums = np.zeros((G, M.shape[1])); np.add.at(sums, inv, M)
    return M - (sums / T[:, None])[inv]


def swamy_arora_components(y, X, groups, tv_cols):
    """σ_e², σ_u² 추정. tv_cols: X에서 시간가변 열의 인덱스(상수·시불변 제외)."""
    ids, inv, T = np.unique(groups, return_inverse=True, return_counts=True)
    G = len(ids)
    # within: 시간가변 열만
    Xw = _within(X[:, tv_cols], inv, G, T)
    yw = _within(y[:, None], inv, G, T)[:, 0]
    keep = Xw.std(axis=0) > 1e-12
    Xw = Xw[:, keep]
    bw = np.linalg.lstsq(Xw, yw, rcond=None)[0]
    ssr_w = float(((yw - Xw @ bw) ** 2).sum())
    k_w = np.linalg.matrix_rank(Xw)
    s2e = ssr_w / (len(y) - G - k_w)
    # between
    sy = np.zeros(G); np.add.at(sy, inv, y)
    sX = np.zeros((G, X.shape[1])); np.add.at(sX, inv, X)
    yb, Xb = sy / T, sX / T[:, None]
    bb = np.linalg.lstsq(Xb, yb, rcond=None)[0]
    ssr_b = float(((yb - Xb @ bb) ** 2).sum())
    k_b = np.linalg.matrix_rank(Xb)
    s2u = max(0.0, ssr_b / (G - k_b) - s2e * np.mean(1.0 / T))
    return s2e, s2u, T, inv


def random_effects(y, X, groups, names, tv_cols, w=None):
    """Swamy-Arora RE (비균형 가능). 반환: 계수표, 분산성분."""
    y = np.asarray(y, float); X = np.asarray(X, float); g = np.asarray(groups)
    s2e, s2u, T, inv = swamy_arora_components(y, X, g, tv_cols)
    theta = 1.0 - np.sqrt(s2e / (s2e + T * s2u))          # 개인별
    G = len(T)
    ybar = np.zeros(G); np.add.at(ybar, inv, y); ybar /= T
    Xbar = np.zeros((G, X.shape[1])); np.add.at(Xbar, inv, X); Xbar /= T[:, None]
    th = theta[inv]
    ys = y - th * ybar[inv]
    Xs = X - th[:, None] * Xbar[inv]
    if w is not None:
        s = np.sqrt(np.asarray(w, float)); ys = ys * s; Xs = Xs * s[:, None]
    XtX_inv = np.linalg.pinv(Xs.T @ Xs)
    beta = XtX_inv @ Xs.T @ ys
    u = ys - Xs @ beta
    V = _cluster_cov(Xs, u, g, XtX_inv)
    rho = s2u / (s2u + s2e) if (s2u + s2e) > 0 else np.nan
    return _result(names, beta, V, len(y), G,
                   dict(sigma_e2=s2e, sigma_u2=s2u, rho=rho, theta_mean=float(theta.mean()))), dict(
        sigma_e2=s2e, sigma_u2=s2u, rho=rho, theta=theta)


def bp_lm(resid, groups):
    """Breusch-Pagan LM (H0: σ_u²=0). 비균형패널 형태. 자유도 1."""
    e = np.asarray(resid, float)
    ids, inv, T = np.unique(groups, return_inverse=True, return_counts=True)
    se = np.zeros(len(ids)); np.add.at(se, inv, e)
    A = (se ** 2).sum() / (e ** 2).sum()
    denom = 2 * (T * (T - 1)).sum()
    lm = (len(e) ** 2 / denom) * (A - 1) ** 2 if denom > 0 else np.nan
    return lm, 1 - stats.chi2.cdf(lm, 1)


def dense_gls_check(y, X, groups, s2e, s2u):
    """소표본용 밀집 GLS (RE FGLS와 일치해야 함)."""
    ids = np.unique(groups)
    n = len(y)
    Om_inv = np.zeros((n, n))
    for gi in ids:
        idx = np.where(groups == gi)[0]
        Ti = len(idx)
        Om = s2e * np.eye(Ti) + s2u * np.ones((Ti, Ti))
        Om_inv[np.ix_(idx, idx)] = np.linalg.inv(Om)
    return np.linalg.solve(X.T @ Om_inv @ X, X.T @ Om_inv @ y)
