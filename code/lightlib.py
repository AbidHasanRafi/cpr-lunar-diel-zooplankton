"""
lightlib.py - shared helpers for the CPR light-regime analysis.

Contents
--------
* sun_moon()      : low-precision (arc-minute) solar and lunar ephemeris
                    (P. Schlyter's "How to compute planetary positions"),
                    giving sun/moon altitude, solar hour, moon illumination.
* fit_qpoisson()  : quasi-Poisson (log link) GLM by IRLS with step-halving and
                    tow-clustered sandwich covariance.
* fit_fe_ols()    : OLS with absorbed fixed effects + cluster-robust covariance
                    (used as an independent, assumption-light sensitivity check).
* meta_re()       : DerSimonian-Laird random-effects pooling.
* bh_fdr()        : Benjamini-Hochberg q-values.
"""
import numpy as np

# --------------------------------------------------------------------------
# Astronomy
# --------------------------------------------------------------------------
RAD = np.pi / 180.0


def _rev(x):
    return x - 360.0 * np.floor(x / 360.0)


def sun_moon(unix_seconds, lat_deg, lon_deg):
    """Return dict of arrays: sun_alt, sun_dec, solar_hour, moon_alt,
    moon_illum.  Inputs are arrays (UTC unix seconds, deg N, deg E)."""
    jd = unix_seconds / 86400.0 + 2440587.5
    d = jd - 2451543.5                      # days since 1999-12-31 00:00 UT
    lat = lat_deg * RAD
    ecl = (23.4393 - 3.563e-7 * d) * RAD

    # ---- Sun ------------------------------------------------------------
    ws = 282.9404 + 4.70935e-5 * d
    es = 0.016709 - 1.151e-9 * d
    Ms = _rev(356.0470 + 0.9856002585 * d)
    Es = Ms + (180 / np.pi) * es * np.sin(Ms * RAD) * (1 + es * np.cos(Ms * RAD))
    xv = np.cos(Es * RAD) - es
    yv = np.sqrt(1 - es ** 2) * np.sin(Es * RAD)
    vs = np.arctan2(yv, xv)
    rs = np.sqrt(xv ** 2 + yv ** 2)
    lon_sun = vs + ws * RAD
    xs, ys = rs * np.cos(lon_sun), rs * np.sin(lon_sun)
    ra_s = np.arctan2(ys * np.cos(ecl), xs)
    dec_s = np.arcsin(np.sin(ecl) * np.sin(lon_sun))

    gmst = _rev(280.46061837 + 360.98564736629 * (jd - 2451545.0))
    lst = (gmst + lon_deg) * RAD
    ha_s = lst - ra_s
    sin_alt_s = np.sin(lat) * np.sin(dec_s) + np.cos(lat) * np.cos(dec_s) * np.cos(ha_s)
    sun_alt = np.degrees(np.arcsin(np.clip(sin_alt_s, -1, 1)))
    solar_hour = (np.degrees(ha_s) / 15.0 + 12.0) % 24.0

    # ---- Moon -----------------------------------------------------------
    N = _rev(125.1228 - 0.0529538083 * d)
    inc = 5.1454
    wm = _rev(318.0634 + 0.1643573223 * d)
    a = 60.2666
    em = 0.054900
    Mm = _rev(115.3654 + 13.0649929509 * d)
    Em = Mm + (180 / np.pi) * em * np.sin(Mm * RAD) * (1 + em * np.cos(Mm * RAD))
    for _ in range(3):                      # refine Kepler solution
        Em = Em - (Em - (180 / np.pi) * em * np.sin(Em * RAD) - Mm) / (1 - em * np.cos(Em * RAD))
    xv = a * (np.cos(Em * RAD) - em)
    yv = a * np.sqrt(1 - em ** 2) * np.sin(Em * RAD)
    vm = np.arctan2(yv, xv)
    rm = np.sqrt(xv ** 2 + yv ** 2)
    vw = vm + wm * RAD
    xh = rm * (np.cos(N * RAD) * np.cos(vw) - np.sin(N * RAD) * np.sin(vw) * np.cos(inc * RAD))
    yh = rm * (np.sin(N * RAD) * np.cos(vw) + np.cos(N * RAD) * np.sin(vw) * np.cos(inc * RAD))
    zh = rm * np.sin(vw) * np.sin(inc * RAD)
    lon_m = np.degrees(np.arctan2(yh, xh))
    lat_m = np.degrees(np.arctan2(zh, np.sqrt(xh ** 2 + yh ** 2)))
    # principal perturbations
    Ls = ws + Ms
    Lm = Mm + wm + N
    D = Lm - Ls
    F = Lm - N
    S = lambda x: np.sin(x * RAD)
    lon_m = lon_m + (-1.274 * S(Mm - 2 * D) + 0.658 * S(2 * D) - 0.186 * S(Ms)
                     - 0.059 * S(2 * Mm - 2 * D) - 0.057 * S(Mm - 2 * D + Ms)
                     + 0.053 * S(Mm + 2 * D) + 0.046 * S(2 * D - Ms) + 0.041 * S(Mm - Ms)
                     - 0.035 * S(D) - 0.031 * S(Mm + Ms) - 0.015 * S(2 * F - 2 * D)
                     + 0.011 * S(Mm - 4 * D))
    lat_m = lat_m + (-0.173 * S(F - 2 * D) - 0.055 * S(Mm - F - 2 * D) - 0.046 * S(Mm + F - 2 * D)
                     + 0.033 * S(F + 2 * D) + 0.017 * S(2 * Mm + F))
    lm, bm = lon_m * RAD, lat_m * RAD
    x = np.cos(lm) * np.cos(bm)
    y = np.sin(lm) * np.cos(bm)
    z = np.sin(bm)
    ye = y * np.cos(ecl) - z * np.sin(ecl)
    ze = y * np.sin(ecl) + z * np.cos(ecl)
    ra_m = np.arctan2(ye, x)
    dec_m = np.arcsin(np.clip(ze, -1, 1))
    ha_m = lst - ra_m
    sin_alt_m = np.sin(lat) * np.sin(dec_m) + np.cos(lat) * np.cos(dec_m) * np.cos(ha_m)
    alt_m = np.arcsin(np.clip(sin_alt_m, -1, 1))
    # topocentric (parallax) correction; rm is in Earth radii
    alt_m_topo = alt_m - np.arcsin(np.clip(np.cos(alt_m) / rm, -1, 1))
    moon_alt = np.degrees(alt_m_topo)
    # illuminated fraction from geocentric elongation
    lon_sun_deg = np.degrees(lon_sun)
    cos_el = np.cos(bm) * np.cos((lon_m - lon_sun_deg) * RAD)
    moon_illum = (1 - cos_el) / 2.0

    return dict(sun_alt=sun_alt, sun_dec=np.degrees(dec_s), solar_hour=solar_hour,
                moon_alt=moon_alt, moon_illum=moon_illum)


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def _cluster_starts(codes):
    """codes must be sorted (non-decreasing) -> start indices of each cluster."""
    return np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])


def _deviance(y, mu):
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(y > 0, y * np.log(y / mu), 0.0)
    return 2.0 * np.sum(t - (y - mu))


def fit_qpoisson(X, y, cl, maxit=40, tol=1e-7, ridge=1e-8):
    """Quasi-Poisson GLM, log link; tow-clustered sandwich covariance.
    X : (n,p) with intercept in column 0.   cl : sorted cluster codes (n,).
    Returns beta, V (p,p), phi, n_clusters, converged."""
    n, p = X.shape
    m0 = max(y.mean(), 1e-3)
    beta = np.zeros(p)
    beta[0] = np.log(m0)
    eta = X @ beta
    mu = np.exp(eta)
    dev = _deviance(y, mu)
    conv = False
    for it in range(maxit):
        z = eta + (y - mu) / mu
        XtW = X.T * mu
        A = XtW @ X + ridge * np.eye(p)
        b_new = np.linalg.solve(A, XtW @ z)
        step = 1.0
        for _ in range(12):                              # step halving
            b_try = beta + step * (b_new - beta)
            eta_try = np.clip(X @ b_try, -25, 18)
            mu_try = np.exp(eta_try)
            dev_try = _deviance(y, mu_try)
            if np.isfinite(dev_try) and dev_try <= dev + 1e-9 * abs(dev):
                break
            step *= 0.5
        delta = np.max(np.abs(b_try - beta))
        beta, eta, mu, dev_old, dev = b_try, eta_try, mu_try, dev, dev_try
        if delta < tol or abs(dev_old - dev) < 1e-10 * (abs(dev) + 1e-10):
            conv = True
            break
    # sandwich
    A = (X.T * mu) @ X + ridge * np.eye(p)
    Ainv = np.linalg.inv(A)
    S = X * (y - mu)[:, None]
    st = _cluster_starts(cl)
    Sg = np.add.reduceat(S, st, axis=0)
    G = len(st)
    B = Sg.T @ Sg
    V = Ainv @ B @ Ainv * (G / max(G - 1, 1)) * ((n - 1) / max(n - p, 1))
    phi = np.sum((y - mu) ** 2 / mu) / max(n - p, 1)
    return beta, V, phi, G, conv


def _wdemean(A, w, g, K, sw):
    """weighted within-group demeaning of columns of A (n,k) (groups g in 0..K-1)."""
    A = np.asarray(A, float)
    out = np.empty_like(A)
    for j in range(A.shape[1]):
        out[:, j] = A[:, j] - (np.bincount(g, weights=w * A[:, j], minlength=K) / np.maximum(sw, 1e-300))[g]
    return out


def fit_ppml_fe(X, y, g, maxit=80, tol=1e-6, ridge=1e-9):
    """Poisson pseudo-ML with ONE absorbed fixed effect (groups g, sorted codes) and
    group-clustered sandwich covariance (cluster = fixed-effect group, here calendar year-month).
    X has NO intercept (absorbed).  Groups with <2 rows or all-zero counts are dropped (they carry no information).
    Returns beta, V, phi, n_groups, converged, n_used."""
    K = int(g.max()) + 1
    cnt = np.bincount(g, minlength=K)
    sy = np.bincount(g, weights=y, minlength=K)
    keep = (cnt[g] > 1) & (sy[g] > 0)
    X, y, g = X[keep], y[keep], g[keep]
    n, p = X.shape
    sy = np.bincount(g, weights=y, minlength=K)
    beta = np.zeros(p)

    def profile(b):
        xb = X @ b
        xb = xb - np.bincount(g, weights=xb, minlength=K)[g] / np.maximum(np.bincount(g, minlength=K), 1)[g]   # centre for stability
        ex = np.exp(np.clip(xb, -30, 30))
        sex = np.bincount(g, weights=ex, minlength=K)
        mu = ex * (sy / np.maximum(sex, 1e-300))[g]
        return mu

    mu = profile(beta)
    dev = _deviance(y, mu)
    conv = False
    for it in range(maxit):
        sw = np.bincount(g, weights=mu, minlength=K)
        Xt = _wdemean(X, mu, g, K, sw)
        A = (Xt.T * mu) @ Xt + ridge * np.eye(p)
        sc = X.T @ (y - mu)
        step = np.linalg.solve(A, sc)
        t = 1.0
        for _ in range(15):
            b_try = beta + t * step
            mu_try = profile(b_try)
            dev_try = _deviance(y, mu_try)
            if np.isfinite(dev_try) and dev_try <= dev + 1e-10 * abs(dev):
                break
            t *= 0.5
        delta = np.max(np.abs(b_try - beta))
        dev_old = dev
        beta, mu, dev = b_try, mu_try, dev_try
        if delta < tol or abs(dev_old - dev) < 1e-9 * (abs(dev) + 1e-10):
            conv = True
            break
    if not conv and delta < 1e-4:           # flat likelihood (very sparse taxa): practically converged
        conv = True
    sw = np.bincount(g, weights=mu, minlength=K)
    Xt = _wdemean(X, mu, g, K, sw)
    A = (Xt.T * mu) @ Xt + ridge * np.eye(p)
    Ainv = np.linalg.inv(A)
    st = _cluster_starts(g)
    Sg = np.add.reduceat(X * (y - mu)[:, None], st, axis=0)
    G = len(st)
    V = Ainv @ (Sg.T @ Sg) @ Ainv * (G / max(G - 1, 1)) * ((n - 1) / max(n - p - G, 1))
    phi = np.sum((y - mu) ** 2 / mu) / max(n - p - G, 1)
    return beta, V, phi, G, conv, n


def fit_fe_ols(Xl, y, fe, cl):
    """OLS of y on light columns Xl (n,k) after absorbing fixed effects `fe`
    (integer codes 0..K-1) ; cluster-robust SE by `cl` (sorted codes).
    Returns beta, V, n_used, n_fe_groups."""
    K = fe.max() + 1
    cnt = np.bincount(fe, minlength=K).astype(float)
    ok = cnt[fe] > 1                                       # drop singleton groups
    fe_u = fe[ok]
    yy = y[ok]
    XX = Xl[ok]
    cl_u = cl[ok]
    cnt = np.bincount(fe_u, minlength=K).astype(float)
    cnt[cnt == 0] = 1
    ym = np.bincount(fe_u, weights=yy, minlength=K) / cnt
    yt = yy - ym[fe_u]
    Xt = np.empty_like(XX, dtype=float)
    for j in range(XX.shape[1]):
        xm = np.bincount(fe_u, weights=XX[:, j], minlength=K) / cnt
        Xt[:, j] = XX[:, j] - xm[fe_u]
    XtX = Xt.T @ Xt + 1e-10 * np.eye(Xt.shape[1])
    b = np.linalg.solve(XtX, Xt.T @ yt)
    e = yt - Xt @ b
    st = _cluster_starts(cl_u)
    Sg = np.add.reduceat(Xt * e[:, None], st, axis=0)
    G = len(st)
    inv = np.linalg.inv(XtX)
    n = len(yy)
    kfe = len(np.unique(fe_u))
    V = inv @ (Sg.T @ Sg) @ inv * (G / max(G - 1, 1)) * ((n - 1) / max(n - Xt.shape[1] - kfe, 1))
    return b, V, n, kfe


def meta_re(beta, se):
    """DerSimonian-Laird random-effects mean. Returns (mean, se, tau2, I2, k)."""
    beta = np.asarray(beta, float)
    se = np.asarray(se, float)
    ok = np.isfinite(beta) & np.isfinite(se) & (se > 0)
    beta, se = beta[ok], se[ok]
    k = len(beta)
    if k == 0:
        return (np.nan,) * 4 + (0,)
    if k == 1:
        return beta[0], se[0], 0.0, 0.0, 1
    w = 1 / se ** 2
    fe = np.sum(w * beta) / np.sum(w)
    Q = np.sum(w * (beta - fe) ** 2)
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (Q - (k - 1)) / c) if c > 0 else 0.0
    ws = 1 / (se ** 2 + tau2)
    m = np.sum(ws * beta) / np.sum(ws)
    s = np.sqrt(1 / np.sum(ws))
    I2 = max(0.0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0.0
    return m, s, tau2, I2, k


def bh_fdr(p):
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    n = len(pv)
    if n == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q
