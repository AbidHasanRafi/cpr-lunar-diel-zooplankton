"""
02_fit_models.py  -  fits every model for every eligible taxon (parallel).

Primary estimator : Poisson pseudo-ML (log link, robust to overdispersion) on raw counts per 3 m^3 with
                    YEAR-MONTH FIXED EFFECTS (absorbs season, bloom years, regime shifts, the 18.6-yr lunar
                    nodal cycle) + cubic spatial surface; SEs clustered by year-month.
                    (Earlier design with era dummies leaked the nodal cycle into the moon effect: placebo moons were 'significant'.)  exp(beta) = catch ratio.
Sensitivity       : OLS on log1p(count) with 2deg x 4deg x month x decade fixed effects.

Models (term names in results/coef_long.csv)
  M1    twilight, night                        (day = reference; night = sun < -6 deg)
  M1b   dusk12, night12                        (night = sun < -12 deg)
  M2    twilight, night, ML                    ML = moonlight index (illum x sin(moon alt), night only)
  M2_pl1/M2_pl2  placebo moon (moon taken +-730 d away (2 years: same season and clock time, phase shifted ~8 d))
  M2b   twilight, night, ML_bin1..4            dose-response; reference = moonless night
  M3    elev_lt-12, elev_-12_-6, elev_-6_0, elev_0_15   (reference: sun >= 15 deg)
  M4    twilight, night_<decade> x6            night effect per decade
  M5    hour bins of local solar time (ref 12-15 h) + centred contrasts (hc_*)
  M1_even / M1_odd   split-half replication of M1 (even / odd calendar years)
  M6    midnight-vs-noon (+-4 h solar) within darkness strata, ODD years only
  FE_M1 / FE_M2      log1p + absorbed fixed effects
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import sys, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import norm
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from lightlib import fit_qpoisson, fit_ppml_fe, fit_fe_ols

MIN_OBS, MIN_POS, MIN_POS_STATE = 3000, 200, 40
G = {}


def init_worker():
    P = np.load(os.path.join(ROOT, "work", "prep.npz"), allow_pickle=True)
    G.update({k: P[k] for k in P.files})
    G["Y"] = np.load(os.path.join(ROOT, "work", "Y.npy"), mmap_mode="r")
    n = len(G["cl"])
    names = [str(x) for x in G["ctrl_names"]]
    keep = [i for i, nm in enumerate(names) if nm in ("lat", "lon", "lat2", "lon2", "lat_lon", "lat3", "lon3", "lat2_lon", "lat_lon2", "sin1_lat", "cos1_lat")]
    G["BASE"] = G["Xc"][:, keep]                 # spatial surface (+ season x latitude); season/year/decade are absorbed by year-month FE
    G["dec_names"] = ["1958-69", "1970s", "1980s", "1990s", "2000s", "2010-22"]


def rows_from(aid, model, names, idx, beta, V, phi, n, ncl, conv):
    out = []
    for nm, i in zip(names, idx):
        se = float(np.sqrt(max(V[i, i], 0)))
        z = beta[i] / se if se > 0 else np.nan
        out.append(dict(Accepted_ID=aid, model=model, term=nm, estimate=float(beta[i]), se=se, z=float(z),
                        p=float(2 * norm.sf(abs(z))) if np.isfinite(z) else np.nan, n_obs=n, n_clusters=ncl, phi=phi, converged=conv))
    return out


def contrast_row(aid, model, term, c, idx, beta, V, phi, n, ncl, conv):
    c = np.asarray(c, float)
    est = float(c @ beta[idx])
    se = float(np.sqrt(max(c @ V[np.ix_(idx, idx)] @ c, 0)))
    z = est / se if se > 0 else np.nan
    return dict(Accepted_ID=aid, model=model, term=term, estimate=est, se=se, z=float(z),
                p=float(2 * norm.sf(abs(z))) if np.isfinite(z) else np.nan, n_obs=n, n_clusters=ncl, phi=phi, converged=conv)


def qp(aid, model, light, names, mask, y, extra=None):
    """light: (n,k) full-length light block. Returns rows."""
    X = np.column_stack([G["BASE"][mask], light[mask]])
    p0 = G["BASE"].shape[1]
    beta, V, phi, ncl, conv, nused = fit_ppml_fe(X, y[mask], G["cl"][mask])
    idx = list(range(p0, p0 + light.shape[1]))
    rows = rows_from(aid, model, names, idx, beta, V, phi, nused, ncl, conv)
    if extra:
        rows += extra(idx, beta, V, phi, nused, ncl, conv)
    return rows


def fit_taxon(args):
    j, aid = args
    t0 = time.time()
    y = np.asarray(G["Y"][:, j], dtype=np.float64)
    ok = ~np.isnan(y)
    n0 = len(y)
    z0 = np.zeros(n0)
    tw, ni, ni12, du12, ML = G["twilight"], G["night"], G["night12"], G["dusk12"], G["ML"]
    rows, err = [], None
    try:
        # ---- M1 / M1b / M2 / M2b -------------------------------------------
        rows += qp(aid, "M1", np.column_stack([tw, ni]), ["twilight", "night"], ok, y)
        rows += qp(aid, "M1b", np.column_stack([du12, ni12]), ["dusk12", "night12"], ok, y)
        rows += qp(aid, "M2", np.column_stack([tw, ni, ML]), ["twilight", "night", "ML"], ok, y)
        mb = G["ML_bin"]
        rows += qp(aid, "M2b", np.column_stack([tw, ni] + [(mb == k).astype(float) for k in range(1, 5)]),
                   ["twilight", "night"] + [f"ML_bin{k}" for k in range(1, 5)], ok, y)
        for lab, key in (("M2_pl1", "ML_pl1"), ("M2_pl2", "ML_pl2")):           # placebo moon (+-365 d)
            rows += qp(aid, lab, np.column_stack([tw, ni, G[key]]), ["twilight", "night", "ML"], ok, y)
        # ---- M3 elevation bins -----------------------------------------------
        eb = G["el_bin"]
        rows += qp(aid, "M3", np.column_stack([(eb == k).astype(float) for k in range(4)]),
                   ["elev_lt-12", "elev_-12_-6", "elev_-6_0", "elev_0_15"], ok, y)
        # ---- M4 night x decade -------------------------------------------------
        dg = G["dec_grp"]
        rows += qp(aid, "M4", np.column_stack([tw] + [ni * (dg == k) for k in range(6)]),
                   ["twilight"] + [f"night_{d}" for d in G["dec_names"]], ok, y)
        # ---- M5 solar-hour profile ---------------------------------------------------
        hb = G["hour_bin"]
        ref = 4
        keep = [k for k in range(8) if k != ref]

        def hour_extra(idx, beta, V, phi, n, ncl, conv):
            out = []
            full = np.zeros(8)
            for pos, k in enumerate(keep):
                full[k] = 1
            for k in range(8):
                c = -np.ones(7) / 8.0
                if k != ref:
                    c[keep.index(k)] += 1.0
                out.append(contrast_row(aid, "M5", f"hc_{k*3:02d}-{k*3+3:02d}h", c, idx, beta, V, phi, n, ncl, conv))
            return out
        rows += qp(aid, "M5", np.column_stack([(hb == k).astype(float) for k in keep]),
                   [f"hour_{k*3:02d}-{k*3+3:02d}h" for k in keep], ok, y, extra=hour_extra)
        # ---- split halves ----------------------------------------------------------------
        yr = G["year"]
        for lab, m in (("M1_even", yr % 2 == 0), ("M1_odd", yr % 2 == 1)):
            mk = ok & m
            if (y[mk] > 0).sum() >= 100:
                rows += qp(aid, lab, np.column_stack([tw, ni]), ["twilight", "night"], mk, y)
        # ---- M6 midnight vs noon within darkness strata (odd years) --------------------------
        st = G["stratum"]
        mid = G["win_mid"].astype(float)
        mk = ok & (yr % 2 == 1) & (G["win_mid"] | G["win_noon"])
        if (y[mk] > 0).sum() >= 100:
            light = np.column_stack([(st == 1), (st == 2), (st == 3)] + [mid * (st == k) for k in range(4)]).astype(float)
            names = ["S1", "S2", "S3"] + [f"mid_S{k}" for k in range(4)]

            def strata_extra(idx, beta, V, phi, n, ncl, conv):
                ii = idx[3:]
                return [
                    contrast_row(aid, "M6", "contrast_S0_minus_S3", [1, 0, 0, -1], ii, beta, V, phi, n, ncl, conv),
                    contrast_row(aid, "M6", "trend_per_stratum", np.array([-1.5, -0.5, 0.5, 1.5]) / 5.0, ii, beta, V, phi, n, ncl, conv),
                    contrast_row(aid, "M6", "contrast_S1_minus_S3_EXPLORATORY", [0, 1, 0, -1], ii, beta, V, phi, n, ncl, conv),
                    contrast_row(aid, "M6", "trend_S1toS3_EXPLORATORY", [0, -0.5, 0, 0.5], ii, beta, V, phi, n, ncl, conv),
                ]
            rows += qp(aid, "M6", light, names, mk, y, extra=strata_extra)
            rows.append(dict(Accepted_ID=aid, model="M6", term="n_mid_by_stratum", estimate=np.nan, se=np.nan, z=np.nan, p=np.nan,
                             n_obs=int(mk.sum()), n_clusters=0, phi=np.nan, converged=True))
        # ---- FE-OLS sensitivity -------------------------------------------------------------------------
        yl = np.log1p(y)
        Xl1 = np.column_stack([tw, ni])[ok]
        b, V, n, kfe = fit_fe_ols(Xl1, yl[ok], G["fe"][ok], G["cl"][ok])
        rows += rows_from(aid, "FE_M1", ["twilight", "night"], [0, 1], b, V, np.nan, n, kfe, True)
        Xl2 = np.column_stack([tw, ni, ML])[ok]
        b, V, n, kfe = fit_fe_ols(Xl2, yl[ok], G["fe"][ok], G["cl"][ok])
        rows += rows_from(aid, "FE_M2", ["twilight", "night", "ML"], [0, 1, 2], b, V, np.nan, n, kfe, True)
    except Exception as e:                                      # keep the pipeline alive
        err = f"{type(e).__name__}: {e}"
    return aid, rows, err, time.time() - t0


def eligibility(taxa, Y, state_night, state_day):
    recs = []
    for j, r in taxa.iterrows():
        y = np.asarray(Y[:, j], dtype=np.float64)
        ok = ~np.isnan(y)
        pos = ok & (y > 0)
        rec = dict(Accepted_ID=r.Accepted_ID, Taxon_Name=r.Taxon_Name, counting_method=r.counting_method, DRI=r.DRI,
                   n_obs=int(ok.sum()), n_pos=int(pos.sum()), prevalence=float(pos.sum() / max(ok.sum(), 1)),
                   mean_count=float(np.nanmean(y)) if ok.any() else np.nan,
                   n_pos_night=int((pos & state_night).sum()), n_pos_day=int((pos & state_day).sum()))
        why = []
        if rec["n_obs"] < MIN_OBS: why.append(f"n_obs<{MIN_OBS}")
        if rec["n_pos"] < MIN_POS: why.append(f"n_pos<{MIN_POS}")
        if rec["n_pos_night"] < MIN_POS_STATE or rec["n_pos_day"] < MIN_POS_STATE: why.append(f"pos night/day<{MIN_POS_STATE}")
        rec["eligible"] = len(why) == 0
        rec["reason_excluded"] = "; ".join(why)
        recs.append(rec)
    return pd.DataFrame(recs)


if __name__ == "__main__":
    test = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    t0 = time.time()
    P = np.load(os.path.join(ROOT, "work", "prep.npz"), allow_pickle=True)
    Y = np.load(os.path.join(ROOT, "work", "Y.npy"), mmap_mode="r")
    taxa = pd.read_csv(os.path.join(ROOT, "work", "taxa.csv"))
    elig = eligibility(taxa, Y, P["night"] == 1, P["sun_alt"] >= 0)
    elig.to_csv(os.path.join(ROOT, "results", "taxon_eligibility.csv"), index=False)
    todo = [(int(j), int(r.Accepted_ID)) for j, r in elig.iterrows() if r.eligible]
    print(f"eligible taxa: {len(todo)} / {len(elig)}")
    if test:
        todo = todo[:test]
        init_worker()
        res = [fit_taxon(a) for a in todo]
    else:
        with Pool(4, initializer=init_worker) as pool:
            res = []
            for k, r in enumerate(pool.imap_unordered(fit_taxon, todo, chunksize=2), 1):
                res.append(r)
                if k % 25 == 0:
                    print(f"  {k}/{len(todo)} taxa  ({time.time()-t0:.0f}s)", flush=True)
    rows = [x for _, rr, _, _ in res for x in rr]
    errs = [(a, e) for a, _, e, _ in res if e]
    out = pd.DataFrame(rows)
    suffix = "_test" if test else ""
    out.to_csv(os.path.join(ROOT, "results", f"coef_long{suffix}.csv"), index=False)
    print(f"taxa fitted={len(res)-len(errs)}  errors={len(errs)}  rows={len(out):,}")
    for a, e in errs[:10]:
        print("  ERR", a, e)
    print("mean secs/taxon:", np.mean([t for *_, t in res]).round(2), " total:", round(time.time() - t0, 1), "s")
    if not out.empty and "converged" in out:
        print("non-converged fits:", int((~out.converged.astype(bool)).sum()))
