"""
03_export.py  -  turns results/coef_long.csv into
   results/*.csv        (publication tables)
   figure_data/*.csv    (one tidy CSV per figure panel)  + figure_data/README.md
Runs in seconds; re-run freely after editing results/taxon_groups.csv.
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr, pearsonr, binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from lightlib import meta_re, bh_fdr

RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figure_data")
d = pd.read_csv(os.path.join(RES, "coef_long.csv"))
d = d[d.term != "n_mid_by_stratum"]
# complete/quasi-complete separation (zero catches in one condition) gives |log-ratio| >> 8 with a deceptively small robust SE:
# such coefficients are NOT identified -> blanked everywhere downstream and logged.
SEP_LIMIT = 8.0
_sep = d.estimate.abs() > SEP_LIMIT
d[_sep].to_csv(os.path.join(RES, "separation_flagged_terms.csv"), index=False)
d.loc[_sep, ["estimate", "se", "z", "p"]] = np.nan
print(f"separation-flagged coefficient terms blanked: {int(_sep.sum())} (models: {d[_sep].model.value_counts().to_dict() if _sep.any() else {}})")
elig = pd.read_csv(os.path.join(RES, "taxon_eligibility.csv"))
grp = pd.read_csv(os.path.join(RES, "taxon_groups.csv"))
cov = pd.read_csv(os.path.join(RES, "sample_covariates.csv"))
Z = 1.959964
SE_MAX_M6 = 1.5            # drop unstable (quasi-separated) strata estimates in the midnight-sun analysis
readme = []


def save_fig(name, df, desc, plot, notes=""):
    df = df.replace([np.inf, -np.inf], np.nan)
    df.to_csv(os.path.join(FIG, name + ".csv"), index=False)
    readme.append((name + ".csv", desc, plot, ", ".join(df.columns), notes, len(df)))


def tab(model, term):
    s = d[(d.model == model) & (d.term == term)].set_index("Accepted_ID")[["estimate", "se", "z", "p"]].copy()
    s["lo"] = s.estimate - Z * s.se
    s["hi"] = s.estimate + Z * s.se
    return s


def add(master, model, term, prefix, ratio=True, fdr=True):
    s = tab(model, term)
    out = pd.DataFrame(index=s.index)
    out[f"{prefix}_beta"] = s.estimate
    out[f"{prefix}_se"] = s.se
    if ratio:
        out[f"{prefix}_ratio"] = np.exp(s.estimate.clip(-30, 30))
        out[f"{prefix}_ratio_lo"] = np.exp(s.lo.clip(-30, 30))
        out[f"{prefix}_ratio_hi"] = np.exp(s.hi.clip(-30, 30))
    out[f"{prefix}_z"] = s.z
    out[f"{prefix}_p"] = s.p
    if fdr:
        out[f"{prefix}_q"] = bh_fdr(s.p.values)
    return master.merge(out, left_on="Accepted_ID", right_index=True, how="left")


# ---------------------------------------------------------------- master table
m = elig.merge(grp[["Accepted_ID", "WoRMS_Name", "size_class", "group"]], on="Accepted_ID", how="left")
m = add(m, "M1", "night", "night")
m = add(m, "M1", "twilight", "twilight")
m = add(m, "M1b", "night12", "night12")
m = add(m, "M2", "night", "night_moonless")
m = add(m, "M2", "ML", "moonlight")
m = add(m, "FE_M1", "night", "FE_night", ratio=False)
m = add(m, "M1_even", "night", "even_night", ratio=False)
m = add(m, "M1_odd", "night", "odd_night", ratio=False)
m = add(m, "M6", "contrast_S0_minus_S3", "msun_contrast", ratio=False, fdr=False)
m = add(m, "M6", "trend_per_stratum", "msun_trend", ratio=False, fdr=False)
SIG = 0.05
m["night_direction"] = np.select([(m.night_q < SIG) & (m.night_beta > 0), (m.night_q < SIG) & (m.night_beta < 0)], ["night-up", "night-down"],
                                 default=np.where(m.eligible, "no clear effect", "not tested"))
m["moonlight_direction"] = np.select([(m.moonlight_q < SIG) & (m.moonlight_beta < 0), (m.moonlight_q < SIG) & (m.moonlight_beta > 0)],
                                     ["moonlight-suppressed", "moonlight-enhanced"], default=np.where(m.eligible, "no clear effect", "not tested"))
ML_P90 = float(cov.loc[cov.light_state == "night", "moonlight_index"].quantile(0.9))     # observed bright-moon level (not an extrapolation)
m["moonlight_ratio_p90"] = np.exp((m.moonlight_beta * ML_P90).clip(-30, 30))
m["moonlight_ratio_p90_lo"] = np.exp(((m.moonlight_beta - Z * m.moonlight_se) * ML_P90).clip(-30, 30))
m["moonlight_ratio_p90_hi"] = np.exp(((m.moonlight_beta + Z * m.moonlight_se) * ML_P90).clip(-30, 30))
m["night_ratio_at_p90_moon"] = np.exp((m.night_moonless_beta + m.moonlight_beta * ML_P90).clip(-30, 30))
# guild: classified on EVEN years only (selection independent of odd-year tests)
m["even_night_q"] = np.nan
ev = m.even_night_p.notna()
m.loc[ev, "even_night_q"] = bh_fdr(m.loc[ev, "even_night_p"].values)
m["guild"] = np.select([(m.even_night_q < SIG) & (m.even_night_beta > 0), (m.even_night_q < SIG) & (m.even_night_beta < 0)],
                       ["night-up", "night-down"], default=np.where(ev, "no-diel-signal", "unclassified"))
nc = d[~d.converged.astype(bool)]
m["any_fit_not_converged"] = m.Accepted_ID.isin(nc.Accepted_ID)
m.loc[m.Accepted_ID.isin(nc[nc.model == "M1_even"].Accepted_ID), "guild"] = "unclassified"
m["odd_replicates_even"] = np.where(m.guild.isin(["night-up", "night-down"]),
                                    (np.sign(m.odd_night_beta) == np.sign(m.even_night_beta)) & (m.odd_night_p < SIG), np.nan)
m["FE_agrees_sign"] = np.where(m.eligible, np.sign(m.FE_night_beta) == np.sign(m.night_beta), np.nan)

# per-taxon decadal trend of the night effect (weighted LS across the six decade estimates)
dec_labels = ["1958-69", "1970s", "1980s", "1990s", "2000s", "2010-22"]
dec = d[(d.model == "M4") & d.term.str.startswith("night_")].copy()
dec["decade"] = dec.term.str.replace("night_", "", regex=False)
dec["di"] = dec.decade.map({k: i for i, k in enumerate(dec_labels)})
rows = []
for aid, g in dec.groupby("Accepted_ID"):
    g = g[(g.se > 0) & (g.se < 2)]
    if len(g) < 4:
        rows.append((aid, np.nan, np.nan, np.nan, len(g)))
        continue
    w = 1 / g.se.values ** 2
    x = g.di.values.astype(float)
    xb = np.sum(w * x) / np.sum(w)
    sxx = np.sum(w * (x - xb) ** 2)
    slope = np.sum(w * (x - xb) * g.estimate.values) / sxx
    se = np.sqrt(1 / sxx)
    rows.append((aid, slope, se, 2 * norm.sf(abs(slope / se)), len(g)))
tr = pd.DataFrame(rows, columns=["Accepted_ID", "night_trend_per_decade", "night_trend_se", "night_trend_p", "n_decades_used"])
m = m.merge(tr, on="Accepted_ID", how="left")
m["night_trend_q"] = np.nan
okt = m.night_trend_p.notna()
m.loc[okt, "night_trend_q"] = bh_fdr(m.loc[okt, "night_trend_p"].values)
m = m.sort_values(["eligible", "night_z"], ascending=[False, False]).reset_index(drop=True)
m.replace([np.inf, -np.inf], np.nan).to_csv(os.path.join(RES, "taxon_light_effects.csv"), index=False)
E = m[m.eligible].copy()
print("eligible", len(E))


# ---------------------------------------------------------------- pooled effects
def pool_rows(frame, est, se, scopes, effect, extra=None):
    out = []
    for scope, key in scopes:
        for name, g in frame.groupby(key):
            g = g[np.isfinite(g[est]) & np.isfinite(g[se]) & (g[se] > 0)]
            if len(g) < 2:
                continue
            mu, s, tau2, I2, k = meta_re(g[est].values, g[se].values)
            z = mu / s
            out.append(dict(scope=scope, name=name, effect=effect, k_taxa=k, median_ratio=float(np.exp(np.median(g[est]))), pooled_beta=mu, pooled_se=s,
                            pooled_ratio=np.exp(mu), ratio_lo=np.exp(mu - Z * s), ratio_hi=np.exp(mu + Z * s),
                            p=2 * norm.sf(abs(z)), tau2=tau2, I2_pct=I2,
                            prop_positive=float((g[est] > 0).mean()), **(extra or {})))
    return out


E["all"] = "all eligible taxa"
scopes = [("all", "all"), ("group", "group"), ("size_class", "size_class"), ("guild", "guild")]
pool = []
for est, se, eff in [("night_beta", "night_se", "night vs day (M1)"), ("twilight_beta", "twilight_se", "twilight vs day (M1)"),
                     ("night12_beta", "night12_se", "dark night (<-12deg) vs day (M1b)"),
                     ("night_moonless_beta", "night_moonless_se", "moonless night vs day (M2)"),
                     ("moonlight_beta", "moonlight_se", "moonlight index, per unit (M2)"),
                     ("odd_night_beta", "odd_night_se", "night vs day, odd years only (M1_odd)"),
                     ("night_trend_per_decade", "night_trend_se", "night effect trend per decade (M4)")]:
    pool += pool_rows(E, est, se, scopes, eff)
pool = pd.DataFrame(pool)
pool.to_csv(os.path.join(RES, "group_pooled_effects.csv"), index=False)

# counts of significant taxa per group
cnt = E.groupby("group").agg(n_taxa=("Accepted_ID", "size"),
                             n_night_up=("night_direction", lambda s: (s == "night-up").sum()),
                             n_night_down=("night_direction", lambda s: (s == "night-down").sum()),
                             n_moon_suppressed=("moonlight_direction", lambda s: (s == "moonlight-suppressed").sum()),
                             n_moon_enhanced=("moonlight_direction", lambda s: (s == "moonlight-enhanced").sum())).reset_index()
cnt.to_csv(os.path.join(RES, "group_significance_counts.csv"), index=False)

# ---------------------------------------------------------------- robustness
rob = []
for a, b, lab in [("night_z", "FE_night_z", "quasi-Poisson night z vs fixed-effects log1p night z"),
                  ("night_beta", "night12_beta", "night(<-6) vs night(<-12) coefficient"),
                  ("even_night_beta", "odd_night_beta", "even-year vs odd-year night coefficient"),
                  ("night_beta", "night_moonless_beta", "night coefficient without vs with moonlight term")]:
    s = E[[a, b]].dropna()
    rob.append(dict(comparison=lab, n_taxa=len(s), spearman=spearmanr(s[a], s[b])[0], pearson=pearsonr(s[a], s[b])[0],
                    sign_agreement=float((np.sign(s[a]) == np.sign(s[b])).mean())))
s = E[["moonlight_z", "FE_moonlight_z"]].dropna() if "FE_moonlight_z" in E else None
fm = tab("FE_M2", "ML")
e2 = E.merge(fm[["z"]].rename(columns={"z": "FE_ML_z"}), left_on="Accepted_ID", right_index=True, how="left")
s = e2[["moonlight_z", "FE_ML_z"]].dropna()
rob.append(dict(comparison="moonlight z: quasi-Poisson vs fixed-effects log1p", n_taxa=len(s), spearman=spearmanr(s.moonlight_z, s.FE_ML_z)[0],
                pearson=pearsonr(s.moonlight_z, s.FE_ML_z)[0], sign_agreement=float((np.sign(s.moonlight_z) == np.sign(s.FE_ML_z)).mean())))
sig = E[E.night_q < SIG]
rob.append(dict(comparison="significant night taxa: sign agreed by FE-OLS", n_taxa=len(sig), spearman=np.nan, pearson=np.nan,
                sign_agreement=float(sig.FE_agrees_sign.mean())))
rob = pd.DataFrame(rob)
rob.to_csv(os.path.join(RES, "robustness_summary.csv"), index=False)

gd = E[E.guild.isin(["night-up", "night-down"])]
repl = gd.groupby("guild").agg(n_taxa=("Accepted_ID", "size"), n_replicated_in_odd_years=("odd_replicates_even", "sum")).reset_index()
repl["replication_rate"] = repl.n_replicated_in_odd_years / repl.n_taxa
repl.to_csv(os.path.join(RES, "split_half_replication.csv"), index=False)

# ================================================================ FIGURE DATA
# ---- Fig 1: sampling coverage --------------------------------------------------------------
cov["solar_hour_int"] = np.floor(cov.solar_hour).astype(int)
save_fig("fig1a_solar_hour_by_month", cov.groupby(["Month", "solar_hour_int"]).size().rename("n_samples").reset_index(),
         "Number of CPR samples by local solar hour and calendar month (shows day/night sampling balance across seasons).",
         "heatmap (x=solar hour, y=month)")
cov["lat2"] = np.floor(cov.Latitude / 2) * 2 + 1
cov["lon4"] = np.floor(cov.Longitude / 4) * 4 + 2
sp = cov.groupby(["lat2", "lon4"]).agg(n_samples=("SampleId", "size"), n_day=("light_state", lambda s: (s == "day").sum()),
                                       n_twilight=("light_state", lambda s: (s == "twilight").sum()),
                                       n_night=("light_state", lambda s: (s == "night").sum())).reset_index()
sp["frac_night"] = sp.n_night / sp.n_samples
save_fig("fig1b_spatial_cells_2x4deg", sp, "Sampling effort per 2 deg lat x 4 deg lon cell and share of samples taken at night.", "map / tile plot")
save_fig("fig1c_year_by_light_state", cov.groupby(["Year", "light_state"]).size().rename("n_samples").reset_index(),
         "Samples per year split by day / twilight / night.", "stacked bars")
ml_bins = {0: "moonless night", 1: "ML 0-0.05", 2: "ML 0.05-0.2", 3: "ML 0.2-0.4", 4: "ML >0.4"}
mb = cov[cov.moonlight_bin >= 0].groupby("moonlight_bin").agg(n_samples=("SampleId", "size"), median_ML=("moonlight_index", "median"),
                                                              mean_moon_illum=("moon_illum", "mean")).reset_index()
mb["label"] = mb.moonlight_bin.map(ml_bins)
save_fig("fig1d_moonlight_bins", mb, "Night samples per moonlight class (ML = illuminated fraction x sin(moon altitude), 0 when moon is down).",
         "bar chart; also the x-axis definition for Fig 4")
st_n = cov.assign(win=np.where((cov.solar_hour >= 20) | (cov.solar_hour < 4), "midnight", np.where((cov.solar_hour >= 8) & (cov.solar_hour < 16), "noon", "other")))
st_n = st_n[st_n.win != "other"].groupby(["darkness_stratum", "win"]).size().unstack(fill_value=0).reset_index()
st_lab = {0: "S0 solar-midnight alt < -18", 1: "S1 -18..-12", 2: "S2 -12..-6", 3: "S3 >= -6 (no civil night)"}
st_n["stratum"] = st_n.darkness_stratum.map(st_lab)
save_fig("fig1e_darkness_strata_samples", st_n, "Samples in the +-4 h solar-midnight and solar-noon windows per darkness stratum (all years).",
         "table / supplementary; shows power of the midnight-sun test")

# ---- Fig 2: night effect --------------------------------------------------------------------------
f2 = E[["Accepted_ID", "Taxon_Name", "group", "size_class", "counting_method", "n_pos", "prevalence", "night_ratio", "night_ratio_lo",
        "night_ratio_hi", "night_beta", "night_se", "night_z", "night_p", "night_q", "night_direction", "FE_night_z", "FE_agrees_sign"]].copy()
f2["log2_ratio"] = f2.night_beta / np.log(2)
f2["neg_log10_q"] = -np.log10(f2.night_q.clip(lower=1e-300))
save_fig("fig2a_night_effect_by_taxon", f2.sort_values("night_beta"), "Night-vs-day catch ratio for every eligible taxon (quasi-Poisson, year-month-clustered SE, BH-FDR).",
         "volcano (log2_ratio vs neg_log10_q) and forest/lollipop plot sorted by ratio")
pg = pool[(pool.effect == "night vs day (M1)") & (pool.scope.isin(["group", "size_class", "all"]))]
save_fig("fig2b_night_effect_by_group", pg, "Random-effects pooled night-vs-day catch ratio per taxonomic group / size class.", "forest plot")
save_fig("fig2c_group_significance_counts", cnt, "Number of taxa per group that are night-up / night-down / moonlight-suppressed / enhanced (FDR 5%).", "stacked bars")

# ---- Fig 3: elevation response and solar-hour profile ------------------------------------------------
el_terms = [("elev_lt-12", "< -12 deg (astronomical/nautical dark)", -18), ("elev_-12_-6", "-12 to -6 deg", -9), ("elev_-6_0", "-6 to 0 deg (civil twilight)", -3),
            ("elev_0_15", "0 to 15 deg", 7.5)]
rows = []
for term, lab, mid in el_terms:
    s = tab("M3", term).reset_index()
    s["bin"], s["bin_mid_deg"] = lab, mid
    rows.append(s)
f3 = pd.concat(rows).merge(E[["Accepted_ID", "Taxon_Name", "group", "guild"]], on="Accepted_ID")
f3["ratio_vs_high_sun"] = np.exp(f3.estimate)
f3["ratio_lo"], f3["ratio_hi"] = np.exp(f3.lo), np.exp(f3.hi)
ref = E[["Accepted_ID", "Taxon_Name", "group", "guild"]].assign(bin="> 15 deg (reference)", bin_mid_deg=30.0, estimate=0.0, se=0.0, z=np.nan, p=np.nan, lo=0.0, hi=0.0,
                                                                  ratio_vs_high_sun=1.0, ratio_lo=1.0, ratio_hi=1.0)
f3 = pd.concat([f3, ref]).sort_values(["Accepted_ID", "bin_mid_deg"])
save_fig("fig3a_elevation_response_taxon", f3, "Catch ratio per solar-elevation bin relative to sun > 15 deg, per taxon.", "line per taxon (thin) + guild means; x=bin_mid_deg")
pe = []
for lab_scope, key in [("group", "group"), ("guild", "guild")]:
    for term, lab, mid in el_terms:
        s = f3[f3.bin == lab]
        for nm, g in s.groupby(key):
            mu, se_, tau2, I2, k = meta_re(g.estimate.values, g.se.values)
            if k >= 2:
                pe.append(dict(scope=lab_scope, name=nm, bin=lab, bin_mid_deg=mid, k_taxa=k, pooled_ratio=np.exp(mu), median_ratio=float(np.exp(np.median(g.estimate))), ratio_lo=np.exp(mu - Z * se_),
                               ratio_hi=np.exp(mu + Z * se_), I2_pct=I2))
    for nm in E[key].unique():
        pe.append(dict(scope=lab_scope, name=nm, bin="> 15 deg (reference)", bin_mid_deg=30.0, k_taxa=int((E[key] == nm).sum()), pooled_ratio=1.0, ratio_lo=1.0, ratio_hi=1.0, I2_pct=np.nan))
save_fig("fig3b_elevation_response_group", pd.DataFrame(pe).sort_values(["scope", "name", "bin_mid_deg"]),
         "Random-effects pooled elevation response per group and per night-up/night-down guild (guild chosen on even years; descriptive).",
         "line plot with ribbons, one panel per scope",
         "Guild estimates use all years; selection used even years only, so treat as descriptive. Inferential guild tests use odd years (Fig 5, Fig 7b).")
hp = d[(d.model == "M5") & d.term.str.startswith("hc_")].copy()
hp["hour_bin"] = hp.term.str.replace("hc_", "", regex=False)
hp["hour_center"] = hp.hour_bin.str[:2].astype(int) + 1.5
hp["ratio_vs_daily_mean"] = np.exp(hp.estimate)
hp["ratio_lo"], hp["ratio_hi"] = np.exp(hp.estimate - Z * hp.se), np.exp(hp.estimate + Z * hp.se)
hp = hp.merge(E[["Accepted_ID", "Taxon_Name", "group", "guild"]], on="Accepted_ID")
save_fig("fig3c_solar_hour_profile_taxon", hp[["Accepted_ID", "Taxon_Name", "group", "guild", "hour_bin", "hour_center", "estimate", "se", "ratio_vs_daily_mean", "ratio_lo", "ratio_hi"]],
         "Catch relative to the taxon's own mean across the 8 three-hour bins of LOCAL SOLAR TIME (diel profile).", "heatmap (taxon x hour) clustered by guild, or lines")
ph = []
for scope, key in [("group", "group"), ("guild", "guild")]:
    for (nm, hb), g in hp.groupby([key, "hour_bin"]):
        mu, se_, tau2, I2, k = meta_re(g.estimate.values, g.se.values)
        if k >= 2:
            ph.append(dict(scope=scope, name=nm, hour_bin=hb, hour_center=g.hour_center.iloc[0], k_taxa=k, pooled_ratio=np.exp(mu), ratio_lo=np.exp(mu - Z * se_), ratio_hi=np.exp(mu + Z * se_)))
save_fig("fig3d_solar_hour_profile_group", pd.DataFrame(ph).sort_values(["scope", "name", "hour_center"]), "Pooled diel profile per group / guild.", "polar or line plot")

# ---- Fig 4: moonlight --------------------------------------------------------------------------------------------
f4 = E[["Accepted_ID", "Taxon_Name", "group", "size_class", "guild", "n_pos", "night_moonless_ratio", "night_moonless_ratio_lo", "night_moonless_ratio_hi",
        "night_moonless_beta", "moonlight_beta", "moonlight_se", "moonlight_ratio", "moonlight_ratio_lo", "moonlight_ratio_hi", "moonlight_z", "moonlight_p", "moonlight_q",
        "moonlight_direction", "moonlight_ratio_p90", "moonlight_ratio_p90_lo", "moonlight_ratio_p90_hi", "night_ratio_at_p90_moon"]].copy()
f4 = f4.merge(fm[["z"]].rename(columns={"z": "FE_ML_z"}), left_on="Accepted_ID", right_index=True, how="left")
save_fig("fig4a_moonlight_by_taxon", f4.sort_values("moonlight_beta"),
         "Per-taxon moonlight effect: moonlight_ratio = ratio per +1.0 of ML (EXTRAPOLATED beyond the observed 99th percentile 0.81; use moonlight_ratio_p90 = ratio at the observed 90th-percentile moonlight vs moonless); night_moonless_ratio = night/day ratio on moonless nights.",
         "scatter: x=night_moonless_beta, y=moonlight_beta (colour=group); forest plot of moonlight_ratio")
bins = [(f"ML_bin{k}", ml_bins[k], float(mb.loc[mb.moonlight_bin == k, "median_ML"].iloc[0])) for k in range(1, 5)]
dr = []
for term, lab, mid in bins:
    s = tab("M2b", term).reset_index()
    s["ml_class"], s["median_ML"] = lab, mid
    dr.append(s)
dr = pd.concat(dr).merge(E[["Accepted_ID", "Taxon_Name", "group", "guild"]], on="Accepted_ID")
dr["ratio_vs_moonless_night"] = np.exp(dr.estimate)
dr["ratio_lo"], dr["ratio_hi"] = np.exp(dr.lo), np.exp(dr.hi)
zero = E[["Accepted_ID", "Taxon_Name", "group", "guild"]].assign(ml_class="moonless night", median_ML=0.0, estimate=0.0, se=0.0, z=np.nan, p=np.nan, lo=0.0, hi=0.0,
                                                                  ratio_vs_moonless_night=1.0, ratio_lo=1.0, ratio_hi=1.0)
dr = pd.concat([dr, zero]).sort_values(["Accepted_ID", "median_ML"])
save_fig("fig4b_moonlight_dose_response_taxon", dr, "Catch ratio per moonlight class relative to moonless night, per taxon.", "small multiples / spaghetti; x=median_ML")
pdr = []
for scope, key in [("group", "group"), ("guild", "guild")]:
    for (nm, lab), g in dr[dr.ml_class != "moonless night"].groupby([key, "ml_class"]):
        mu, se_, tau2, I2, k = meta_re(g.estimate.values, g.se.values)
        if k >= 2:
            pdr.append(dict(scope=scope, name=nm, ml_class=lab, median_ML=g.median_ML.iloc[0], k_taxa=k, median_ratio=float(np.exp(np.median(g.estimate))), pooled_ratio=np.exp(mu), ratio_lo=np.exp(mu - Z * se_), ratio_hi=np.exp(mu + Z * se_)))
    for nm in E[key].unique():
        pdr.append(dict(scope=scope, name=nm, ml_class="moonless night", median_ML=0.0, k_taxa=int((E[key] == nm).sum()), pooled_ratio=1.0, ratio_lo=1.0, ratio_hi=1.0))
save_fig("fig4c_moonlight_dose_response_group", pd.DataFrame(pdr).sort_values(["scope", "name", "median_ML"]), "Pooled moonlight dose-response per group / guild.", "line plot with ribbons")
pm = pool[pool.effect == "moonlight index, per unit (M2)"]
save_fig("fig4d_moonlight_pooled_by_group", pm, "Random-effects pooled moonlight coefficient per group / guild / size class.", "forest plot")

# ---- Fig 4e/f: placebo moon ------------------------------------------------------------------------------
pl_rows, pl_tax = [], []
for lab, nice in [("M2", "real moon"), ("M2_pl1", "placebo moon (+730 d)"), ("M2_pl2", "placebo moon (-730 d)")]:
    t_ = tab(lab, "ML").reset_index().merge(E[["Accepted_ID", "Taxon_Name", "group", "guild"]], on="Accepted_ID")
    t_["q"] = bh_fdr(t_.p.values)
    t_["model_label"] = nice
    pl_tax.append(t_)
    for scope, key in [("guild", "guild"), ("all", None)]:
        groups = t_.groupby(key) if key else [("all eligible taxa", t_)]
        for nm, g in groups:
            if len(g) < 3:
                continue
            mu, se_, tau2, I2, k = meta_re(g.estimate.values, g.se.values)
            pl_rows.append(dict(model_label=nice, scope=scope, name=nm, k_taxa=k, pooled_beta=mu, pooled_se=se_,
                                pooled_ratio_p90=np.exp(mu * ML_P90), ratio_lo=np.exp((mu - Z * se_) * ML_P90), ratio_hi=np.exp((mu + Z * se_) * ML_P90),
                                median_ratio_p90=float(np.exp(np.median(g.estimate) * ML_P90)), n_sig_negative_q05=int(((g.q < 0.05) & (g.estimate < 0)).sum()),
                                n_sig_positive_q05=int(((g.q < 0.05) & (g.estimate > 0)).sum()), prop_negative=float((g.estimate < 0).mean()), p_pooled=2 * norm.sf(abs(mu / se_))))
pl = pd.DataFrame(pl_rows)
pl.to_csv(os.path.join(RES, "moon_placebo_test.csv"), index=False)
save_fig("fig4e_placebo_moon_pooled", pl, "Real moonlight effect vs two placebo moons (same clock time +-730 d: same season and time of day, lunar phase shifted ~8 d i.e. near-orthogonal to the real phase). Ratio at the observed 90th-percentile moonlight.",
         "paired dot-and-CI plot per guild: real vs placebo; the real effect should stand apart from the placebos")
pt = pd.concat(pl_tax)
save_fig("fig4f_placebo_moon_by_taxon", pt[["model_label", "Accepted_ID", "Taxon_Name", "group", "guild", "estimate", "se", "z", "p", "q"]],
         "Per-taxon moonlight coefficient under real and placebo moons.", "scatter real z (x) vs placebo z (y); histogram of z by model")

# ---- Fig 5: midnight-sun natural experiment (ODD years; guild fixed from EVEN years) -----------------------------------
s_names = {0: "S0: solar-midnight alt < -18 (true night)", 1: "S1: -18..-12", 2: "S2: -12..-6", 3: "S3: >= -6 (no civil night)"}
rows = []
for k in range(4):
    s = tab("M6", f"mid_S{k}").reset_index()
    s["stratum_index"], s["stratum"] = k, s_names[k]
    rows.append(s)
f5 = pd.concat(rows).merge(E[["Accepted_ID", "Taxon_Name", "group", "guild"]], on="Accepted_ID")
f5["stable"] = (f5.se < SE_MAX_M6) & np.isfinite(f5.se)
f5["midnight_vs_noon_ratio"] = np.exp(f5.estimate.clip(-30, 30))
f5["ratio_lo"], f5["ratio_hi"] = np.exp(f5.lo.clip(-30, 30)), np.exp(f5.hi.clip(-30, 30))
save_fig("fig5a_midnight_vs_noon_taxon", f5.sort_values(["Accepted_ID", "stratum_index"]),
         "Midnight(+-4h solar) vs noon catch ratio per darkness stratum, per taxon, ODD years. 'stable'=False rows have SE>=1.5 (sparse) and are excluded from pooling.",
         "lines per taxon coloured by guild; x = stratum_index (0 = darkest nights ... 3 = midnight sun)")
p5, t5 = [], []
for scope, key in [("guild", "guild"), ("group", "group"), ("all", "all")]:
    for nm, gg in f5.merge(E[["Accepted_ID", "all"]], on="Accepted_ID").groupby(key):
        for k in range(4):
            g = gg[(gg.stratum_index == k) & gg.stable]
            mu, se_, tau2, I2, kk = meta_re(g.estimate.values, g.se.values)
            if kk >= 2:
                p5.append(dict(scope=scope, name=nm, stratum_index=k, stratum=s_names[k], k_taxa=kk, median_ratio=float(np.exp(np.median(g.estimate))), pooled_ratio=np.exp(mu), ratio_lo=np.exp(mu - Z * se_),
                               ratio_hi=np.exp(mu + Z * se_), I2_pct=I2, p=2 * norm.sf(abs(mu / se_))))
save_fig("fig5b_midnight_vs_noon_pooled", pd.DataFrame(p5), "Pooled midnight-vs-noon ratio per stratum for night-up / night-down / no-signal guilds (ODD years).",
         "line plot with ribbons: the key figure - does the night excess fade as nights get brighter?")
tr6 = tab("M6", "trend_per_stratum").reset_index().merge(E[["Accepted_ID", "Taxon_Name", "group", "guild"]], on="Accepted_ID")
tr6 = tr6[(tr6.se < SE_MAX_M6) & np.isfinite(tr6.se)]
c6 = tab("M6", "contrast_S0_minus_S3").reset_index().rename(columns={"estimate": "contrast_S0_minus_S3", "se": "contrast_se"})[["Accepted_ID", "contrast_S0_minus_S3", "contrast_se"]]
tr6 = tr6.merge(c6, on="Accepted_ID", how="left")
tr6x = tab("M6", "trend_S1toS3_EXPLORATORY").reset_index().merge(E[["Accepted_ID", "Taxon_Name", "group", "guild"]], on="Accepted_ID")
tr6x = tr6x[(tr6x.se < SE_MAX_M6) & np.isfinite(tr6x.se)]
save_fig("fig5c_midnight_sun_trend_taxon", tr6.rename(columns={"estimate": "trend_per_stratum_beta"}),
         "Per-taxon slope of the midnight-vs-noon log-ratio across darkness strata (negative = night excess fades toward midnight-sun conditions).", "dot plot by guild")
tests = []
for scope_name, g in [("night-up (even-year classification)", tr6[tr6.guild == "night-up"]), ("night-down", tr6[tr6.guild == "night-down"]),
                      ("no-diel-signal", tr6[tr6.guild == "no-diel-signal"]), ("copepods (all)", tr6[tr6.group == "Copepods"]),
                      ("all eligible", tr6)]:
    if len(g) < 3:
        continue
    mu, se_, tau2, I2, k = meta_re(g.estimate.values, g.se.values)
    n_neg = int((g.estimate < 0).sum())
    tests.append(dict(set=scope_name, k_taxa=k, pooled_trend_per_stratum=mu, se=se_, p_random_effects=2 * norm.sf(abs(mu / se_)), I2_pct=I2,
                      n_negative=n_neg, p_sign_test_two_sided=binomtest(n_neg, k, 0.5).pvalue))
for scope_name, g in [("EXPLORATORY S1-S3 slope: night-up", tr6x[tr6x.guild == "night-up"]), ("EXPLORATORY S1-S3 slope: no-diel-signal", tr6x[tr6x.guild == "no-diel-signal"]),
                      ("EXPLORATORY S1-S3 slope: night-down", tr6x[tr6x.guild == "night-down"]), ("EXPLORATORY S1-S3 slope: all eligible", tr6x)]:
    if len(g) < 3:
        continue
    mu, se_, tau2, I2, k = meta_re(g.estimate.values, g.se.values)
    n_neg = int((g.estimate < 0).sum())
    tests.append(dict(set=scope_name, k_taxa=k, pooled_trend_per_stratum=mu, se=se_, p_random_effects=2 * norm.sf(abs(mu / se_)), I2_pct=I2,
                      n_negative=n_neg, p_sign_test_two_sided=binomtest(n_neg, k, 0.5).pvalue))
tests = pd.DataFrame(tests)
tests["caveat"] = "taxa share the same samples (not independent): treat RE p-value as indicative; sign test is similarly optimistic"
tests.to_csv(os.path.join(RES, "midnight_sun_tests.csv"), index=False)
save_fig("fig5d_midnight_sun_tests", tests, "Summary test of the 'night excess fades with brighter nights' prediction.", "annotation / table")

# ---- Fig 6: decades ---------------------------------------------------------------------------------------------------
f6 = dec.merge(E[["Accepted_ID", "Taxon_Name", "group", "guild"]], on="Accepted_ID")
f6["ratio"] = np.exp(f6.estimate)
f6["ratio_lo"], f6["ratio_hi"] = np.exp(f6.estimate - Z * f6.se), np.exp(f6.estimate + Z * f6.se)
save_fig("fig6a_night_effect_by_decade_taxon", f6[["Accepted_ID", "Taxon_Name", "group", "guild", "decade", "di", "estimate", "se", "ratio", "ratio_lo", "ratio_hi"]],
         "Night-vs-day catch ratio in each of six eras, per taxon (M4).", "heatmap taxon x decade, or lines")
good = f6[(f6.se > 0) & (f6.se < 1)].groupby("Accepted_ID").di.nunique()
bal_ids = set(good[good == 6].index)
f6["balanced_panel"] = f6.Accepted_ID.isin(bal_ids)
pdc, trd = [], []
for scope, key in [("group", "group"), ("guild", "guild")]:
    for nm, g in f6[f6.balanced_panel].groupby(key):
        ests = []
        for di, gg in g.groupby("di"):
            mu, se_, tau2, I2, k = meta_re(gg.estimate.values, gg.se.values)
            ests.append((di, mu, se_, k))
            pdc.append(dict(scope=scope, name=nm, decade=dec_labels[di], di=di, k_taxa=k, pooled_ratio=np.exp(mu), ratio_lo=np.exp(mu - Z * se_), ratio_hi=np.exp(mu + Z * se_)))
        if len(ests) == 6 and ests[0][3] >= 2:
            x = np.array([e[0] for e in ests], float)
            w = 1 / np.array([e[2] for e in ests]) ** 2
            yv = np.array([e[1] for e in ests])
            xb = np.sum(w * x) / np.sum(w)
            sxx = np.sum(w * (x - xb) ** 2)
            sl = np.sum(w * (x - xb) * yv) / sxx
            ses = np.sqrt(1 / sxx)
            trd.append(dict(scope=scope, name=nm, k_taxa=ests[0][3], slope_log_ratio_per_decade=sl, se=ses, p=2 * norm.sf(abs(sl / ses)),
                            note="pooled-estimate regression across 6 eras; balanced panel (taxa estimable in all eras)"))
save_fig("fig6b_night_effect_by_decade_group", pd.DataFrame(pdc).sort_values(["scope", "name", "di"]),
         "Pooled night effect per era, balanced panel (same taxa in every era).", "line plot with ribbons")
trd = pd.DataFrame(trd)
trd.to_csv(os.path.join(RES, "decadal_trend_tests.csv"), index=False)
save_fig("fig6c_decadal_trend_tests", trd, "Slope of the pooled night effect across eras per group / guild.", "annotation / table")
save_fig("fig6d_night_trend_by_taxon", E[["Accepted_ID", "Taxon_Name", "group", "guild", "night_trend_per_decade", "night_trend_se", "night_trend_p", "night_trend_q", "n_decades_used"]],
         "Per-taxon weighted slope of log night-ratio per decade.", "volcano / dot plot")

# ---- Fig 7: robustness -----------------------------------------------------------------------------------------------------
f7a = E[["Accepted_ID", "Taxon_Name", "group", "night_beta", "night_se", "night_z", "FE_night_beta", "FE_night_se", "FE_night_z", "night12_beta", "night12_se",
         "night_moonless_beta"]].copy()
f7a["sign_agree_FE"] = np.sign(f7a.night_z) == np.sign(f7a.FE_night_z)
save_fig("fig7a_estimator_comparison_taxon", f7a, "Night effect from the primary quasi-Poisson model vs fixed-effects log1p OLS, nautical-dark threshold, and moonlight-adjusted model.",
         "scatter plots with 1:1 line (z vs z; beta vs beta)")
f7b = E[["Accepted_ID", "Taxon_Name", "group", "guild", "even_night_beta", "even_night_se", "even_night_q", "odd_night_beta", "odd_night_se", "odd_night_p", "odd_replicates_even"]]
save_fig("fig7b_split_half_replication", f7b, "Night effect in even vs odd calendar years (independent halves).", "scatter with 1:1 line coloured by guild")
save_fig("fig7c_robustness_summary", rob, "Correlations and sign agreements between estimators.", "annotation / table")
save_fig("fig7d_split_half_rates", repl, "Share of even-year night-up / night-down taxa that replicate in odd years.", "annotation / table")

# ---- Fig 8: composition + top lists ----------------------------------------------------------------------------------------------------------
comp = E.groupby(["group", "guild"]).size().rename("n_taxa").reset_index()
save_fig("fig8a_guild_composition_by_group", comp, "Composition of night-up / night-down / no-signal guilds by taxonomic group.", "stacked bars")
comp2 = E.groupby(["size_class", "night_direction"]).size().rename("n_taxa").reset_index()
save_fig("fig8b_direction_by_size_class", comp2, "Night direction by CPR counting method (size class).", "stacked bars")
top = pd.concat([E.nlargest(12, "night_beta").assign(list="strongest night-up"), E.nsmallest(12, "night_beta").assign(list="strongest night-down"),
                 E.nsmallest(12, "moonlight_beta").assign(list="strongest moonlight suppression")])[
    ["list", "Taxon_Name", "group", "n_pos", "night_ratio", "night_ratio_lo", "night_ratio_hi", "night_q", "moonlight_ratio", "moonlight_q"]]
save_fig("fig8c_top_taxa_table", top, "Headline taxa for a results table.", "table")

# ---- key numbers -------------------------------------------------------------------------------------------------------------------------------
kn = []


def K(name, val):
    kn.append(dict(metric=name, value=val))


K("samples", len(cov)); K("tows", cov.tow.nunique()); K("years", f"{cov.Year.min()}-{cov.Year.max()}")
K("taxa_in_dataset", len(elig)); K("taxa_eligible", int(elig.eligible.sum()))
K("samples_day/twilight/night", "/".join(str(int((cov.light_state == s).sum())) for s in ["day", "twilight", "night"]))
K("taxa_night_up_FDR5", int((E.night_direction == "night-up").sum())); K("taxa_night_down_FDR5", int((E.night_direction == "night-down").sum()))
K("taxa_night_no_effect", int((E.night_direction == "no clear effect").sum()))
for g in ["Copepods", "Diatoms", "Dinoflagellates"]:
    r = pool[(pool.scope == "group") & (pool.name == g) & (pool.effect == "night vs day (M1)")]
    if len(r):
        r = r.iloc[0]; K(f"pooled_night_ratio_{g}", f"{r.pooled_ratio:.2f} [{r.ratio_lo:.2f}, {r.ratio_hi:.2f}] k={int(r.k_taxa)}")
K("taxa_moonlight_suppressed_FDR5", int((E.moonlight_direction == "moonlight-suppressed").sum()))
K("taxa_moonlight_enhanced_FDR5", int((E.moonlight_direction == "moonlight-enhanced").sum()))
K("ML_p90_night_samples", round(ML_P90, 3))
for _, r in pl[(pl.scope == "guild") & (pl.name == "night-up")].iterrows():
    K(f"placebo_test[{r.model_label}] night-up pooled ratio@p90", f"{r.pooled_ratio_p90:.2f} [{r.ratio_lo:.2f}, {r.ratio_hi:.2f}] sigNeg={int(r.n_sig_negative_q05)}/{int(r.k_taxa)}")
for _, r in pl[(pl.scope == "all")].iterrows():
    K(f"placebo_test[{r.model_label}] ALL taxa sig-neg/sig-pos @q05", f"{int(r.n_sig_negative_q05)}/{int(r.n_sig_positive_q05)} of {int(r.k_taxa)}")
nu = E[E.guild == "night-up"]
K("night-up_guild_n", len(nu))
if len(nu):
    K("night-up_guild_moonlight_suppressed_share", f"{(nu.moonlight_direction == 'moonlight-suppressed').mean():.2f}")
    r = pool[(pool.scope == "guild") & (pool.name == "night-up") & (pool.effect == "moonlight index, per unit (M2)")]
    if len(r):
        r = r.iloc[0]; K("night-up_guild_pooled_moonlight_ratio_ML1_vs_0", f"{r.pooled_ratio:.2f} [{r.ratio_lo:.2f}, {r.ratio_hi:.2f}]")
for _, r in repl.iterrows():
    K(f"split_half_replication_{r.guild}", f"{int(r.n_replicated_in_odd_years)}/{int(r.n_taxa)}")
for _, r in rob.iterrows():
    K("robust: " + r.comparison, f"spearman={r.spearman:.2f} sign_agree={r.sign_agreement:.2f}" if np.isfinite(r.spearman) else f"sign_agree={r.sign_agreement:.2f}")
for _, r in tests.iterrows():
    K(f"midnight_sun_trend[{r.set}]", f"{r.pooled_trend_per_stratum:.3f} (se {r.se:.3f}) p_RE={r.p_random_effects:.3g}; neg {int(r.n_negative)}/{int(r.k_taxa)}")
for _, r in trd.iterrows():
    K(f"decadal_trend[{r.scope}:{r['name']}]", f"{r.slope_log_ratio_per_decade:.3f}/decade (se {r.se:.3f}) p={r.p:.3g}")
ncf = d[~d.converged.astype(bool)].drop_duplicates(["Accepted_ID", "model"])
K("model_fits_not_converged", f"{len(ncf)} fits in {ncf.Accepted_ID.nunique()} taxa (flagged any_fit_not_converged in taxon_light_effects.csv)")
pd.DataFrame(kn).to_csv(os.path.join(RES, "key_numbers.csv"), index=False)

# ---- README for figure data --------------------------------------------------------------------------------------------------------------------------
with open(os.path.join(FIG, "README.md"), "w", encoding="utf-8") as fh:
    fh.write("# Figure data (tidy CSVs; no code needed to redraw)\n\n"
             "All ratios are catch ratios (multiplicative effects on count per 3 m^3). `*_lo/_hi` are 95% CIs from year-month-clustered SEs. "
             "'Guild' = night-up / night-down / no-diel-signal, classified on EVEN years only (FDR 5%); inferential guild tests use ODD years.\n\n")
    for f, desc, plot, cols, notes, n in readme:
        fh.write(f"## {f}  ({n} rows)\n- **What:** {desc}\n- **Suggested plot:** {plot}\n- **Columns:** {cols}\n" + (f"- **Note:** {notes}\n" if notes else "") + "\n")
print(f"wrote {len(readme)} figure CSVs; key numbers:")
print(pd.DataFrame(kn).to_string(index=False))
