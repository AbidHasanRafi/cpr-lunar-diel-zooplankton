"""
01_prepare.py
Builds every per-sample covariate and the analysis-ready arrays.

Inputs : data/765141_v6_cpr-plankton-abundance.csv, data/765141_v6_cpr-list-taxa.csv
         (download from BCO-DMO, https://doi.org/10.26008/1912/bco-dmo.765141.6; or set the environment variable CPR_DATA_DIR)
Outputs: results/sample_covariates.csv   (one row per CPR sample, all derived light variables)
         results/taxon_groups.csv        (auto-assigned major group; EDITABLE, used by step 03)
         results/data_audit.csv          (counts of blanks, 'seen-not-counted', zeros per taxon)
         work/*.npy|npz                  (arrays consumed by step 02)
"""
import os, re, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.environ.get("CPR_DATA_DIR", os.path.join(ROOT, "data"))
sys.path.insert(0, HERE)
from lightlib import sun_moon

t0 = time.time()
ab = pd.read_csv(os.path.join(DATA, "765141_v6_cpr-plankton-abundance.csv"), low_memory=False)
tx = pd.read_csv(os.path.join(DATA, "765141_v6_cpr-list-taxa.csv"))
tx["col"] = "id_" + tx.Accepted_ID.astype(str)
tx = tx[tx.col.isin(ab.columns)].reset_index(drop=True)
print(f"samples={len(ab):,}  taxa in both files={len(tx)}")

# ---- time & tow id ---------------------------------------------------------
dt = pd.to_datetime(ab.MidPoint_Date_UTC, utc=True)
ab["unix"] = dt.astype("int64") // 10**9 if dt.dt.tz is not None else dt.astype("int64") // 10**9
ab["unix"] = (dt - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
ab["tow"] = ab.SampleId.str.rsplit("-", n=1).str[0] + "_" + ab.Year.astype(str)
ab["ym"] = ab.Year * 100 + ab.Month
ab = ab.sort_values(["ym", "tow", "unix"]).reset_index(drop=True)   # sorted by year-month -> clustered covariance
tow_code = pd.factorize(ab.tow)[0]
cl_code = pd.factorize(ab.ym)[0]                                     # CLUSTER = calendar year-month (conservative: shares blooms, moon cycle, weather)
print(f"tows={tow_code.max()+1:,}  median samples/tow={np.median(np.bincount(tow_code)):.0f}  year-month clusters={cl_code.max()+1}")

# ---- astronomy ---------------------------------------------------------------
sm = sun_moon(ab.unix.values, ab.Latitude.values, ab.Longitude.values)
sun_alt, moon_alt, illum, solar_hour = sm["sun_alt"], sm["moon_alt"], sm["moon_illum"], sm["solar_hour"]
dec = sm["sun_dec"]
min_alt = ab.Latitude.values + dec - 90.0         # sun altitude at solar midnight (northern hemisphere)
max_alt = 90.0 - ab.Latitude.values + dec          # sun altitude at solar noon

state = np.where(sun_alt >= 0, "day", np.where(sun_alt >= -6, "twilight", "night"))
night = (sun_alt < -6).astype(float)
twilight = ((sun_alt >= -6) & (sun_alt < 0)).astype(float)
night12 = (sun_alt < -12).astype(float)                       # nautical-dark
dusk12 = ((sun_alt >= -12) & (sun_alt < 0)).astype(float)
moon_up = (moon_alt > 0)
ML = np.where(sun_alt < -6, illum * np.sin(np.radians(np.clip(moon_alt, 0, 90))), 0.0)   # moonlight index 0..1


def ml_shifted(shift_days):
    """placebo moonlight: moon taken from the same clock time `shift_days` away (+-730 d keeps season and time of day,
    moves lunar phase by ~8 days (near-orthogonal to the real phase)); sun condition stays the real one."""
    s2 = sun_moon(ab.unix.values + shift_days * 86400.0, ab.Latitude.values, ab.Longitude.values)
    return np.where(sun_alt < -6, s2["moon_illum"] * np.sin(np.radians(np.clip(s2["moon_alt"], 0, 90))), 0.0)


ML_pl1, ML_pl2 = ml_shifted(730.0), ml_shifted(-730.0)
ML_bin = np.full(len(ab), -1)                                 # -1 = not a night sample
nz = sun_alt < -6
edges = [0.0, 0.05, 0.2, 0.4, 1.01]                           # 0 = moonless (moon down / new), 1..4 increasing moonlight
ML_bin[nz] = np.where(ML[nz] <= 0, 0, np.digitize(ML[nz], edges[1:-1]) + 1)
# solar elevation bins: 0:<-12, 1:-12..-6, 2:-6..0, 3:0..15, 4:>=15 (reference)
el_bin = np.digitize(sun_alt, [-12, -6, 0, 15])
# 3-hour bins of local solar time (0..7)
hour_bin = (solar_hour // 3).astype(int) % 8
# noon / midnight windows (+-4 h) and darkness strata of the solar-midnight depression
win_mid = (solar_hour >= 20) | (solar_hour < 4)
win_noon = (solar_hour >= 8) & (solar_hour < 16)
stratum = np.digitize(min_alt, [-18, -12, -6])               # 0:<-18  1:-18..-12  2:-12..-6  3:>=-6 (no civil night)
# decade groups
year = ab.Year.values
dec_grp = np.digitize(year, [1970, 1980, 1990, 2000, 2010])
dec_lab = ["1958-69", "1970s", "1980s", "1990s", "2000s", "2010-22"]
doy = (dt.reset_index(drop=True).dt.dayofyear.values).astype(float)
# fixed-effect cell for the FE-OLS sensitivity: 2deg lat x 4deg lon x month x decade-group
cell = (np.floor(ab.Latitude.values / 2).astype(int).astype(str) + "_" + np.floor(ab.Longitude.values / 4).astype(int).astype(str)
        + "_" + ab.Month.astype(str) + "_" + pd.Series(dec_grp).astype(str))
fe_code = pd.factorize(cell)[0]

# ---- control design ------------------------------------------------------------
la = (ab.Latitude.values - ab.Latitude.mean()) / ab.Latitude.std()
lo = (ab.Longitude.values - ab.Longitude.mean()) / ab.Longitude.std()
s1, c1 = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
s2, c2 = np.sin(4 * np.pi * doy / 365.25), np.cos(4 * np.pi * doy / 365.25)
ctrl_cols = {
    "lat": la, "lon": lo, "lat2": la ** 2, "lon2": lo ** 2, "lat_lon": la * lo,
    "lat3": la ** 3, "lon3": lo ** 3, "lat2_lon": la ** 2 * lo, "lat_lon2": la * lo ** 2,
    "sin1": s1, "cos1": c1, "sin2": s2, "cos2": c2, "sin1_lat": s1 * la, "cos1_lat": c1 * la,
}
for k in range(1, 6):
    ctrl_cols[f"dec_{dec_lab[k]}"] = (dec_grp == k).astype(float)
ctrl_names = list(ctrl_cols)
Xc = np.column_stack([ctrl_cols[k] for k in ctrl_names])

# ---- abundance matrix ----------------------------------------------------------
Y = ab[tx.col.tolist()].to_numpy(dtype=np.float64)
seen_not_counted = (Y > 0) & (Y < 1e-6)                       # CPR code 1e-10: seen, not countable
audit = pd.DataFrame({
    "Accepted_ID": tx.Accepted_ID, "Taxon_Name": tx.Taxon_Name, "counting_method": tx.counting_method, "DRI": tx.DRI,
    "n_blank": np.isnan(Y).sum(0), "n_seen_not_counted": seen_not_counted.sum(0),
    "n_zero": (Y == 0).sum(0), "n_positive_counted": ((Y >= 1e-6)).sum(0),
})
Y[seen_not_counted] = np.nan                                  # excluded from count models
audit.to_csv(os.path.join(ROOT, "results", "data_audit.csv"), index=False)
print("seen-not-counted entries:", int(seen_not_counted.sum()), " blanks:", int(np.isnan(Y).sum()))

# ---- taxon groups (heuristic, editable) --------------------------------------------
COP = ("Calanus Neocalanus Nannocalanus Calanoides Rhincalanus Euchirella Euchaeta Paraeuchaeta Metridia Pleuromamma Candacia "
       "Labidocera Scaphocalanus Heterorhabdus Aetideus Amallothrix Anomalocera Centropages Copilia Eucalanus Subeucalanus "
       "Eucalanidae Haloptilus Paracandacia Phaenna Sapphirina Scolecithrix Scottocalanus Undeuchaeta Undinula Xanthocalanus "
       "Heterostylites Pontellina Pontellopsis Pontellidae Corycaeus Urocorycaeus Farranula Oithona Temora Acartia Isias "
       "Clausocalanus Ctenocalanus Pseudocalanus Paracalanus Microcalanus Microsetella Euterpina Macrosetella Lubbockia "
       "Lucicutia Mecynocera Tortanus Diaixis Acrocalanus Parathalestris Alteutha Oculosetella Siphonostomatoida Monstrilloida "
       "Harpacticoida Gaetanus Pseudochirella Augaptilus Miracia Clytemnestridae Scolecithricella Copepod Copepods Calanoid "
       "Euchaetidae Aetideus Para-Pseudocalanus Spiny").split()
DINO = ("Ceratium Dinophysis Protoperidinium Prorocentrum Gonyaulax Gymnodinium Katodinium Gyrodinium Noctiluca Pyrophacus Polykrikos "
        "Oxytoxum Ornithocercus Pyrocystis Phalacroma Scrippsiella Histioneis Podolampas Pronoctiluca Ptychodiscus Centrodinium "
        "Cystodinium Glenodinium Hexasterias Actiniscus Blepharocysta Goniodoma Ceratocorys Cladopyxis Amphisolenia Dinoflagellate "
        "Dinophyceae Exuviaella").split()
DIAT = ("Paralia Skeletonema Thalassiosira Dactyliosolen Rhizosolenia Chaetoceros Odontella Thalassiothrix Thalassionema Actinoptychus "
        "Asteromphalus Bacteriastrum Bellerochea Biddulphia Cerataulina Climacodium Coscinodiscus Detonula Ditylum Eucampia "
        "Guinardia Gyrosigma Hemiaulus Navicula Cylindrotheca Rhaphoneis Planktoniella Stephanopyxis Surirella Leptocylindrus "
        "Melosira Proboscia Neodenticula Hyalochaete Fragilariopsis Diatoms Grammatophora Nitzschia Striatella Asterionellopsis "
        "Pseudo-nitzschia Podosira Pseudosolenia Helicotheca Lauderia Bacillaria Corethron Membraneis Diploneis Meringosphaera "
        "Ephemera Pseudo Trichodesmium Phaeocystis").split()


def assign_group(name, method):
    n = name
    low = n.lower()
    first = re.split(r"[ \(/]", n)[0]
    if method == 3:
        if any(first.startswith(w) for w in DINO) or "dinoflag" in low:
            return "Dinoflagellates"
        if any(first.startswith(w) for w in DIAT) or "diatom" in low or "nitzschia" in low:
            return "Diatoms"
        return "Other phytoplankton"
    if any(k in low for k in ["euphausia"]):
        return "Euphausiids"
    if any(k in low for k in ["hyperiid", "gammarid", "amphipod", "caprelloid"]):
        return "Amphipods"
    if "chaetognath" in low:
        return "Chaetognaths"
    if any(k in low for k in ["fish", "pipefish", "ammodytidae"]):
        return "Fish eggs/larvae"
    if any(first.startswith(w) for w in COP) or "copepod" in low or "calanus" in low:
        return "Copepods"
    if any(k in low for k in ["thecosom", "cavolinia", "creseis", "diacria", "clio", "clione", "pterotrach", "firoloida", "carinaria",
                              "atlanta", "cuvierina", "peraclis", "gymnosomata", "pneumodermopsis", "notobranchaea", "mollusc",
                              "bivalvia", "echinospira", "cephalopoda"]):
        return "Molluscs"
    if any(k in low for k in ["decapoda", "sergestidae", "lucifer", "stomatopoda", "mysidacea", "cumacea", "isopoda", "lepas",
                              "cirripede", "podon", "evadne", "penilia", "cladocera", "ostracoda", "heterophryxus"]):
        return "Other crustaceans"
    if any(k in low for k in ["appendicularia", "salpidae", "doliolidae"]):
        return "Tunicates"
    return "Other zooplankton/protozoa"


tx["group"] = [assign_group(n, m) for n, m in zip(tx.Taxon_Name, tx.counting_method)]
size_class = {1: "large zooplankton (>=2 mm)", 2: "small zooplankton (<2 mm)", 3: "phytoplankton"}
tx["size_class"] = tx.counting_method.map(size_class)
tx[["Accepted_ID", "Taxon_Name", "WoRMS_Name", "Aphia_ID", "DRI", "counting_method", "size_class", "group"]].to_csv(
    os.path.join(ROOT, "results", "taxon_groups.csv"), index=False)
print(tx.group.value_counts().to_string())

# ---- save ---------------------------------------------------------------------------
cov = pd.DataFrame({
    "SampleId": ab.SampleId, "tow": ab.tow, "Latitude": ab.Latitude, "Longitude": ab.Longitude, "Year": ab.Year, "Month": ab.Month,
    "datetime_utc": dt.reset_index(drop=True).dt.strftime("%Y-%m-%d %H:%M"), "solar_hour": solar_hour.round(3),
    "sun_alt_deg": sun_alt.round(3), "light_state": state, "solar_midnight_alt_deg": min_alt.round(3),
    "moon_alt_deg": moon_alt.round(3), "moon_illum": illum.round(4), "moonlight_index": ML.round(4),
    "moonlight_bin": ML_bin, "moonlight_placebo_p730": ML_pl1.round(4), "moonlight_placebo_m730": ML_pl2.round(4), "decade_group": [dec_lab[i] for i in dec_grp], "darkness_stratum": stratum,
})
cov.to_csv(os.path.join(ROOT, "results", "sample_covariates.csv"), index=False)

work = os.path.join(ROOT, "work")
os.makedirs(work, exist_ok=True)
np.save(os.path.join(work, "Y.npy"), Y.astype(np.float32))
np.savez(os.path.join(work, "prep.npz"),
         Xc=Xc, ctrl_names=np.array(ctrl_names), tow=tow_code, cl=cl_code, fe=fe_code, year=year, dec_grp=dec_grp,
         night=night, twilight=twilight, night12=night12, dusk12=dusk12, ML=ML, ML_pl1=ML_pl1, ML_pl2=ML_pl2, ML_bin=ML_bin, el_bin=el_bin,
         hour_bin=hour_bin, win_mid=win_mid, win_noon=win_noon, stratum=stratum, sun_alt=sun_alt, solar_hour=solar_hour,
         lat=ab.Latitude.values, lon=ab.Longitude.values)
tx.to_csv(os.path.join(work, "taxa.csv"), index=False)

# ---- console diagnostics ----------------------------------------------------------------
print("\nlight state:", pd.Series(state).value_counts().to_dict())
print("moonlight bins (night samples only):", pd.Series(ML_bin[ML_bin >= 0]).value_counts().sort_index().to_dict())
print("darkness strata (all samples):", pd.Series(stratum).value_counts().sort_index().to_dict())
print("noon/midnight window samples by stratum:",
      {int(s): (int(((stratum == s) & win_noon).sum()), int(((stratum == s) & win_mid).sum())) for s in range(4)})
print("elevation bins:", pd.Series(el_bin).value_counts().sort_index().to_dict())
print("FE groups:", fe_code.max() + 1)
print(f"done in {time.time()-t0:.1f}s")
