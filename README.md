# Light regime and Continuous Plankton Recorder catches: analysis code and exported files

Code and exported files for the article *Lunar modulation of nocturnal surface availability in migratory zooplankton captured by towed plankton recorders* (Bulletin of the National Research Centre).

The analysis estimates, for each of 159 taxa, how the catch of the Continuous Plankton Recorder (CPR) changes with solar elevation and with moonlight, using 90,038 North Atlantic samples collected from 1958 to 2022. Poisson pseudo-maximum likelihood models with year-month fixed effects are fitted taxon by taxon, and placebo moons, independent calendar-year halves and an alternative estimator are used as checks.

## Data

The input data are not stored in this repository. Download version 6 of the CPR dataset from the Biological and Chemical Oceanography Data Management Office (BCO-DMO):

> Hélaouët P, Sheppard L, Johns D (2025) Continuous Plankton Recorder phytoplankton and zooplankton occurrence and count data from The CPR Survey in the Western North Atlantic Ocean from 1958 to 2022 (version 6). BCO-DMO. https://doi.org/10.26008/1912/bco-dmo.765141.6

and place these two files in a folder named `data/` at the top level of this repository (or point the environment variable `CPR_DATA_DIR` to the folder that holds them):

- `765141_v6_cpr-plankton-abundance.csv`
- `765141_v6_cpr-list-taxa.csv`

## Repository layout

```
code/
  01_prepare.py            solar and lunar variables for every sample; analysis-ready arrays
  02_fit_models.py         all models for all eligible taxa (parallel)
  03_export.py             exported tables in results/ and figure_data/
  06_analysis_figures.py   Figures 3 to 6 of the article, drawn from the exported tables
  lightlib.py              ephemeris, estimators, random-effects pooling, false discovery rate
  run_all.py               runs steps 01 to 03
results/                   exported tables (CSV)
requirements.txt           package versions used
```

Figures 1, 2 and 7 of the article are schematic illustrations and are not produced by this code. The file prefixes in `figure_data/` are internal panel indices and do not correspond to the figure numbers of the article.

## Requirements

Python 3.14.3 with the packages in `requirements.txt` (NumPy 2.4.2, SciPy 1.17.0, pandas 2.3.3, Matplotlib 3.11.2). Other recent versions are likely to work but were not tested.

```
pip install -r requirements.txt
```

## Running the analysis

```
python code/run_all.py
```

The three steps take about seven minutes on four cores. Step 03 alone takes about ten seconds and can be re-run after editing `results/taxon_groups.csv`. The figures are drawn with:

```
python code/06_analysis_figures.py
```

and are written to `figures/`.

## Main output tables (`results/`)

| File | Content |
|---|---|
| `taxon_light_effects.csv` | One row per taxon: night, solar elevation and moonlight effects with confidence intervals, q values, guild and replication |
| `coef_long.csv` | Every coefficient of every model for every taxon, in long format |
| `group_pooled_effects.csv` | Random-effects pooled effects by taxonomic group, size class and guild, with the median taxon and I-squared |
| `group_significance_counts.csv` | Number of night-up, night-down and moon-suppressed taxa by group |
| `moon_placebo_test.csv` | True moon compared with the two placebo moons |
| `split_half_replication.csv` | Replication of the night effect in even and odd calendar years |
| `decadal_trend_tests.csv` | Trend of the night effect across six eras |
| `midnight_sun_tests.csv` | Exploratory midnight to noon contrast across darkness strata |
| `robustness_summary.csv` | Agreement between estimators and night definitions |
| `key_numbers.csv` | Headline numbers quoted in the article |
| `taxon_eligibility.csv`, `taxon_groups.csv`, `data_audit.csv` | Eligibility screening, taxonomic groups and data audit |
| `separation_flagged_terms.csv` | Coefficients with an absolute log ratio above 8 (complete separation), which are blanked in all summaries |
| `sample_covariates.csv` | Solar elevation, local solar time and moonlight variables for every sample |

All ratios are catch ratios, that is multiplicative effects on the count per 3 m³ sample. Confidence intervals are 95% intervals from standard errors clustered by year-month.

## Citation

If you use the code or the tables, please cite the article and the dataset above.
