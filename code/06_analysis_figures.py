"""
06_analysis_figures.py - Figures 3-6: research-grade, OriginPro-style analysis figures (Times New Roman, large axis labels).
    Figure 3  night effect across taxa           Figure 4  graded response to sunlight
    Figure 5  moonlight masking                  Figure 6  replication, robustness and stability
Drawn only from figure_data/ and results/ (no model refits).  Output: figures/600dpi, figures/900dpi (PNG+TIFF), figures/vector_pdf
Usage: python code/06_analysis_figures.py [--preview] [--only 3 5]
"""
import os, re, sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, AutoMinorLocator, FixedLocator, NullFormatter
from scipy.stats import norm, spearmanr, pearsonr, kruskal

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
FD, RS, OUT = os.path.join(ROOT, "figure_data"), os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
PREVIEW = "--preview" in sys.argv
ONLY = [int(a) for a in sys.argv[sys.argv.index("--only") + 1:] if a.isdigit()] if "--only" in sys.argv else [3, 4, 5, 6]
rd = lambda folder, n: pd.read_csv(os.path.join(folder, n + ".csv"), low_memory=False)

# ---- deep saturated palette shared with Figures 1, 2 and 7
BLUE, ORNG, GREEN, PURP, GOLD, CRIM, NAVY, GRAY = "#0b44d9", "#ff6a00", "#00a36c", "#6a1b9a", "#ffb000", "#e0102a", "#0a2a7a", "#7d8aa3"
INK, INK2 = "#0b1b3a", "#3d4c68"
DIV = LinearSegmentedColormap.from_list("divbo", ["#b83a00", "#ff6a00", "#ffb98a", "#f4f6fb", "#9db9ff", "#0b44d9", "#07227a"])
FONT = "Times New Roman"
mpl.rcParams.update({
    "font.family": FONT, "mathtext.fontset": "stix", "font.size": 11,
    "axes.labelsize": 17, "axes.labelweight": "normal", "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12.5,
    "axes.linewidth": 1.9, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 6.5, "ytick.major.size": 6.5, "xtick.minor.size": 3.4, "ytick.minor.size": 3.4,
    "xtick.major.width": 1.6, "ytick.major.width": 1.6, "xtick.minor.width": 1.1, "ytick.minor.width": 1.1,
    "xtick.minor.visible": True, "ytick.minor.visible": True, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK, "figure.facecolor": "white", "savefig.facecolor": "white", "axes.axisbelow": True,
})
W = 9.5
CUR = 3
LX = {3: dict(a=0.008, b=0.545, c=0.545, d=0.545), 4: dict(a=0.008, b=0.008, c=0.478, d=0.478), 5: dict(a=0.008, b=0.47, c=0.008, d=0.47), 6: dict(a=0.01, b=0.34, c=0.67, d=0.01, e=0.34, f=0.67)}
M = rd(RS, "taxon_light_effects"); E = M[M.eligible].copy()
GC = {"night-up": BLUE, "night-down": ORNG, "no-diel-signal": GRAY, "unclassified": "#b9c1d0"}


def short(n):
    n = re.sub(r"\s*\((?:[Uu]nidentified|[Tt]otal|Atlantic-fin hel glac)\)", "", n)
    n = re.sub(r"\s*\('[^']*'[^)]*\)", "", n).replace(" complex", "")
    n = n.replace(" delicatissima", "").replace("Total traverse", "(traverse)").replace("Total Traverse", "(traverse)").replace(" Total", "").replace("V-VI", "V–VI").replace("I-IV", "I–IV")
    return re.sub(r"\s+", " ", n).strip()


def latin(n):
    return bool(re.match(r"^[A-Z][a-z-]+( [a-z-]+| spp\.)", short(n))) and "Total" not in n and "Traverse" not in n


def italicize(ax, names, axis="y"):
    for lab, n in zip(ax.get_yticklabels() if axis == "y" else ax.get_xticklabels(), names):
        if latin(n):
            lab.set_fontstyle("italic")


fmt = lambda v, _=None: f"{v:g}".replace("-", "−")


def logaxis(ax, axis, ticks, base=10):
    getattr(ax, f"set_{axis}scale")("log", base=base)
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(FixedLocator(list(ticks))); a.set_major_formatter(FuncFormatter(fmt)); a.set_minor_formatter(NullFormatter())


def letter(ax, ch, dx=None, dy=1.02):
    pos = ax.get_position()
    dx = (LX[CUR][ch] - pos.x0) / pos.width
    dy = 1 + 0.014 / pos.height                      # same figure-space gap above every panel
    ax.text(dx, dy, f"({ch})", transform=ax.transAxes, fontsize=21, fontweight="bold", va="bottom", ha="left")


def refline(ax, v=1, axis="x"):
    (ax.axvline if axis == "x" else ax.axhline)(v, color=INK2, lw=1.1, ls=(0, (5, 3)), zorder=1)


def stat_box(ax, txt, loc="upper left", size=10.5):
    size = size * 1.22
    xy = {"upper left": (0.055, 0.945, "left", "top"), "upper right": (0.945, 0.945, "right", "top"), "lower right": (0.945, 0.055, "right", "bottom"), "lower left": (0.055, 0.055, "left", "bottom")}[loc]
    ax.text(xy[0], xy[1], txt, transform=ax.transAxes, ha=xy[2], va=xy[3], fontsize=size, linespacing=1.35,
            bbox=dict(boxstyle="square,pad=0.3", fc="white", ec=INK, lw=0.9, alpha=0.95), zorder=10)


def pstr(p):
    return "p < 0.001" if p < 1e-3 else f"p = {p:.3f}"


def save(fig, name):
    if PREVIEW:
        os.makedirs(os.path.join(OUT, "preview"), exist_ok=True)
        fig.savefig(os.path.join(OUT, "preview", name + ".png"), dpi=100)
    else:
        for dpi in (600, 900):
            d = os.path.join(OUT, f"{dpi}dpi"); os.makedirs(d, exist_ok=True)
            fig.savefig(os.path.join(d, f"{name}_{dpi}dpi.png"), dpi=dpi)
            fig.savefig(os.path.join(d, f"{name}_{dpi}dpi.tiff"), dpi=dpi, pil_kwargs={"compression": "tiff_adobe_deflate"})
        os.makedirs(os.path.join(OUT, "vector_pdf"), exist_ok=True)
        fig.savefig(os.path.join(OUT, "vector_pdf", name + ".pdf"))
    plt.close(fig)
    print("saved", name)


# ============================================================================ FIGURE 3
def fig3():
    global CUR
    CUR = 3
    f = rd(FD, "fig2a_night_effect_by_taxon")
    fig = plt.figure(figsize=(W, 9.8))
    dcol = {"night-up": BLUE, "night-down": ORNG, "no clear effect": "#aab4c6"}
    # (a) ranked lollipop
    ax = fig.add_axes([0.232, 0.055, 0.233, 0.905])
    up = f[f.night_direction == "night-up"].nlargest(17, "night_ratio").sort_values("night_ratio")
    dn = f[f.night_direction == "night-down"].nsmallest(6, "night_ratio").sort_values("night_ratio", ascending=False)
    rows = pd.concat([dn, pd.DataFrame([{"Taxon_Name": ""}]), up]).reset_index(drop=True)
    for i, r in rows.iterrows():
        if r.Taxon_Name == "":
            continue
        col = BLUE if r.night_direction == "night-up" else ORNG
        ax.plot([1, r.night_ratio], [i, i], color=col, lw=3.60, alpha=0.28, solid_capstyle="butt", zorder=2)
        ax.plot([r.night_ratio_lo, r.night_ratio_hi], [i, i], color=col, lw=2.16, zorder=3, solid_capstyle="butt")
        ax.scatter(r.night_ratio, i, s=75, color=col, edgecolor=INK, linewidth=0.6, zorder=4)
        ax.text(r.night_ratio_hi * 1.24 if r.night_ratio > 1 else 1.34, i, f"{r.night_ratio:.1f}" if r.night_ratio >= 1 else f"{r.night_ratio:.2f}", fontsize=11.8, va="center", ha="left", color=col, fontweight="bold")
    refline(ax, 1)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([short(n) for n in rows.Taxon_Name], fontsize=13.0); italicize(ax, list(rows.Taxon_Name))
    ax.set_ylim(-0.8, len(rows) - 0.2)
    logaxis(ax, "x", (0.5, 1, 2, 5, 10, 30), base=10); ax.set_xlim(0.4, 190)
    ax.set_xlabel("Night:day catch ratio"); ax.yaxis.set_minor_locator(FixedLocator([])); ax.tick_params(axis="y", which="both", length=0)
    ax.text(1.45, 6.0, "night-up taxa", color=BLUE, fontsize=14.3, fontweight="bold", va="center", ha="left")
    ax.text(18, 2.5, "night-down", color=ORNG, fontsize=14.3, fontweight="bold", ha="center")
    letter(ax, "a", dx=-1.05)
    # (b) volcano
    ax = fig.add_axes([0.585, 0.745, 0.385, 0.215])
    ycap = 50
    f["y"] = f.neg_log10_q.clip(upper=ycap)
    mk = {"large zooplankton (>=2 mm)": "o", "small zooplankton (<2 mm)": "^", "phytoplankton": "s"}
    for dname in ("no clear effect", "night-down", "night-up"):
        for sc, m_ in mk.items():
            t = f[(f.night_direction == dname) & (f.size_class == sc)]
            ax.scatter(t.log2_ratio, t.y, s=49, marker=m_, color=dcol[dname], alpha=0.9, edgecolor=INK, linewidth=0.4, zorder=3 if dname != "no clear effect" else 2)
    ax.axhline(-np.log10(0.05), color=INK2, lw=1.32, ls=(0, (5, 3)), zorder=1); ax.axvline(0, color=INK2, lw=1.32, zorder=1)
    ax.set_xlim(-9.2, 6.2); ax.set_ylim(-2, ycap + 4)
    ax.set_xlabel(r"$\log_2$ night:day catch ratio"); ax.set_ylabel(r"$-\log_{10}\,q$")
    ax.xaxis.set_minor_locator(AutoMinorLocator(2)); ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    h1 = [Line2D([], [], marker="o", ls="", color=dcol[k], mec=INK, mew=0.5, ms=8.5, label=l) for k, l in (("night-up", "night-up (53)"), ("night-down", "night-down (12)"), ("no clear effect", "no clear effect (94)"))]
    ax.legend(handles=h1, loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=11.9, handletextpad=0.2, borderaxespad=0.9)
    letter(ax, "b", dx=-0.19)
    # (c) pooled forest
    ax = fig.add_axes([0.700, 0.435, 0.270, 0.225])
    g = rd(FD, "fig2b_night_effect_by_group")
    g = g[((g.scope == "group") & (g.k_taxa >= 3)) | (g.scope == "all")].copy()
    g["label"] = np.where(g.scope == "all", "All taxa", g.name.str.replace("Other zooplankton/protozoa", "Other zoopl.").str.replace("Other crustaceans", "Other crust."))
    g = g.sort_values("pooled_ratio").reset_index(drop=True)
    for i, r in g.iterrows():
        col = BLUE if r.ratio_lo > 1 else (ORNG if r.ratio_hi < 1 else GRAY)
        ax.plot([r.ratio_lo, r.ratio_hi], [i, i], color=col, lw=2.88, solid_capstyle="butt", zorder=3)
        ax.scatter(r.pooled_ratio, i, s=92, color=col, edgecolor=INK, linewidth=0.6, zorder=4)
        ax.scatter(r.median_ratio, i, s=49, marker="D", facecolor="white", edgecolor=INK, linewidth=1.1, zorder=5)
    refline(ax, 1)
    ax.set_yticks(range(len(g))); ax.set_yticklabels([f"{l} ({k})" for l, k in zip(g.label, g.k_taxa)], fontsize=13.0)
    logaxis(ax, "x", (0.5, 1, 2, 4), base=10); ax.set_xlim(0.6, 7.2); ax.set_ylim(-0.7, len(g) - 0.3)
    ax.set_xlabel("Pooled ratio"); ax.yaxis.set_minor_locator(FixedLocator([])); ax.tick_params(axis="y", which="both", length=0)
    ax.scatter([], [], s=92, color=BLUE, edgecolor=INK, label="pooled mean"); ax.scatter([], [], s=49, marker="D", facecolor="white", edgecolor=INK, linewidth=1.1, label="median taxon")
    ax.legend(loc="lower right", fontsize=11.9, handletextpad=0.2, borderaxespad=0.9)
    letter(ax, "c", dx=-0.80)
    # (d) distribution by size class
    ax = fig.add_axes([0.585, 0.080, 0.385, 0.255])
    order = ["large zooplankton (>=2 mm)", "small zooplankton (<2 mm)", "phytoplankton"]
    labs = ["large\nzoopl.", "small\nzoopl.", "phyto-\nplankton"]
    vals = [f[f.size_class == k].log2_ratio.values for k in order]
    kw = kruskal(*vals)
    ax.boxplot(vals, positions=range(3), widths=0.5, patch_artist=True, showfliers=False, whis=(10, 90), manage_ticks=False,
               medianprops=dict(color=INK, lw=2.40), whiskerprops=dict(color=INK, lw=1.44), capprops=dict(color=INK, lw=1.44), boxprops=dict(facecolor="#dbe6ff", edgecolor=INK, lw=1.56))
    rng = np.random.default_rng(3)
    for i, k in enumerate(order):
        t = f[f.size_class == k]
        ax.scatter(i + rng.uniform(-0.2, 0.2, len(t)), t.log2_ratio, s=29, c=[dcol[d] for d in t.night_direction], edgecolor=INK, linewidth=0.3, alpha=0.9, zorder=4)
    ax.axhline(0, color=INK2, lw=1.32, ls=(0, (5, 3)), zorder=1)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{l}\n(n = {len(v)})" for l, v in zip(labs, vals)], fontsize=13.0); ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_ylabel(r"$\log_2$ night:day ratio"); ax.set_xlim(-0.6, 2.6)
    stat_box(ax, f"Kruskal–Wallis\nH = {kw.statistic:.1f}, {pstr(kw.pvalue)}", "upper right", 10.2)
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    letter(ax, "d", dx=-0.19)
    save(fig, "Figure3_night_effect")


# ============================================================================ FIGURE 4
def fig4():
    global CUR
    CUR = 4
    fig = plt.figure(figsize=(W, 9.0))
    order = ["< -12 deg (astronomical/nautical dark)", "-12 to -6 deg", "-6 to 0 deg (civil twilight)", "0 to 15 deg", "> 15 deg (reference)"]
    ax = fig.add_axes([0.095, 0.575, 0.36, 0.365])
    t = rd(FD, "fig3a_elevation_response_taxon"); t["x"] = t.bin.map({b: i for i, b in enumerate(order)})
    for aid, s_ in t[t.guild == "night-up"].groupby("Accepted_ID"):
        s_ = s_.sort_values("x"); ax.plot(s_.x, s_.ratio_vs_high_sun, color=BLUE, lw=0.84, alpha=0.20, zorder=1)
    p = rd(FD, "fig3b_elevation_response_group"); p = p[p.scope == "guild"].copy(); p["x"] = p.bin.map({b: i for i, b in enumerate(order)})
    for gname, off, col in (("night-up", -0.05, BLUE), ("night-down", 0.05, ORNG)):
        s_ = p[p.name == gname].sort_values("x")
        ax.fill_between(s_.x + off, s_.ratio_lo, s_.ratio_hi, color=col, alpha=0.18, lw=0.00, zorder=2)
        ax.plot(s_.x + off, s_.pooled_ratio, color=col, lw=3.36, marker="o", ms=10.4, mec=INK, mew=0.7, zorder=4)
    refline(ax, 1, "y"); logaxis(ax, "y", (0.5, 1, 2, 4, 8, 16), base=2); ax.set_ylim(0.4, 28); ax.set_xlim(-0.3, 4.3)
    ax.set_xticks(range(5)); ax.set_xticklabels(["< −12", "−12\nto −6", "−6\nto 0", "0\nto 15", "> 15"], fontsize=13.0); ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_xlabel("Solar elevation (°)"); ax.set_ylabel("Catch ratio vs. sun > 15°")
    ax.text(0.2, 7.6, "night-up taxa (48)", color=BLUE, fontsize=14.3, fontweight="bold", transform=ax.get_yaxis_transform())
    ax.text(0.2, 0.66, "night-down taxa (13)", color="#c24a0f", fontsize=14.3, fontweight="bold", transform=ax.get_yaxis_transform(), va="top")
    ax.text(3.0, 19, "thin lines: single taxa", color=INK2, fontsize=11.9, ha="center", style="italic")
    letter(ax, "a", dx=-0.21)
    ax = fig.add_axes([0.095, 0.090, 0.36, 0.385])
    d = rd(FD, "fig3d_solar_hour_profile_group"); d = d[d.scope == "guild"]
    ax.axvspan(0, 6, color=NAVY, alpha=0.08, lw=0.00); ax.axvspan(18, 24, color=NAVY, alpha=0.08, lw=0.00)
    for gname in ("no-diel-signal", "night-down", "night-up"):
        s_ = d[d.name == gname].sort_values("hour_center")
        ax.fill_between(s_.hour_center, s_.ratio_lo, s_.ratio_hi, color=GC[gname], alpha=0.20, lw=0.00, zorder=2)
        ax.plot(s_.hour_center, s_.pooled_ratio, color=GC[gname], lw=3.36, marker="o", ms=9.8, mec=INK, mew=0.7, zorder=4, label={"night-up": "night-up (48)", "night-down": "night-down (13)", "no-diel-signal": "no diel signal (92)"}[gname])
    refline(ax, 1, "y"); logaxis(ax, "y", (0.25, 0.5, 1, 2, 4), base=2)
    ax.set_xlim(0, 24); ax.set_ylim(0.2, 6.5); ax.set_xticks(range(0, 25, 3))
    ax.set_xlabel("Local solar time (h)"); ax.set_ylabel("Catch relative to daily mean")
    ax.text(3, 0.30, "solar night", fontsize=12.4, color=INK2, ha="center", style="italic"); ax.text(21, 0.30, "solar night", fontsize=12.4, color=INK2, ha="center", style="italic")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=1, fontsize=12.6, handlelength=1.6, borderaxespad=0.1)
    ax.xaxis.set_minor_locator(FixedLocator(np.arange(1.5, 24, 3)))
    letter(ax, "b", dx=-0.21)
    ax = fig.add_axes([0.680, 0.500, 0.300, 0.440])
    hp = rd(FD, "fig3c_solar_hour_profile_taxon")
    top = list(E[E.guild == "night-up"].sort_values("night_beta", ascending=False).head(26).Taxon_Name)
    mat = hp[hp.Taxon_Name.isin(top)].pivot(index="Taxon_Name", columns="hour_center", values="estimate").reindex(top) / np.log(2)
    pm = ax.pcolormesh(np.arange(0, 25, 3), np.arange(len(top) + 1), mat.values, cmap=DIV, norm=TwoSlopeNorm(0, -3, 3), edgecolor="white", linewidth=0.6)
    ax.set_ylim(len(top), 0); ax.set_xlim(0, 24)
    ax.set_yticks(np.arange(len(top)) + 0.5); ax.set_yticklabels([short(n) for n in top], fontsize=11.9); italicize(ax, top)
    ax.tick_params(axis="y", which="both", length=0); ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.set_xticks(range(0, 25, 6)); ax.xaxis.set_minor_locator(FixedLocator(range(3, 24, 6))); ax.set_xlabel("Local solar time (h)", fontsize=16.1)
    cax = fig.add_axes([0.715, 0.412, 0.230, 0.012])
    cb = fig.colorbar(pm, cax=cax, orientation="horizontal", ticks=[-3, -2, -1, 0, 1, 2, 3]); cb.ax.tick_params(labelsize=10, length=3, width=0.8); cb.outline.set_linewidth(1.0)
    cb.set_label(r"$\log_2$ catch relative to daily mean", fontsize=14.3, labelpad=3)
    ax.set_title("26 strongest night-up taxa", fontsize=14.9, fontweight="bold", loc="left", pad=5)
    letter(ax, "c", dx=-0.80, dy=1.05)
    ax = fig.add_axes([0.590, 0.090, 0.385, 0.235])
    piv = t.pivot_table(index="Accepted_ID", columns="bin", values="estimate")
    xx = piv["0 to 15 deg"] / np.log(2); yy = piv["< -12 deg (astronomical/nautical dark)"] / np.log(2)
    gmap = E.set_index("Accepted_ID").guild
    ok = xx.notna() & yy.notna()
    for gname in ("no-diel-signal", "unclassified", "night-down", "night-up"):
        ids = [i for i in xx[ok].index if gmap.get(i) == gname]
        ax.scatter(xx[ids], yy[ids], s=43, color=GC[gname], edgecolor=INK, linewidth=0.4, alpha=0.92, zorder=3)
    lim = (-2.2, 4.4); ax.plot(lim, lim, color=INK2, lw=1.32, ls=(0, (5, 3)), zorder=1)
    b1, b0 = np.polyfit(xx[ok], yy[ok], 1); xs_ = np.array(lim)
    ax.plot(xs_, b0 + b1 * xs_, color=CRIM, lw=2.28, zorder=2)
    rho, pp = spearmanr(xx[ok], yy[ok])
    ax.set_xlim(lim); ax.set_ylim(-2.2, 6.2)
    ax.set_xlabel(r"$\log_2$ ratio, sun 0–15°"); ax.set_ylabel(r"$\log_2$ ratio, sun < −12°")
    stat_box(ax, f"n = {int(ok.sum())} taxa\nSpearman ρ = {rho:.2f}\nslope = {b1:.2f}", "upper left", 10.2)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2)); ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    letter(ax, "d", dx=-0.21)
    save(fig, "Figure4_light_dose_response")


# ============================================================================ FIGURE 5
def fig5():
    global CUR
    CUR = 5
    fig = plt.figure(figsize=(W, 8.8))
    ax = fig.add_axes([0.095, 0.575, 0.355, 0.365])
    d = rd(FD, "fig4c_moonlight_dose_response_group"); d = d[d.scope == "guild"]
    for gname, off in (("no-diel-signal", 0.0), ("night-down", 0.009), ("night-up", -0.009)):
        s_ = d[d.name == gname].sort_values("median_ML"); col = GC[gname]
        if gname == "night-up":
            ax.fill_between(s_.median_ML, s_.ratio_lo, s_.ratio_hi, color=BLUE, alpha=0.18, lw=0.00, zorder=2)
        ax.errorbar(s_.median_ML + off, s_.pooled_ratio, yerr=[s_.pooled_ratio - s_.ratio_lo, s_.ratio_hi - s_.pooled_ratio], color=col, lw=3.60 if gname == "night-up" else 1.7, marker="o",
                    ms=11.1 if gname == "night-up" else 6, mec=INK, mew=0.7, capsize=2.6, elinewidth=1.2, zorder=4 if gname == "night-up" else 3, alpha=1 if gname == "night-up" else 0.85,
                    label={"night-up": "night-up (48)", "night-down": "night-down (13)", "no-diel-signal": "no diel signal (92)"}[gname])
    refline(ax, 1, "y"); ax.set_xlim(-0.03, 0.64); ax.set_ylim(0.66, 1.34)
    ax.set_xlabel("Moonlight index"); ax.set_ylabel("Catch vs. moonless night")
    ax.legend(loc="upper left", fontsize=12.6, handlelength=1.6, borderaxespad=0.3, ncol=1)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2)); ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    letter(ax, "a", dx=-0.21)
    ax = fig.add_axes([0.700, 0.575, 0.280, 0.365])
    f = rd(FD, "fig4a_moonlight_by_taxon")
    sg = f[f.moonlight_direction == "moonlight-suppressed"].copy()
    sg["drp"] = sg.night_ratio_at_p90_moon / sg.night_moonless_ratio
    sg = sg.sort_values("drp", ascending=False).reset_index(drop=True)
    for i, r in sg.iterrows():
        ax.annotate("", xy=(r.night_ratio_at_p90_moon, i), xytext=(r.night_moonless_ratio, i), arrowprops=dict(arrowstyle="-|>,head_length=0.7,head_width=0.38", color=GREEN, lw=2.64, shrinkA=5, shrinkB=6), zorder=2)
        ax.scatter(r.night_moonless_ratio, i, s=89, facecolor="white", edgecolor=INK, linewidth=1.5, zorder=4)
        ax.scatter(r.night_ratio_at_p90_moon, i, s=101, color=GREEN, edgecolor=INK, linewidth=0.7, zorder=5)
        ax.text(r.night_moonless_ratio * 1.28, i, f"{(r.drp - 1) * 100:.0f}%".replace("-", "−"), fontsize=12.4, color="#00694a", fontweight="bold", ha="left", va="center")
    refline(ax, 1)
    ax.set_yticks(range(len(sg))); ax.set_yticklabels([short(n) for n in sg.Taxon_Name], fontsize=13.0)
    for lab, n in zip(ax.get_yticklabels(), sg.Taxon_Name):
        if latin(n):
            lab.set_fontstyle("italic")
    logaxis(ax, "x", (1, 2, 5, 10, 20), base=10); ax.set_xlim(0.5, 120); ax.set_ylim(len(sg) - 0.4, -0.7)
    ax.set_xlabel("Night:day catch ratio"); ax.yaxis.set_minor_locator(FixedLocator([])); ax.tick_params(axis="y", which="both", length=0)
    ax.scatter([], [], s=89, facecolor="white", edgecolor=INK, linewidth=1.5, label="moonless"); ax.scatter([], [], s=101, color=GREEN, edgecolor=INK, label="bright moon")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=12.6, handletextpad=0.2, columnspacing=1.2, borderaxespad=0.3)
    letter(ax, "b", dx=-0.74, dy=1.12)
    ax = fig.add_axes([0.095, 0.085, 0.355, 0.375])
    f["x"] = np.log2(f.night_moonless_ratio); f["y"] = np.log2(f.moonlight_ratio_p90)
    ns = f[f.moonlight_direction == "no clear effect"]
    ax.scatter(ns.x, ns.y, s=43, color="#aab4c6", edgecolor=INK, linewidth=0.35, alpha=0.9, zorder=2)
    sup = f[f.moonlight_direction == "moonlight-suppressed"]; enh = f[f.moonlight_direction == "moonlight-enhanced"]
    ax.scatter(sup.x, sup.y, s=101, color=GREEN, edgecolor=INK, linewidth=0.7, zorder=4)
    ax.scatter(enh.x, enh.y, s=101, marker="s", facecolor="white", edgecolor=GREEN, linewidth=1.8, zorder=4)
    ax.axhline(0, color=INK2, lw=1.32, ls=(0, (5, 3)), zorder=1); ax.axvline(0, color=INK2, lw=1.32, ls=(0, (5, 3)), zorder=1)
    rho, pp = spearmanr(f.x, f.y)
    k_ = f[f.x > 1.0]; rho2, pp2 = spearmanr(k_.x, k_.y)
    ax.set_xlim(-2.6, 5.8); ax.set_ylim(-4.3, 1.6)
    ax.set_xlabel(r"$\log_2$ night:day ratio (moonless)"); ax.set_ylabel(r"$\log_2$ bright-moon ratio")
    stat_box(ax, f"all taxa: ρ = {rho:.2f} ({pstr(pp)})\nstrong migrators: ρ = {rho2:.2f} ({pstr(pp2)})", "lower left", 10)
    ax.scatter([], [], s=101, color=GREEN, edgecolor=INK, label="suppressed (7)"); ax.scatter([], [], s=101, marker="s", facecolor="white", edgecolor=GREEN, linewidth=1.8, label="enhanced (1)"); ax.scatter([], [], s=43, color="#aab4c6", edgecolor=INK, label="no clear effect (151)")
    ax.legend(loc="upper right", fontsize=12.4, handletextpad=0.2, borderaxespad=0.2)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2)); ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    letter(ax, "c", dx=-0.21)
    ax = fig.add_axes([0.700, 0.085, 0.280, 0.375])
    e = rd(FD, "fig4e_placebo_moon_pooled"); e = e[e.scope == "guild"]
    gl = ["night-up", "no-diel-signal", "night-down"]; glab = {"night-up": "night-up", "no-diel-signal": "no diel\nsignal", "night-down": "night-down"}
    for j, gname in enumerate(gl):
        for k, (lab, off, mk_) in enumerate((("real moon", -0.27, "o"), ("placebo moon (+730 d)", 0.0, "s"), ("placebo moon (-730 d)", 0.27, "D"))):
            r = e[(e.name == gname) & (e.model_label == lab)].iloc[0]; y = j + off
            col = GC[gname] if k == 0 else "#5a6579"
            ax.plot([r.ratio_lo, r.ratio_hi], [y, y], color=col, lw=2.88, solid_capstyle="butt", zorder=3)
            ax.scatter(r.pooled_ratio_p90, y, s=104 if k == 0 else 46, marker=mk_, facecolor=col if k == 0 else "white", edgecolor=INK if k == 0 else col, linewidth=0.7 if k == 0 else 1.6, zorder=4)
    refline(ax, 1)
    ax.set_yticks(range(3)); ax.set_yticklabels([f"{glab[g]}\n(n = {int(e[e.name == g].k_taxa.iloc[0])})" for g in gl], fontsize=13.0)
    ax.set_ylim(2.6, -0.55); logaxis(ax, "x", (0.6, 1, 2, 4), base=10); ax.set_xlim(0.56, 4.6)
    ax.set_xlabel("Catch at bright moonlight"); ax.yaxis.set_minor_locator(FixedLocator([])); ax.tick_params(axis="y", which="both", length=0)
    ax.scatter([], [], s=104, color=BLUE, edgecolor=INK, label="real moon"); ax.scatter([], [], s=66, marker="s", facecolor="white", edgecolor="#5a6579", linewidth=1.6, label="placebo +730 d")
    ax.scatter([], [], s=66, marker="D", facecolor="white", edgecolor="#5a6579", linewidth=1.6, label="placebo −730 d")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), fontsize=11.9, handletextpad=0.2, borderaxespad=0.2)
    letter(ax, "d", dx=-0.58)
    save(fig, "Figure5_moonlight_effect")


# ============================================================================ FIGURE 6
def fig6():
    global CUR
    CUR = 6
    fig = plt.figure(figsize=(W, 7.2))
    cols = [0.082, 0.410, 0.738]; wd = 0.235; ht = wd * W / 7.2; rows = [0.595, 0.150]      # six exactly square panels: no equal-aspect shrinkage, tops line up
    R = {"a": [cols[0], rows[0], wd, ht], "b": [cols[1], rows[0], wd, ht], "c": [cols[2], rows[0], wd, ht], "d": [cols[0], rows[1], wd, ht], "e": [cols[1], rows[1], wd, ht], "f": [cols[2], rows[1], wd, ht]}
    LS = 15
    ax = fig.add_axes(R["a"])
    s_ = rd(FD, "fig7b_split_half_replication").dropna(subset=["even_night_beta", "odd_night_beta"])
    for gname, col in (("no-diel-signal", "#b0b9ca"), ("unclassified", "#d4d9e3"), ("night-down", ORNG), ("night-up", BLUE)):
        t = s_[s_.guild == gname]
        ax.scatter(t.even_night_beta / np.log(2), t.odd_night_beta / np.log(2), s=43, color=col, edgecolor=INK, linewidth=0.4, alpha=0.95, zorder=3)
    lim = (-2.4, 5.4); ax.plot(lim, lim, color=INK2, lw=1.32, ls=(0, (5, 3)), zorder=1); ax.set_xlim(lim); ax.set_ylim(lim)
    x_, y_ = s_.even_night_beta / np.log(2), s_.odd_night_beta / np.log(2)
    b1, b0 = np.polyfit(x_, y_, 1); ax.plot(lim, b0 + b1 * np.array(lim), color=CRIM, lw=2.16, zorder=2)
    rep = rd(FD, "fig7d_split_half_rates").set_index("guild")
    stat_box(ax, f"r = {pearsonr(x_, y_)[0]:.2f}, slope {b1:.2f}\nn = {len(s_)}\nnight-up {int(rep.loc['night-up','n_replicated_in_odd_years'])}/{int(rep.loc['night-up','n_taxa'])} replicate", "lower right", 9.6)
    ax.set_xlabel(r"$\log_2$ ratio, even years", fontsize=LS); ax.set_ylabel(r"$\log_2$ ratio, odd years", fontsize=LS)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2)); ax.yaxis.set_minor_locator(AutoMinorLocator(2)); ax.set_aspect("equal", adjustable="box")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, mec=INK, mew=0.4, ms=8.5, label=l) for c, l in ((BLUE, "night-up"), (ORNG, "night-down"), ("#b0b9ca", "no diel signal"))], loc="upper left", fontsize=11.7, handletextpad=0.1, borderaxespad=0.15)
    letter(ax, "a", dx=-0.28, dy=1.03)
    ax = fig.add_axes(R["b"])
    q = rd(FD, "fig7a_estimator_comparison_taxon").merge(E[["Accepted_ID", "night_direction", "night_q"]], on="Accepted_ID")
    dcol = {"night-up": BLUE, "night-down": ORNG, "no clear effect": "#b0b9ca"}
    for dname in ("no clear effect", "night-down", "night-up"):
        t = q[q.night_direction == dname]
        ax.scatter(t.night_z, t.FE_night_z, s=43, color=dcol[dname], edgecolor=INK, linewidth=0.4, alpha=0.95, zorder=3)
    ax.axhline(0, color=INK2, lw=1.20, zorder=1); ax.axvline(0, color=INK2, lw=1.20, zorder=1)
    for a_ in ("x", "y"):
        getattr(ax, f"set_{a_}scale")("symlog", linthresh=4, linscale=0.6)
        axx = ax.xaxis if a_ == "x" else ax.yaxis
        axx.set_major_locator(FixedLocator([-30, -10, -3, 0, 3, 10, 30, 100])); axx.set_major_formatter(FuncFormatter(fmt)); axx.set_minor_formatter(NullFormatter())
    ax.set_xlim(-12, 120); ax.set_ylim(-12, 120)
    sp = spearmanr(q.night_z, q.FE_night_z)[0]; sig = q[q.night_q < 0.05]
    stat_box(ax, f"ρ = {sp:.2f}\nsign agreement\n{100 * (np.sign(sig.night_z) == np.sign(sig.FE_night_z)).mean():.0f}% (n = {len(sig)})", "upper left", 9.6)
    ax.set_xlabel("z, Poisson year-month FE", fontsize=LS); ax.set_ylabel("z, log(1+count) OLS", fontsize=LS)
    letter(ax, "b", dx=-0.28, dy=1.03)
    ax = fig.add_axes(R["c"])
    for dname in ("no clear effect", "night-down", "night-up"):
        t = q[q.night_direction == dname]
        ax.scatter(t.night_beta / np.log(2), t.night12_beta / np.log(2), s=43, color=dcol[dname], edgecolor=INK, linewidth=0.4, alpha=0.95, zorder=3)
    lim = (-2.4, 5.4); ax.plot(lim, lim, color=INK2, lw=1.32, ls=(0, (5, 3)), zorder=1); ax.set_xlim(lim); ax.set_ylim(lim)
    xx_, yy_ = q.night_beta / np.log(2), q.night12_beta / np.log(2); bb1, bb0 = np.polyfit(xx_, yy_, 1)
    ax.plot(lim, bb0 + bb1 * np.array(lim), color=CRIM, lw=2.16, zorder=2)
    stat_box(ax, f"r = {pearsonr(xx_, yy_)[0]:.3f}\nslope {bb1:.2f}\nn = {len(q)}", "lower right", 9.6)
    ax.set_xlabel(r"$\log_2$ ratio, night < −6°", fontsize=LS); ax.set_ylabel(r"$\log_2$ ratio, night < −12°", fontsize=LS)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2)); ax.yaxis.set_minor_locator(AutoMinorLocator(2)); ax.set_aspect("equal", adjustable="box")
    letter(ax, "c", dx=-0.28, dy=1.03)
    ax = fig.add_axes(R["d"])
    dd = rd(FD, "fig6b_night_effect_by_decade_group"); dd = dd[dd.scope == "guild"]
    tr = rd(RS, "decadal_trend_tests").set_index(["scope", "name"])
    for gname, off in (("no-diel-signal", 0.0), ("night-down", 0.09), ("night-up", -0.09)):
        t = dd[dd.name == gname].sort_values("di")
        ax.errorbar(t.di + off, t.pooled_ratio, yerr=[t.pooled_ratio - t.ratio_lo, t.ratio_hi - t.pooled_ratio], color=GC[gname], lw=3.12, marker="o", ms=9.8, mec=INK, mew=0.6, capsize=2.8, elinewidth=1.3, zorder=4)
    refline(ax, 1, "y"); logaxis(ax, "y", (0.5, 1, 2, 4, 8), base=2); ax.set_ylim(0.26, 20); ax.set_xlim(-0.4, 5.4)
    ax.set_xticks(range(6)); ax.set_xticklabels(["58–69", "70s", "80s", "90s", "00s", "10–22"], fontsize=12.4); ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_ylabel("Pooled night:day ratio", fontsize=LS); ax.set_xlabel("Era", fontsize=LS)
    tu = tr.loc[("guild", "night-up")]
    ax.text(0.04, 0.96, f"night-up ({int(tu.k_taxa)})", color=BLUE, fontsize=13.0, fontweight="bold", transform=ax.transAxes, va="top")
    ax.text(0.04, 0.855, f"trend {tu.slope_log_ratio_per_decade:+.3f}/decade".replace("-", "−"), color=INK2, fontsize=12.0, transform=ax.transAxes, va="top")
    ax.text(0.04, 0.775, f"{pstr(tu.p)}", color=INK2, fontsize=12.0, transform=ax.transAxes, va="top")
    ax.text(0.04, 0.115, "no diel signal", color=INK2, fontsize=12.4, fontweight="bold", transform=ax.transAxes); ax.text(0.04, 0.03, "night-down", color="#c24a0f", fontsize=12.4, fontweight="bold", transform=ax.transAxes)
    letter(ax, "d", dx=-0.28, dy=1.03)
    ax = fig.add_axes(R["e"])
    z = rd(FD, "fig4f_placebo_moon_by_taxon"); z = z[z.guild == "night-up"]
    xs = np.linspace(-9, 6, 400); ax.plot(xs, norm.cdf(xs), color=INK2, lw=1.44, ls=(0, (5, 3)), zorder=1)
    for lab, col, lw_ in (("placebo moon (+730 d)", "#9aa6bb", 2.0), ("placebo moon (-730 d)", "#5a6579", 2.0), ("real moon", BLUE, 3.0)):
        v = np.sort(z[z.model_label == lab].z.dropna().values)
        ax.step(np.r_[v, 6], np.r_[np.arange(1, len(v) + 1) / len(v), 1.0], where="post", color=col, lw=lw_, zorder=3 if lab == "real moon" else 2)
    ax.set_xlim(-9, 6); ax.set_ylim(0, 1.02); ax.set_xlabel("Moonlight z (night-up taxa)", fontsize=LS); ax.set_ylabel("Cumulative share", fontsize=LS)
    ax.text(-8.6, 0.93, "real moon", color=BLUE, fontsize=13.0, fontweight="bold"); ax.text(-8.6, 0.84, "placebo moons", color="#5a6579", fontsize=13.0, fontweight="bold"); ax.text(-8.6, 0.755, "N(0, 1)", color=INK2, fontsize=11.9, style="italic")
    ax.xaxis.set_minor_locator(AutoMinorLocator(2)); ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    letter(ax, "e", dx=-0.28, dy=1.03)
    ax = fig.add_axes(R["f"])
    fb = rd(FD, "fig5a_midnight_vs_noon_taxon"); fb = fb[fb.stable]
    for gname, off, col in (("night-up", -0.2, BLUE), ("no-diel-signal", 0.2, "#9aa6bb")):
        data = [fb[(fb.guild == gname) & (fb.stratum_index == k)].midnight_vs_noon_ratio.values for k in range(4)]
        ax.boxplot(data, positions=np.arange(4) + off, widths=0.34, patch_artist=True, showfliers=False, whis=(10, 90), manage_ticks=False,
                   medianprops=dict(color=INK, lw=2.40), whiskerprops=dict(color=col, lw=1.68), capprops=dict(color=col, lw=1.68), boxprops=dict(facecolor=col, alpha=0.5, edgecolor=col, lw=1.68))
        for k, v in enumerate(data):
            ax.text(k + off, 0.062, f"{len(v)}", fontsize=10.9, ha="center", color=INK2)
    refline(ax, 1, "y"); logaxis(ax, "y", (0.25, 1, 4, 16, 64, 256), base=2); ax.set_ylim(0.05, 400); ax.set_xlim(-0.6, 3.6)
    ax.set_xticks(range(4)); ax.set_xticklabels(["< −18", "−18\n−12", "−12\n−6", "≥ −6"], fontsize=12.4); ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_xlabel("Midnight sun elevation (°)", fontsize=LS - 0.5); ax.set_ylabel("Midnight:noon ratio", fontsize=LS)
    ax.text(0.04, 0.96, "exploratory", fontsize=12.4, fontweight="bold", color=INK2, transform=ax.transAxes, va="top")
    ax.text(0.04, 0.86, "night-up", color="#07227a", fontsize=12.4, fontweight="bold", transform=ax.transAxes, va="top"); ax.text(0.04, 0.77, "no diel signal", color=INK2, fontsize=12.4, fontweight="bold", transform=ax.transAxes, va="top")
    letter(ax, "f", dx=-0.28, dy=1.03)
    save(fig, "Figure6_validation_and_stability")


FIGS = {3: fig3, 4: fig4, 5: fig5, 6: fig6}
if __name__ == "__main__":
    for k in ONLY:
        if k in FIGS:
            FIGS[k]()
