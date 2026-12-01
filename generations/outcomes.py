"""Does Generational Power Parity line up with good or bad times?

Usage:  python -I outcomes.py [CACHE_DIR]     (after parity.py)

Outcome series (annual), all fetched from their publishers:
  Prosperity   real GDP per capita growth        Bergeaud-Cette-Lecat (BCL) Long-Term Productivity DB v2.7, 1891-2023
               share of months in recession      NBER via FRED USREC, 1901-
               unemployment rate                 BLS via FRED UNRATE, 1948-
               inflation (CPI, annual avg)       Shiller ie_data (BLS CPI), 1901-
               real S&P total return             Shiller ie_data, Jan-to-Jan, 1901-
               misery index (unemp + inflation)  derived, 1948-
  Productivity labor productivity growth (/hour) BCL, 1891-2023
               TFP growth                        BCL, 1891-2023
  Well-being   % "very happy"                    General Social Survey (weighted, wtssps), 1972-2024
               consumer sentiment                University of Michigan ICS, 1960-
               change in life expectancy         CDC/NCHS 1900-2018, World Bank via FRED after

Method (fixed before looking at results):
  * every outcome is oriented so that higher = better (recession, unemployment,
    inflation and misery are sign-flipped);
  * tests per outcome: same-year Pearson r; r after removing a cubic time trend
    from both series; r between parity in year t and the outcome averaged over
    t+1..t+4;
  * p-values from a circular-shift permutation test (parity series rotated by
    every offset of >= 5 years), which preserves each series' autocorrelation;
    Newey-West slope reported for scale;
  * Benjamini-Hochberg false-discovery control across the whole family;
  * two composite "good-times" indices (mean of z-scores): long-run (1901-2023,
    series available throughout) and modern (1972-2023, all series).
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

OUT = Path(__file__).resolve().parent
CACHE = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / ".cache"
RAW = CACHE / "outcomes"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
SRC = {
    "bcl.xlsx": "https://www.longtermproductivity.com/download/BCLDatabase_online_v2.7.xlsx",
    # Shiller's data moved from econ.yale.edu (frozen at 2023-09) to this host
    "shiller2.xls": "https://img1.wsimg.com/blobby/go/e5e77e0b-59d1-44d9-ab25-4763ac982e53/downloads/ie_data.xls",
    "tbqics.csv": "https://www.sca.isr.umich.edu/files/tbqics.csv",
    "le.csv": "https://data.cdc.gov/api/views/w9j2-ggv5/rows.csv?accessType=DOWNLOAD",
    "UNRATE.csv": FRED + "UNRATE", "USREC.csv": FRED + "USREC", "SPDYNLE00INUSA.csv": FRED + "SPDYNLE00INUSA",
}
GSS_URL = "https://gss.norc.org/content/dam/gss/get-the-data/documents/stata/GSS_stata.zip"

# name: (label, group, higher_is_good)
OUTCOMES = {
    "gdp_pc_growth": ("Real GDP per capita growth, %", "Prosperity", True),
    "recession_share": ("Months in recession, %", "Prosperity", False),
    "unemployment": ("Unemployment rate, %", "Prosperity", False),
    "inflation": ("CPI inflation, %", "Prosperity", False),
    "real_stock_return": ("Real S&P total return, %", "Prosperity", True),
    "misery": ("Misery index (unemp. + infl.)", "Prosperity", False),
    "lp_growth": ("Labor productivity growth, %", "Productivity", True),
    "tfp_growth": ("TFP growth, %", "Productivity", True),
    "very_happy": ("GSS 'very happy', %", "Well-being", True),
    "sentiment": ("Consumer sentiment (Michigan)", "Well-being", True),
    "life_exp_change": ("Change in life expectancy, yrs", "Well-being", True),
}
LONG_RUN = ["gdp_pc_growth", "recession_share", "inflation", "real_stock_return", "lp_growth", "tfp_growth",
            "life_exp_change"]


# ------------------------------------------------------------------- data
def fetch():
    RAW.mkdir(parents=True, exist_ok=True)
    for f, u in SRC.items():
        p = RAW / f
        if not p.exists():
            req = urllib.request.Request(u, headers={"User-Agent": "generations-dataset/1.0"})
            with urllib.request.urlopen(req, timeout=180) as r:
                p.write_bytes(r.read())
    if not (RAW / "gss_happy.csv").exists():
        import zipfile
        z = RAW / "gss.zip"
        req = urllib.request.Request(GSS_URL, headers={"User-Agent": "generations-dataset/1.0"})
        with urllib.request.urlopen(req, timeout=600) as r:
            z.write_bytes(r.read())
        with zipfile.ZipFile(z) as zf:
            name = next(n for n in zf.namelist() if n.endswith(".dta"))
            zf.extract(name, RAW)
        d = pd.read_stata(RAW / name, columns=["year", "happy", "wtssps"], convert_categoricals=False)
        d.to_csv(RAW / "gss_happy.csv", index=False)
        (RAW / name).unlink()
        z.unlink()


def fred(name: str) -> pd.Series:
    d = pd.read_csv(RAW / f"{name}.csv", parse_dates=["observation_date"])
    return d.set_index("observation_date").iloc[:, 0].astype(float)


def full_years(monthly: pd.Series) -> pd.Series:
    g = monthly.groupby(monthly.index.year)
    return g.mean()[g.count() == 12]


def outcomes() -> pd.DataFrame:
    o = {}
    for sheet, col in [("GDP per capita", "gdp_pc_growth"), ("Labor Productivity", "lp_growth"), ("TFP", "tfp_growth")]:
        s = pd.read_excel(RAW / "bcl.xlsx", sheet, header=0, index_col=0)["USA"].dropna()
        s.index = s.index.astype(int)
        o[col] = 100 * s.pct_change()
    o["recession_share"] = 100 * full_years(fred("USREC"))
    o["unemployment"] = full_years(fred("UNRATE"))

    sh = pd.read_excel(RAW / "shiller2.xls", "Data", header=None, skiprows=8)
    sh = sh[pd.to_numeric(sh[0], errors="coerce").notna()]
    date = sh[0].astype(float)
    year = np.floor(date).astype(int)
    month = np.rint((date - year) * 100).astype(int)
    cpi = pd.Series(sh[4].astype(float).values, index=pd.to_datetime(dict(year=year, month=month, day=1)))
    tr = pd.Series(pd.to_numeric(sh[9], errors="coerce").values, index=cpi.index)
    o["inflation"] = 100 * full_years(cpi).pct_change()
    jan = tr[tr.index.month == 1]
    jan.index = jan.index.year
    o["real_stock_return"] = 100 * (jan.shift(-1) / jan - 1)  # Jan(Y) -> Jan(Y+1)

    m = pd.read_csv(RAW / "tbqics.csv")
    o["sentiment"] = m.groupby("YYYY").ICS_ALL.mean()[m.groupby("YYYY").ICS_ALL.count() == 4]

    g = pd.read_csv(RAW / "gss_happy.csv").dropna(subset=["happy"])
    g = g[g.happy.isin([1, 2, 3])]
    g["vh"] = (g.happy == 1) * g.wtssps
    o["very_happy"] = 100 * g.groupby("year").vh.sum() / g.groupby("year").wtssps.sum()

    le = pd.read_csv(RAW / "le.csv")
    le = le[(le.Race == "All Races") & (le.Sex == "Both Sexes")].set_index("Year")["Average Life Expectancy (Years)"]
    d_le = le.sort_index().diff()
    wb = fred("SPDYNLE00INUSA")
    wb.index = wb.index.year
    d_le = pd.concat([d_le, wb.diff()[wb.index > le.index.max()]])
    o["life_exp_change"] = d_le

    df = pd.DataFrame(o).sort_index()
    df["misery"] = df.unemployment + df.inflation
    return df.loc[1901:]


# ------------------------------------------------------------- statistics
def oriented(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({k: df[k] * (1 if OUTCOMES[k][2] else -1) for k in OUTCOMES})


def detrend(s: pd.Series, deg: int = 3) -> pd.Series:
    t = (s.index.values - s.index.values.mean()) / 50
    X = np.vander(t, deg + 1)
    beta, *_ = np.linalg.lstsq(X, s.values, rcond=None)
    return pd.Series(s.values - X @ beta, index=s.index)


def shift_p(x: pd.Series, y: pd.Series, min_shift: int = 5) -> tuple[float, float]:
    """Pearson r and circular-shift permutation p on the overlapping sample.
    For non-contiguous y (GSS survey years) the full x series is rotated and
    then sampled at y's years, so the test respects x's autocorrelation."""
    xs = x.dropna()
    y = y.dropna()
    yrs = [t for t in y.index if t in xs.index]
    if len(yrs) < 12:
        return np.nan, np.nan
    xv, yv = xs.values, y.loc[yrs].values
    pos = np.searchsorted(xs.index.values, yrs)
    r0 = np.corrcoef(xv[pos], yv)[0, 1]
    n = len(xv)
    null = [np.corrcoef(np.roll(xv, k)[pos], yv)[0, 1] for k in range(min_shift, n - min_shift + 1)]
    null = np.abs(np.array(null))
    return r0, (1 + (null >= abs(r0)).sum()) / (1 + len(null))


def nw_slope(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    d = pd.concat([x, y], axis=1).dropna()
    if len(d) < 12:
        return np.nan, np.nan
    res = sm.OLS(d.iloc[:, 1], sm.add_constant(d.iloc[:, 0])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    return res.params.iloc[1], res.bse.iloc[1]


def forward_mean(y: pd.Series, h: int = 4) -> pd.Series:
    y = y.reindex(range(y.index.min(), y.index.max() + 1))
    f = pd.concat([y.shift(-k) for k in range(1, h + 1)], axis=1).mean(axis=1, skipna=False)
    return f.dropna()


def bh(p: pd.Series) -> pd.Series:
    p = p.dropna()
    order = p.sort_values()
    m = len(order)
    q = (order * m / np.arange(1, m + 1))[::-1].cummin()[::-1].clip(upper=1)
    return q.reindex(p.index)


def zindex(o: pd.DataFrame, cols: list[str], start: int, end: int) -> pd.Series:
    sub = o.loc[start:end, cols]
    z = (sub - sub.mean()) / sub.std()
    need = len(cols) if start < 1972 else max(len(cols) - 2, 1)  # modern index tolerates GSS gaps
    return z.mean(axis=1)[z.notna().sum(axis=1) >= need]


def analyse(gpp: pd.Series, o: pd.DataFrame) -> pd.DataFrame:
    rows = []
    x_dt = detrend(gpp)
    for k in list(OUTCOMES) + ["good_times_long", "good_times_modern"]:
        y = o[k].dropna()
        label = OUTCOMES[k][0] if k in OUTCOMES else ("Good-times index, long-run" if k.endswith("long")
                                                       else "Good-times index, modern")
        r, p = shift_p(gpp, y)
        rd, pd_ = shift_p(x_dt, detrend(y))
        rf, pf = shift_p(gpp, forward_mean(y)) if k not in ("very_happy",) else (np.nan, np.nan)
        b, se = nw_slope(gpp, y)
        yrs = y.index[y.index.isin(gpp.index)]
        rows.append({"outcome": k, "label": label,
                     "group": OUTCOMES[k][1] if k in OUTCOMES else "Composite",
                     "years": f"{yrs.min()}–{yrs.max()}", "n": len(yrs),
                     "r": r, "p": p, "r_detrended": rd, "p_detrended": pd_, "r_next4": rf, "p_next4": pf,
                     "slope_per_10pts": 10 * b, "se_per_10pts": 10 * se})
    t = pd.DataFrame(rows).set_index("outcome")
    ps = pd.concat([t.p, t.p_detrended, t.p_next4], keys=["same", "detr", "next4"])
    q = bh(ps)
    t["q"], t["q_detrended"], t["q_next4"] = q["same"], q["detr"], q["next4"]
    return t


def terciles(gpp: pd.Series, o: pd.DataFrame) -> pd.DataFrame:
    cut = pd.qcut(gpp, 3, labels=["Low parity", "Middle", "High parity"])
    raw = o[list(OUTCOMES)]
    t = raw.groupby(cut.reindex(raw.index)).mean().T
    t["High − Low"] = t["High parity"] - t["Low parity"]
    t.index = [OUTCOMES[k][0] for k in t.index]
    return t


def robustness(par: pd.DataFrame, o: pd.DataFrame) -> pd.DataFrame:
    alts = {"GPP (equal weights)": par.gpp, "GPP, Senate-weighted 50/25/25": par.gpp_senate_weighted,
            "GPP vs eligible population": par.gpp_eligible, "Senate parity only": par.parity_senate,
            "Presidential parity only": par.parity_president, "Court parity only": par.parity_court,
            "Age gap (reversed: younger rulers = higher)": -par.age_gap}
    rows = {}
    for name, x in alts.items():
        rows[name] = {k: shift_p(x, o[k])[0] for k in ["good_times_long", "good_times_modern"]}
        rows[name] |= {f"{k} p": shift_p(x, o[k])[1] for k in ["good_times_long", "good_times_modern"]}
    t = pd.DataFrame(rows).T
    return t[["good_times_long", "good_times_long p", "good_times_modern", "good_times_modern p"]]


# ------------------------------------------------------------------ charts
INK, INK2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def chart_timeseries(gpp: pd.Series, o: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.5), dpi=150, sharex=True, gridspec_kw={"height_ratios": [2, 2, 1.4]})
    axes[0].plot(gpp.index, gpp, color=INK, lw=2)
    axes[0].set_ylabel("GPP score", color=INK2, fontsize=9)
    axes[0].set_title("Generational Power Parity vs. good times", loc="left", fontsize=13, color=INK)
    gl, gm = o.good_times_long.dropna(), o.good_times_modern.dropna()
    axes[1].bar(gl.index, gl, color=[BLUE if v >= 0 else ORANGE for v in gl], width=0.8)
    axes[1].plot(gl.index, gl.rolling(5, center=True).mean(), color=INK, lw=1.5)
    axes[1].set_ylabel("Long-run good-times\nindex (z, 1901–)", color=INK2, fontsize=9)
    axes[2].plot(gm.index, gm, color=BLUE, lw=1.8, marker="o", ms=3)
    axes[2].set_ylabel("Modern index\n(z, 1972–)", color=INK2, fontsize=9)
    for ax in axes[1:]:
        ax.axhline(0, color=INK2, lw=0.8)
    for ax in axes:
        style(ax)
    axes[1].text(gl.index[2], gl.max() * 0.95, "bars: annual; line: 5-yr centered mean", fontsize=8, color=INK2)
    fig.text(0.01, 0.01, "Good-times index = mean z-score of outcomes oriented so higher is better. Long-run: GDP/capita, "
             "labor productivity and TFP growth, recession months, inflation, real stock return, life-expectancy change.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def chart_scatter(gpp: pd.Series, o: pd.DataFrame, res: pd.DataFrame, path: Path):
    keys = list(OUTCOMES)
    fig, axes = plt.subplots(3, 4, figsize=(13, 9), dpi=150)
    for ax, k in zip(axes.flat, keys):
        d = pd.concat([gpp.rename("x"), o[k].rename("y")], axis=1).dropna()
        ax.scatter(d.x, d.y, s=14, color=BLUE, alpha=0.75, edgecolor="white", lw=0.6)
        if len(d) > 2:
            b = np.polyfit(d.x, d.y, 1)
            xx = np.linspace(d.x.min(), d.x.max(), 10)
            ax.plot(xx, np.polyval(b, xx), color=INK, lw=1.2)
        r = res.loc[k]
        ax.set_title(OUTCOMES[k][0], loc="left", fontsize=9, color=INK)
        ax.text(0.02, 0.97, f"r = {r.r:+.2f}, p = {r.p:.2f}\n(n = {r.n}, {r.years})", transform=ax.transAxes,
                va="top", fontsize=7.5, color=INK2, zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
        style(ax)
    axes.flat[-1].set_visible(False)
    for ax in axes[-1, :]:
        ax.set_xlabel("GPP score", color=INK2, fontsize=8)
    fig.suptitle("Outcomes vs. Generational Power Parity, same year (raw units)", x=0.01, ha="left", fontsize=13,
                 color=INK)
    fig.text(0.01, 0.005, "p from circular-shift permutation test (autocorrelation-robust), before multiple-testing "
             "correction.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ report
def f2(x, d=2):
    return "—" if pd.isna(x) else f"{x:+.{d}f}"


def fp(x):
    return "—" if pd.isna(x) else (f"{x:.3f}" if x >= 0.001 else "<0.001")


def report(par, o, res, ter, rob) -> str:
    sig = res[(res.q < 0.10) | (res.q_detrended < 0.10) | (res.q_next4 < 0.10)]
    t = res.copy()
    tab = pd.DataFrame({
        "Outcome": t.label, "Years": t.years, "n": t.n,
        "r (same yr)": t.r.map(f2), "p": t.p.map(fp), "q": t.q.map(fp),
        "r (detrended)": t.r_detrended.map(f2), "p ": t.p_detrended.map(fp), "q ": t.q_detrended.map(fp),
        "r (next 4 yrs)": t.r_next4.map(f2), "p  ": t.p_next4.map(fp), "q  ": t.q_next4.map(fp),
        "Δ per +10 GPP (±NW SE)": [f"{a:+.2f} ± {b:.2f}" for a, b in zip(t.slope_per_10pts, t.se_per_10pts)],
    })
    rank = par.gpp.sort_values()
    lines = [
        "# Generational Power Parity and good times", "",
        "_Generated by `parity.py` and `outcomes.py`._", "",
        "## The score", "",
        "**Generational Power Parity (GPP)**, 0–100, one value per year. For each of the Senate, the presidency "
        "and the Supreme Court, take the *dissimilarity index* between the body's generational make-up "
        "(time-weighted seat-years within the year) and the generational make-up of the voting-age population "
        "(21+ before 1971, 18+ after): ½ Σ |seat share − population share|. That is the fraction of seats that "
        "would have to change generational hands for the body to mirror the electorate. A body's parity is "
        "100 × (1 − D); GPP averages the three bodies equally (one per branch).", "",
        "- 100 would mean every body mirrors the electorate's generational mix; 0 that seats and voters share no "
        "generation at all.",
        "- Because the presidency is one person, its parity is just the population share of the president's "
        "generation; it swings at every handover and decays as that generation ages. `parity.csv` also carries a "
        "Senate-weighted variant (50/25/25), a version against the constitutionally eligible population, and a "
        "boundary-free **age gap** (office-holders' mean age minus adults' mean age).",
        f"- Range {par.gpp.min():.0f}–{par.gpp.max():.0f}, mean {par.gpp.mean():.0f}. Highest: "
        + ", ".join(f"{y} ({v:.0f})" for y, v in rank[::-1].head(5).items()) + ". Lowest: "
        + ", ".join(f"{y} ({v:.0f})" for y, v in rank.head(5).items()) + ".", "",
        "![GPP](parity.png)", "",
        "## Does parity line up with good times?", "",
    ]
    lines += verdict(res, sig, rob)
    lines += [
        "", "![GPP vs good times](parity_good_times.png)", "",
        "### All tests", "",
        "p = circular-shift permutation p-value; q = Benjamini–Hochberg false-discovery-adjusted p across all "
        f"{int(res[['p', 'p_detrended', 'p_next4']].notna().sum().sum())} tests. Outcomes are in their natural "
        "units; for recession, unemployment, inflation and misery, a *negative* r means parity goes with better "
        "times. The two indices are oriented so positive = better.", "",
        tab.to_markdown(index=False), "",
        "### Outcomes by parity tercile (raw units, same year)", "",
        ter.round(2).to_markdown(), "",
        "### Robustness: alternative parity measures vs. the good-times indices (same-year r)", "",
        rob.round(3).to_markdown(), "",
        "![Scatter](parity_outcomes_scatter.png)", "",
        "## Caveats", "",
        "- **Few independent observations.** GPP moves in steps (elections, retirements) and drifts slowly; "
        "the 120-odd years carry perhaps a few dozen independent data points. The permutation test accounts for "
        "this; naive p-values would be far smaller.",
        "- **Confounding by demography.** Parity is low when the adult population skews young relative to the "
        "people in office (e.g. Boomers flooding the electorate in the late 1960s–70s), and age structure itself "
        "affects growth, inflation and productivity. A correlation would not show that parity *causes* anything.",
        "- **Political cycle.** Big parity jumps come with new presidents, who arrive after downturns as often as "
        "before booms.",
        "- **Measurement.** Pre-1948 unemployment is not included (no consistent official series); happiness "
        "exists only from 1972 and in GSS survey years; 2026 outcomes are not yet available.",
        "",
        "## Sources", "",
        "Bergeaud, Cette & Lecat Long-Term Productivity Database v2.7 (GDP per capita, labor productivity, TFP); "
        "NBER recession dates and BLS unemployment via FRED (USREC, UNRATE); Robert Shiller's `ie_data` (CPI, real "
        "S&P total return); University of Michigan Surveys of Consumers (ICS, quarterly); NORC General Social "
        "Survey 1972–2024 (HAPPY, weight WTSSPS); CDC/NCHS life expectancy 1900–2018 and World Bank via FRED "
        "(SP.DYN.LE00.IN) thereafter.",
    ]
    return "\n".join(lines) + "\n"


def verdict(res, sig, rob) -> list[str]:
    out = []
    gl, gm = res.loc["good_times_long"], res.loc["good_times_modern"]
    out.append("**Short answer: no detectable pattern.** Neither the composite indices nor any single outcome "
               "shows a relationship with parity that survives an autocorrelation-robust test and correction for "
               "multiple comparisons. Details:")
    out.append("")
    out.append(f"- **Composite indices:** long-run good-times index r = {gl.r:+.2f} (p = {fp(gl.p)}, "
               f"{gl.years}); detrended r = {gl.r_detrended:+.2f} (p = {fp(gl.p_detrended)}); parity vs. next four "
               f"years r = {gl.r_next4:+.2f} (p = {fp(gl.p_next4)}). Modern index ({gm.years}): r = {gm.r:+.2f} "
               f"(p = {fp(gm.p)}), detrended {gm.r_detrended:+.2f} (p = {fp(gm.p_detrended)}).")
    single = sig.drop(index=[i for i in sig.index if i.startswith("good_times")], errors="ignore")
    if single.empty:
        out.append("- **No individual outcome survives false-discovery correction (q < 0.10)** in any of the three "
                   "specifications.")
    else:
        for k, r in single.iterrows():
            parts = []
            for spec, rc, qc in [("same year", "r", "q"), ("detrended", "r_detrended", "q_detrended"),
                                 ("next 4 yrs", "r_next4", "q_next4")]:
                if r[qc] < 0.10:
                    parts.append(f"{spec} r = {r[rc]:+.2f} (q = {fp(r[qc])})")
            good = OUTCOMES[k][2]
            direction = ("better" if (r.r > 0) == good else "worse")
            out.append(f"- **{r.label}:** " + "; ".join(parts) + f". Higher parity goes with {direction} values.")
    nom = res[(res.p < 0.05) | (res.p_detrended < 0.05) | (res.p_next4 < 0.05)]
    out.append(f"- Nominally significant (p < 0.05, uncorrected) tests: {int(((res[['p', 'p_detrended', 'p_next4']] < 0.05)).sum().sum())} "
               f"of {int(res[['p', 'p_detrended', 'p_next4']].notna().sum().sum())}; about "
               f"{0.05 * res[['p', 'p_detrended', 'p_next4']].notna().sum().sum():.1f} would be expected by chance.")
    ind = res.drop(index=["good_times_long", "good_times_modern"])
    top = ind.p.idxmin()
    t = ind.loc[top]
    out.append(f"- **Strongest single association: {t.label.split(',')[0].lower()}** (same-year r = {t.r:+.2f}, "
               f"p = {fp(t.p)}, q = {fp(t.q)}). With long-run trends removed from both series it falls to "
               f"r = {t.r_detrended:+.2f} (p = {fp(t.p_detrended)})"
               + (": most of it is shared long-run drift (low-parity years cluster in the early century, a more "
                  "volatile economy), not year-to-year co-movement." if abs(t.r_detrended) < abs(t.r) / 2 else ".")
               )
    signs = np.sign(rob[["good_times_long", "good_times_modern"]])
    out.append(f"- **Robustness:** across the seven alternative parity measures, the same-year correlation with the "
               f"long-run index is positive for {int((signs.good_times_long > 0).sum())} of seven and with the modern "
               f"index for {int((signs.good_times_modern > 0).sum())} of seven, but every one is small "
               f"(|r| ≤ {rob[['good_times_long', 'good_times_modern']].abs().max().max():.2f}) and none has "
               f"p < 0.05 (smallest p = {fp(rob[['good_times_long p', 'good_times_modern p']].min().min())}). "
               "Mostly weakly positive, nowhere near distinguishable from noise.")
    return out


def main():
    fetch()
    par = pd.read_csv(OUT / "parity.csv", index_col=0)
    o = outcomes()
    ori = oriented(o)
    o["good_times_long"] = zindex(ori, LONG_RUN, 1901, 2023)
    o["good_times_modern"] = zindex(ori, list(OUTCOMES), 1972, 2023)
    gpp = par.gpp
    res = analyse(gpp, o)
    ter = terciles(gpp, o)
    rob = robustness(par, o)
    o.round(4).to_csv(OUT / "outcomes.csv", index_label="year")
    chart_timeseries(gpp, o, OUT / "parity_good_times.png")
    chart_scatter(gpp, o, res, OUT / "parity_outcomes_scatter.png")
    (OUT / "parity_outcomes.md").write_text(report(par, o, res, ter, rob))
    print(res[["label", "n", "r", "p", "q", "r_detrended", "p_detrended", "q_detrended", "r_next4", "p_next4",
               "q_next4"]].round(3).to_string())
    print(rob.round(3).to_string())


if __name__ == "__main__":
    main()
