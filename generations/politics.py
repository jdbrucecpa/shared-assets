"""Generational Power Parity vs. approval of, and trust in, the political system.

Usage:  python -I politics.py [CACHE_DIR]      (after parity.py and outcomes.py)

Series:
  Presidential approval   Gallup, compiled by the American Presidency Project (UCSB), 1941-
  Congressional approval  Gallup "Congress and the Public", 1974-
  Trust in government     Pew Research Center compilation (Pew, ANES, Gallup, ABC/WaPo,
                          CBS/NYT, CNN), "trust the government in Washington ... always /
                          most of the time", 1958-2025
  Confidence in the       General Social Survey CONFED (executive branch), CONLEGIS
  three branches          (Congress), CONJUDGE (Supreme Court): % "a great deal",
                          weighted (WTSSPS), 1973-2024

Each body's approval is matched to that body's own parity score (presidential parity
for the presidency, Senate parity for Congress, Court parity for the Court); trust in
government and a composite are matched to overall GPP.

Approval of everything political has fallen since the 1960s, when parity also peaked,
so raw correlations are expected to be positive by coincidence of trends. The tests
that carry information are therefore (pre-specified):
  * year-over-year changes (first differences between consecutive observations),
  * cubic-detrended levels,
  * levels controlling for the misery index and a cubic trend (Newey-West SEs),
  * for the presidency, a between-presidency comparison: within one presidency,
    parity falls almost linearly as the president's generation ages, which cannot be
    separated from the usual post-honeymoon slide in approval.
p-values: circular-shift permutation (annual series) or label permutation (presidencies),
Benjamini-Hochberg across the family.
"""
from __future__ import annotations

import io
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
import build  # noqa: E402
import outcomes as oc  # noqa: E402
import representation as rep  # noqa: E402

CACHE = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / ".cache"
build.CACHE = rep.CACHE = CACHE
rep.CEN = CACHE / "census"
oc.RAW = CACHE / "outcomes"
RAW = CACHE / "approval"
UA = {"User-Agent": "Mozilla/5.0 (generations-dataset)"}
UCSB = "https://www.presidency.ucsb.edu/statistics/data/"
# UCSB page slug -> (name in presidents.csv, presidency start used to split Trump's terms)
SLUGS = {
    "franklin-d-roosevelt-public-approval": "Franklin Delano Roosevelt",
    "harry-s-truman-public-approval": "Harry S. Truman",
    "dwight-d-eisenhower-public-approval": "Dwight David Eisenhower",
    "john-f-kennedy-public-approval": "John Fitzgerald Kennedy",
    "lyndon-b-johnson-public-approval": "Lyndon Baines Johnson",
    "richard-m-nixon-public-approval": "Richard Milhous Nixon",
    "gerald-r-ford-public-approval": "Gerald Rudolph Ford, Jr.",
    "jimmy-carter-public-approval": "James Earl Carter",
    "ronald-reagan-public-approval": "Ronald Wilson Reagan",
    "george-bush-public-approval": "George Herbert Walker Bush",
    "william-j-clinton-public-approval": "William Jefferson Clinton",
    "george-w-bush-public-approval": "George Walker Bush",
    "barack-obama-public-approval": "Barack Hussein Obama",
    "donald-j-trump-public-approval": "Donald J. Trump",
    "donald-j-trump-2nd-term-public-approval": "Donald J. Trump",
    "joseph-r-biden-public-approval": "Joseph Robinette Biden, Jr.",
}
GSS_URL = oc.GSS_URL
GSS_COLS = ["year", "happy", "confed", "conlegis", "conjudge", "wtssps"]


# ------------------------------------------------------------------- data
def get(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180) as r:
            path.write_bytes(r.read())
    return path


def gss() -> pd.DataFrame:
    p = RAW / "gss_confidence.csv"
    if not p.exists():
        z = get(GSS_URL, RAW / "gss.zip")
        with zipfile.ZipFile(z) as zf:
            name = next(n for n in zf.namelist() if n.endswith(".dta"))
            zf.extract(name, RAW)
        d = pd.read_stata(RAW / name, columns=GSS_COLS, convert_categoricals=False)
        d.to_csv(p, index=False)
        (RAW / name).unlink()
        z.unlink()
    return pd.read_csv(p)


def presidential_polls() -> pd.DataFrame:
    rows = []
    for slug, name in SLUGS.items():
        t = pd.read_html(io.StringIO(get(UCSB + slug, RAW / f"{slug}.html").read_text(encoding="utf-8")))[0]
        t = t.rename(columns=lambda c: str(c).strip())
        app = next(c for c in t.columns if c.lower().startswith("approv"))
        t = pd.DataFrame({"end": pd.to_datetime(t["End Date"], errors="coerce"),
                          "approve": pd.to_numeric(t[app], errors="coerce")}).dropna()
        t["president"] = name
        t["presidency"] = name + (" (2nd)" if "2nd-term" in slug else "")
        rows.append(t)
    return pd.concat(rows, ignore_index=True).sort_values("end")


def congress_approval() -> pd.Series:
    html = get("https://news.gallup.com/poll/1600/congress-public.aspx", RAW / "gallup_congress.html")
    t = pd.read_html(io.StringIO(html.read_text(encoding="utf-8")))[0]
    t.columns = ["date", "approve"]
    t["date"] = pd.to_datetime(t.date.str.strip(), format="%b %d %Y", errors="coerce")
    t = t.dropna()
    return t.groupby(t.date.dt.year).approve.mean()


def trust_in_government() -> pd.Series:
    p = get("https://www.pewresearch.org/wp-json/prc-chart-builder/v1/charts/179046/data.csv", RAW / "pew_trust.csv")
    rows = []
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        m = re.match(r"^(\d{1,2}/\d{1,2}/\d{4}),([^,]*),(\d+(?:\.\d+)?)", line)
        if m:
            rows.append((pd.to_datetime(m[1], format="%m/%d/%Y"), float(m[3])))
    d = pd.DataFrame(rows, columns=["date", "trust"])
    return d.groupby(d.date.dt.year).trust.mean()


def gss_confidence() -> pd.DataFrame:
    g = gss()
    out = {}
    for col, name in [("confed", "conf_executive"), ("conlegis", "conf_congress"), ("conjudge", "conf_court")]:
        d = g[g[col].isin([1, 2, 3])]
        out[name] = 100 * ((d[col] == 1) * d.wtssps).groupby(d.year).sum() / d.wtssps.groupby(d.year).sum()
    return pd.DataFrame(out)


# ------------------------------------------------------------ statistics
def diff_test(x: pd.Series, y: pd.Series, min_shift: int = 5) -> tuple[float, float, int]:
    """r between changes in x and y across consecutive observations of y, with a
    circular-shift permutation p (x rotated, then differenced at y's years)."""
    xs, y = x.dropna(), y.dropna()
    yrs = [t for t in y.index if t in xs.index]
    if len(yrs) < 12:
        return np.nan, np.nan, 0
    pos = np.searchsorted(xs.index.values, yrs)
    dy = np.diff(y.loc[yrs].values)

    def r_for(xv):
        return np.corrcoef(np.diff(xv[pos]), dy)[0, 1]
    r0 = r_for(xs.values)
    n = len(xs)
    null = np.abs([r_for(np.roll(xs.values, k)) for k in range(min_shift, n - min_shift + 1)])
    return r0, (1 + (null >= abs(r0)).sum()) / (1 + len(null)), len(dy)


def controlled(x: pd.Series, y: pd.Series, misery: pd.Series, deg: int = 3, drop=(), min_shift: int = 5
               ) -> tuple[float, float, float]:
    """Coefficient on parity (per +10 points) in y ~ parity + misery + poly(trend, deg).
    Returns (coef, HAC p, circular-shift permutation p); the permutation p is used for
    inference because HAC errors are unreliable at n = 30-50."""
    xs = x.dropna()
    d = pd.concat([y.rename("y"), misery.rename("m")], axis=1).dropna()
    d = d[d.index.isin(xs.index) & ~d.index.isin(drop)]
    if len(d) < 15:
        return np.nan, np.nan, np.nan
    pos = np.searchsorted(xs.index.values, d.index.values)
    t = (d.index.values - d.index.values.mean()) / 50
    base = pd.DataFrame({"m": d.m.values, **{f"t{k}": t ** k for k in range(1, deg + 1)}}, index=d.index)

    def fit(xv, hac=False):
        X = sm.add_constant(base.assign(x=xv[pos]))
        return sm.OLS(d.y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 3}) if hac else sm.OLS(d.y, X).fit()
    res = fit(xs.values, hac=True)
    b0 = res.params["x"]
    n = len(xs)
    null = np.abs([fit(np.roll(xs.values, k)).params["x"] for k in range(min_shift, n - min_shift + 1)])
    return 10 * b0, res.pvalues["x"], (1 + (null >= abs(b0)).sum()) / (1 + len(null))


def annual_tests(par: pd.DataFrame, y_all: pd.DataFrame, misery: pd.Series) -> pd.DataFrame:
    spec = [
        ("pres_approval", "Presidential approval (Gallup)", "parity_president", "Presidential parity"),
        ("pres_approval", "Presidential approval (Gallup)", "gpp", "GPP"),
        ("congress_approval", "Congressional approval (Gallup)", "parity_senate", "Senate parity"),
        ("congress_approval", "Congressional approval (Gallup)", "gpp", "GPP"),
        ("trust", "Trust in government (Pew compilation)", "gpp", "GPP"),
        ("conf_executive", "Confidence in executive branch (GSS)", "parity_president", "Presidential parity"),
        ("conf_congress", "Confidence in Congress (GSS)", "parity_senate", "Senate parity"),
        ("conf_court", "Confidence in Supreme Court (GSS)", "parity_court", "Court parity"),
        ("politics_index", "Political-approval index (composite)", "gpp", "GPP"),
    ]
    rows = []
    for ycol, ylab, xcol, xlab in spec:
        y, x = y_all[ycol].dropna(), par[xcol]
        yrs = y.index[y.index.isin(x.dropna().index)]
        r, p = oc.shift_p(x, y)
        rdt, pdt = oc.shift_p(oc.detrend(x), oc.detrend(y))
        rd, pdiff, nd = diff_test(x, y)
        b, phac, pc = controlled(x, y, misery)
        rows.append({"series": ylab, "parity": xlab, "years": f"{yrs.min()}–{yrs.max()}", "n": len(yrs),
                     "r": r, "p": p, "r_detrended": rdt, "p_detrended": pdt, "r_changes": rd, "p_changes": pdiff,
                     "n_changes": nd, "b_controlled": b, "p_controlled": pc, "p_controlled_hac": phac,
                     "_x": xcol, "_y": ycol})
    t = pd.DataFrame(rows)
    # the raw-level test is shown for reference but excluded from the inference family
    fam = pd.concat([t.p_detrended, t.p_changes, t.p_controlled], keys=["dt", "ch", "ct"])
    q = oc.bh(fam)
    t["q_detrended"], t["q_changes"], t["q_controlled"] = q["dt"].values, q["ch"].values, q["ct"].values
    return t


def robustness(t: pd.DataFrame, par: pd.DataFrame, y: pd.DataFrame, misery: pd.Series) -> pd.DataFrame:
    """Re-run every pairing with a nominal p < 0.05 in any inferential test under alternative choices."""
    rows = []
    flagged = t[(t.p_detrended < 0.05) | (t.p_changes < 0.05) | (t.p_controlled < 0.05)]
    for _, r in flagged.iterrows():
        x, yy = par[r._x], y[r._y].dropna()
        checks = {"As specified (cubic trend)": dict()}
        checks |= {f"Trend degree {k}": dict(deg=k) for k in (0, 1, 2, 4)}
        checks["Drop 2001–2002 (9/11 rally)"] = dict(drop=(2001, 2002))
        checks["Drop 2020–2021 (pandemic)"] = dict(drop=(2020, 2021))
        for dec in range(int(yy.index.min()) // 10 * 10, int(yy.index.max()) + 1, 10):
            checks[f"Drop {dec}s"] = dict(drop=tuple(range(dec, dec + 10)))
        for name, kw in checks.items():
            b, _, p = controlled(x, yy, misery, **kw)
            rows.append({"pairing": f"{r.series} vs {r.parity}", "check": name, "Δ per +10": b, "perm p": p})
        rdt, pdt = oc.shift_p(oc.detrend(x), oc.detrend(yy.drop([2001, 2002], errors="ignore")))
        rows.append({"pairing": f"{r.series} vs {r.parity}", "check": "Detrended r, drop 2001–2002",
                     "Δ per +10": rdt, "perm p": pdt})
    return pd.DataFrame(rows)


def presidencies(polls: pd.DataFrame, adult: pd.DataFrame) -> pd.DataFrame:
    pres = pd.read_csv(OUT / "presidents.csv").set_index("name")
    polls = polls.copy()
    polls["generation"] = polls.president.map(pres.generation)
    polls["parity"] = [100 * rep.at(adult, d)[g] for d, g in zip(polls.end, polls.generation)]
    g = polls.groupby("presidency", sort=False)
    t = pd.DataFrame({"start": g.end.min(), "polls": g.size(), "generation": g.generation.first(),
                      "mean_approval": g.approve.mean(), "mean_parity": g.parity.mean()})
    first = polls[polls.end <= polls.groupby("presidency").end.transform("min") + pd.Timedelta(days=365)]
    t["first_year_approval"] = first.groupby("presidency").approve.mean()
    t["parity_at_start"] = polls.sort_values("end").groupby("presidency").parity.first()
    return t.sort_values("start")


def perm_spearman(x: pd.Series, y: pd.Series, n: int = 20000, seed: int = 1900) -> tuple[float, float]:
    rx, ry = x.rank().values, y.rank().values
    r0 = np.corrcoef(rx, ry)[0, 1]
    rng = np.random.default_rng(seed)
    null = np.abs([np.corrcoef(rng.permutation(rx), ry)[0, 1] for _ in range(n)])
    return r0, (1 + (null >= abs(r0)).sum()) / (1 + n)


def presidency_tests(t: pd.DataFrame) -> pd.DataFrame:
    yr = t.start.dt.year.astype(float)

    def resid(s):
        b = np.polyfit(yr, s, 1)
        return s - np.polyval(b, yr)
    rows = []
    for ylab, ycol, xcol in [("Mean approval, whole presidency", "mean_approval", "mean_parity"),
                             ("Mean approval, first 12 months", "first_year_approval", "parity_at_start")]:
        r, p = perm_spearman(t[xcol], t[ycol])
        rd, pdt = perm_spearman(resid(t[xcol]), resid(t[ycol]))
        rows.append({"comparison": ylab, "n": len(t), "spearman": r, "p": p,
                     "spearman_detrended": rd, "p_detrended": pdt})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ charts
INK, INK2, GRID, BLUE, ORANGE, AQUA = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230", "#00b894"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def chart_series(par: pd.DataFrame, y: pd.DataFrame, path: Path):
    panels = [("GPP (overall)", par.gpp, None, None),
              ("Trust in government, %", y.trust, None, None),
              ("Approval, %", y.pres_approval, "President (Gallup)", y.congress_approval),
              ("Confidence: 'a great deal', %", y.conf_executive, "Executive", None)]
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), dpi=150, sharex=True)
    axes[0].plot(par.index, par.gpp, color=INK, lw=2)
    axes[1].plot(y.trust.dropna().index, y.trust.dropna(), color=BLUE, lw=2, marker="o", ms=2.5)
    axes[2].plot(y.pres_approval.dropna().index, y.pres_approval.dropna(), color=BLUE, lw=1.8, label="President")
    axes[2].plot(y.congress_approval.dropna().index, y.congress_approval.dropna(), color=ORANGE, lw=1.8,
                 label="Congress")
    for col, c, lab in [("conf_executive", BLUE, "Executive branch"), ("conf_congress", ORANGE, "Congress"),
                        ("conf_court", AQUA, "Supreme Court")]:
        s = y[col].dropna()
        axes[3].plot(s.index, s, color=c, lw=1.8, marker="o", ms=2.5, label=lab)
    for ax, (title, *_) in zip(axes, panels):
        style(ax)
        ax.set_ylabel(title, color=INK2, fontsize=9)
    for ax in axes[2:]:
        h, lab = ax.get_legend_handles_labels()
        for line, l in zip(h, lab):
            xd, yd = line.get_xdata(), line.get_ydata()
            ax.text(xd[-1] + 0.6, yd[-1], l, color=INK2, fontsize=8, va="center")
        ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=3)
    axes[0].set_title("Generational Power Parity vs. approval of and trust in government", loc="left",
                      fontsize=13, color=INK)
    axes[-1].set_xlim(1940, par.index.max() + 8)
    fig.text(0.01, 0.01, "Sources: Gallup via American Presidency Project (UCSB); Gallup; Pew Research Center "
             "compilation; NORC General Social Survey.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def chart_presidencies(t: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    ax.scatter(t.mean_parity, t.mean_approval, s=60, color=BLUE, edgecolor="white", lw=1.5, zorder=3)
    for name, r in t.iterrows():
        short = name.replace("Franklin Delano ", "F. ").replace("Joseph Robinette Biden, Jr.", "Biden")
        short = short.split(" (")[0].split(",")[0].split()[-1] + (" (2nd)" if "(2nd)" in name else "")
        if "Herbert Walker" in name:
            short = "Bush 41"
        elif "George Walker" in name:
            short = "Bush 43"
        elif "Roosevelt" in name:
            short = "F. Roosevelt"
        ax.annotate(short, (r.mean_parity, r.mean_approval), xytext=(5, 4), textcoords="offset points",
                    fontsize=8, color=INK)
    b = np.polyfit(t.mean_parity, t.mean_approval, 1)
    xx = np.linspace(t.mean_parity.min(), t.mean_parity.max(), 10)
    ax.plot(xx, np.polyval(b, xx), color=INK2, lw=1, ls=(0, (3, 2)))
    style(ax)
    ax.set_xlabel("President's generation, % of voting-age adults (mean over presidency)", color=INK2, fontsize=9)
    ax.set_ylabel("Mean Gallup approval over presidency, %", color=INK2, fontsize=9)
    ax.set_title("Do presidents from bigger generations get higher approval?", loc="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ report
fp, f2 = oc.fp, oc.f2


def report(t: pd.DataFrame, pt: pd.DataFrame, pres: pd.DataFrame, y: pd.DataFrame, rob: pd.DataFrame) -> str:
    tab = pd.DataFrame({
        "Series": t.series, "vs.": t.parity, "Years": t.years, "n": t.n,
        "r levels (reference)": t.r.map(f2), "p": t.p.map(fp),
        "r detrended": t.r_detrended.map(f2), "q": t.q_detrended.map(fp),
        "r changes": t.r_changes.map(f2), "q ": t.q_changes.map(fp),
        "Δ per +10 pts, controlled": t.b_controlled.map(lambda v: f2(v, 1)), "q  ": t.q_controlled.map(fp),
    })
    sig = t[(t.q_detrended < 0.10) | (t.q_changes < 0.10) | (t.q_controlled < 0.10)]
    lines = [
        "# Generational Power Parity vs. approval of and trust in government", "",
        "_Generated by `politics.py`. Parity scores from `parity.py`; see `parity_outcomes.md` for the score._", "",
        "## Short answer", "",
    ]
    if sig.empty:
        lines.append("**No.** Once the shared long-run decline is accounted for, none of the nine pairings shows a "
                     "relationship between a body's generational parity and how much the public approves of or trusts "
                     "it, under any of the three trend-robust tests, after false-discovery correction (q < 0.10).")
    else:
        lines.append("Some pairings survive false-discovery correction; see below.")
        for _, r in sig.iterrows():
            lines.append(f"- {r.series} vs {r.parity}: detrended r = {r.r_detrended:+.2f} (q = {fp(r.q_detrended)}), "
                         f"changes r = {r.r_changes:+.2f} (q = {fp(r.q_changes)}), controlled "
                         f"{r.b_controlled:+.1f} pts per +10 (q = {fp(r.q_controlled)}).")
    tr = t[t.series.str.startswith("Trust")].iloc[0]
    lines += [
        "",
        f"- **Raw correlations mislead.** Trust in government vs GPP is r = {tr.r:+.2f} in levels (permutation "
        f"p = {fp(tr.p)}: with both series this autocorrelated, even that is unremarkable), but "
        f"{tr.r_detrended:+.2f} detrended and "
        f"{tr.r_changes:+.2f} in year-to-year changes. Trust fell from "
        f"{y.trust.loc[1958:1966].max():.0f}% in the mid-1960s to {y.trust.dropna().iloc[-1]:.0f}% in "
        f"{y.trust.dropna().index[-1]}, and parity peaked in the early 1960s; two series that each happen to "
        "peak early will correlate whether or not they are connected.",
    ]
    for pairing, g in rob[rob.check != "Detrended r, drop 2001–2002"].groupby("pairing", sort=False):
        same = (np.sign(g["Δ per +10"]) == np.sign(g["Δ per +10"].iloc[0])).all()
        n_sig = int((g["perm p"] < 0.05).sum())
        lines.append(
            f"- **Closest call: {pairing}.** {g['Δ per +10'].iloc[0]:+.1f} points per +10 parity as specified "
            f"(permutation p = {fp(g['perm p'].iloc[0])}). Across {len(g)} variants (trend degree 0–4, dropping "
            f"rally years, dropping each decade) the effect ranges {g['Δ per +10'].min():+.1f} to "
            f"{g['Δ per +10'].max():+.1f}, {'always the same sign' if same else 'changing sign'}, with p < 0.05 in "
            f"{n_sig} of {len(g)}. "
            + ("Directionally consistent but not statistically established." if same and n_sig <= len(g) / 2 else
               "Consistent in sign and often nominally significant, but the size swings several-fold with the "
               "trend specification and it does not survive the false-discovery correction; treat as fragile."
               if same else "Sensitive to specification; treat as fragile.")
            + (" It also runs opposite to the parity-breeds-approval hypothesis and is exposed to the "
               "within-presidency confound described below." if "executive" in pairing.lower() else ""))
    whole, first = pt.iloc[0], pt.iloc[1]
    lines += [
        f"- **Presidents:** across {int(whole.n)} presidencies (FDR's Gallup years through Trump's second term), "
        f"presidents from generations that made up a bigger share of adults did not get higher approval: Spearman "
        f"ρ = {whole.spearman:+.2f} (p = {fp(whole.p)}) for mean approval over the presidency, "
        f"{first.spearman:+.2f} (p = {fp(first.p)}) for first-year approval; after removing the decline over time, "
        f"{whole.spearman_detrended:+.2f} (p = {fp(whole.p_detrended)}) and {first.spearman_detrended:+.2f} "
        f"(p = {fp(first.p_detrended)}).",
        "",
        "![Series](parity_politics.png)", "",
        "## Annual tests", "",
        "Each body's approval is paired with that body's parity score; trust and the composite with overall GPP. "
        "**Levels** are shown for reference only (they mostly reflect the shared trend). The three inferential tests: "
        "**detrended** (cubic trend removed from both series), **changes** (r between changes in parity and changes "
        "in approval across consecutive observations), and **controlled** (approval regressed on parity, misery index "
        "and a cubic trend; points of approval per +10 parity points). All p-values come from a circular-shift "
        "permutation test (Newey-West p for the controlled model is in `politics_tests.csv`; at n = 30–50 it is "
        "far too optimistic); q = Benjamini–Hochberg across the 27 inferential tests.", "",
        tab.to_markdown(index=False), "",
        "### Robustness of the closest calls", "",
        "Every pairing with a nominal p < 0.05 in any inferential test, re-run under alternative choices "
        "(controlled model unless noted; permutation p).", "",
        rob.assign(**{"Δ per +10": rob["Δ per +10"].map(lambda v: f2(v, 2)), "perm p": rob["perm p"].map(fp)})
        .to_markdown(index=False), "",
        "## Between presidencies", "",
        "Within one presidency, presidential parity falls almost linearly as the president's generation ages; that "
        "is indistinguishable from the usual post-honeymoon slide in approval, so annual presidential tests are "
        "confounded by construction. The clean comparison is between presidencies.", "",
        pt.assign(spearman=pt.spearman.map(f2), p=pt.p.map(fp), spearman_detrended=pt.spearman_detrended.map(f2),
                  p_detrended=pt.p_detrended.map(fp)).to_markdown(index=False), "",
        pres.assign(start=pres.start.dt.year).round(1).rename(columns={"start": "first poll"}).to_markdown(), "",
        "![Presidencies](parity_presidencies.png)", "",
        "## Caveats", "",
        "- Series are short where it matters: congressional approval has one or a few polls a year before the 1990s; "
        "the GSS is biennial since 1994; trust-in-government polls are irregular before 1976.",
        "- Approval is driven by partisanship, war, scandal and the economy. The controlled model adjusts for the "
        "misery index only; it is a check, not a causal model.",
        "- Fifteen presidencies is a small sample; the between-presidency test has little power to detect a modest "
        "effect, so \"no detectable relationship\" is not the same as \"no relationship\".",
        "",
        "## Sources", "",
        "Gallup presidential job approval, compiled by Gerhard Peters, The American Presidency Project (UCSB); "
        "Gallup, *Congress and the Public* (news.gallup.com/poll/1600); Pew Research Center, *Public Trust in "
        "Government: 1958–2025* (chart data: Pew, ANES, Gallup, ABC/Washington Post, CBS/New York Times, CNN); "
        "NORC General Social Survey 1972–2024, CONFED/CONLEGIS/CONJUDGE, weight WTSSPS.",
    ]
    return "\n".join(lines) + "\n"


def main():
    par = pd.read_csv(OUT / "parity.csv", index_col=0)
    polls = presidential_polls()
    y = pd.DataFrame({"pres_approval": polls.groupby(polls.end.dt.year).approve.mean(),
                      "congress_approval": congress_approval(), "trust": trust_in_government()})
    y = y.join(gss_confidence(), how="outer").sort_index()
    z = (y - y.loc[1974:].mean()) / y.loc[1974:].std()
    y["politics_index"] = z.loc[1974:].mean(axis=1)[z.loc[1974:].notna().sum(axis=1) >= 3]
    misery = pd.read_csv(OUT / "outcomes.csv", index_col=0).misery
    t = annual_tests(par, y, misery)
    rob = robustness(t, par, y, misery)
    pres = presidencies(polls, rep.shares(rep.population(), rep.voting_age))
    pt = presidency_tests(pres)
    y.round(2).to_csv(OUT / "politics.csv", index_label="year")
    t.drop(columns=["_x", "_y"]).round(4).to_csv(OUT / "politics_tests.csv", index=False)
    chart_series(par, y, OUT / "parity_politics.png")
    chart_presidencies(pres, OUT / "parity_presidencies.png")
    (OUT / "parity_politics.md").write_text(report(t, pt, pres, y, rob))
    pd.set_option("display.width", 250)
    print(t.drop(columns=["_x", "_y"]).round(3).to_string())
    print(rob.round(3).to_string())
    print(pt.round(3).to_string())
    print(pres.to_string())


if __name__ == "__main__":
    main()
