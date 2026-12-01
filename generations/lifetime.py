"""Lifetime representation: how many presidents, justices and senators each
generation has ever produced, per million members of that generation who ever
lived in the United States.

Usage:  python -I lifetime.py [CACHE_DIR]      (after build.py)

Numerator: every person who ever served (all-time, not just since 1900), from
congress-legislators (all senators since 1789, all presidents) and the FJC
judges export (all justices). One person who held several offices counts once in
"any office".

Denominator: members of the generation who reached 18 in the U.S. For each birth
year, the cohort's count at age 18, interpolated along the cohort between
observations (decennial 1850-1890, annual since 1900), i.e. births minus deaths
before 18 (plus child immigrants), measured rather than modelled. Alternatives kept
for comparison: the peak number alive at ages 25+ and at any age.
1850-1890: decennial census population by age (Historical Statistics of the United
States, Colonial Times to 1970, series A119-134, transcribed from the scanned
table and checked against its printed totals); 1900-present: annual Census Bureau
single-year-of-age estimates (see representation.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
import build  # noqa: E402
import representation as rep  # noqa: E402

CACHE = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / ".cache"
build.CACHE = rep.CACHE = CACHE
rep.CEN = CACHE / "census"
EVER = pd.Timestamp("1700-01-01")
NOW = build.TODAY.year

# Strauss-Howe generations before Transcendental (no population data; counts only)
EARLY = [("Awakening", 1701, 1723), ("Liberty", 1724, 1741), ("Republican", 1742, 1766),
         ("Compromise", 1767, 1791)]
GENS = [g for g, _, _ in EARLY] + [g for g in rep.GENS]
SPANS = {g: (lo, hi) for g, lo, hi in EARLY + build.GENERATIONS}
SPANS["Gen Z"] = (1997, 2012)  # Pew's closing year


def gen_of(y) -> str:
    if pd.isna(y):
        return "Unknown"
    for g, (lo, hi) in SPANS.items():
        if lo <= y <= hi:
            return g
    return "Later" if y > 2012 else "Unknown"


# --------------------------------------------------------- 1850-1890 census
# HSUS series A119-134, TOTAL rows. Groups: (lo, hi) inclusive; hi=None = open-ended.
HSUS = {
    1850: (23_191_876, 14_285, [((0, 4), 3_497_773), ((5, 9), 3_241_268), ((10, 14), 2_890_629),
                                ((15, 19), 2_529_792), ((20, 29), 4_277_318), ((30, 39), 2_825_819),
                                ((40, 49), 1_846_660), ((50, 59), 1_109_540), ((60, None), 958_792)]),
    # 50-59 and 60+ are illegible in the scan; 50+ is the printed total minus the legible groups
    1860: (31_443_321, 51_511, [((0, 4), 4_842_496), ((5, 9), 4_171_200), ((10, 14), 3_720_780),
                                ((15, 19), 3_361_495), ((20, 29), 5_726_400), ((30, 39), 4_021_248),
                                ((40, 49), 2_614_330), ((50, None), None)]),
    # 50-54 through 65+ are overprinted in the scan; 50+ as residual
    1870: (38_558_371, 5_161, [((0, 4), 5_514_718), ((5, 9), 4_814_713), ((10, 14), 4_786_189),
                               ((15, 19), 4_040_588), ((20, 24), 3_748_299), ((25, 29), 3_075_118),
                               ((30, 34), 2_562_829), ((35, 39), 2_314_976), ((40, 44), 1_939_712),
                               ((45, 49), 1_578_932), ((50, None), None)]),
    # groups sum 60,000 short of the printed total (one digit unresolvable in the scan);
    # scaled proportionally (0.12%)
    1880: (50_165_783, 0, [((0, 4), 6_914_516), ((5, 9), 6_479_660), ((10, 14), 5_715_186),
                           ((15, 19), 5_011_415), ((20, 24), 5_087_772), ((25, 29), 4_030_621),
                           ((30, 34), 3_368_943), ((35, 39), 3_000_419), ((40, 44), 2_468_811),
                           ((45, 49), 2_089_445), ((50, 54), 1_839_883), ((55, 59), 1_271_434),
                           ((60, 64), 1_104_219), ((65, None), 1_723_459)]),
    1890: (62_622_250, 162_165, [((0, 4), 7_634_693), ((5, 9), 7_573_998), ((10, 14), 7_033_509),
                                 ((15, 19), 6_557_563), ((20, 24), 6_196_676), ((25, 29), 5_227_777),
                                 ((30, 34), 4_578_630), ((35, 39), 3_866_161), ((40, 44), 3_185_518),
                                 ((45, 49), 2_731_640), ((50, 54), 2_326_262), ((55, 59), 1_672_336),
                                 ((60, 64), 1_458_034), ((65, None), 2_417_288)]),
}


def hsus_single_years() -> tuple[dict[int, pd.Series], list[str]]:
    out, notes = {}, []
    for y, (total, not_stated, groups) in HSUS.items():
        known = sum(v for _, v in groups if v is not None)
        groups = [(g, v if v is not None else total - not_stated - known) for g, v in groups]
        s = sum(v for _, v in groups)
        if s + not_stated != total:
            notes.append(f"{y}: age groups + not stated = {s + not_stated:,} vs printed total {total:,}; "
                         f"groups scaled by {(total - not_stated) / s:.5f}")
        scale = (total - not_stated) / s * total / (total - not_stated)  # also spread 'not stated'
        ages = {}
        for (lo, hi), v in groups:
            v *= scale
            if hi is None:  # open-ended: spread with geometric decay (7%/yr) over 45 years
                w = 0.93 ** np.arange(45)
                for k, x in enumerate(v * w / w.sum()):
                    ages[lo + k] = x
            else:
                for a in range(lo, hi + 1):
                    ages[a] = v / (hi - lo + 1)
        out[y] = pd.Series(ages).sort_index()
    return out, notes


# --------------------------------------------------------------- cohorts
def cohort_table() -> tuple[pd.DataFrame, list[str]]:
    """Rows = observation year, columns = birth year, values = count alive (ages split
    evenly between the two possible birth years)."""
    hs, notes = hsus_single_years()
    pops = {**hs, **rep.population()}
    rows = {}
    for y, s in pops.items():
        c = {}
        for a, n in s.items():
            for by in (y - a - 1, y - a):
                c[by] = c.get(by, 0) + n / 2
        rows[y] = c
    t = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    return t.reindex(columns=sorted(t.columns)), notes


def count_at_age(col: pd.Series, b: int, age: float = 18.5) -> tuple[float, float]:
    """Cohort size at a given age, interpolated along the cohort between observations
    (decennial before 1900, annual after). Returns (count, age actually used)."""
    col = col.dropna()
    ages = col.index.values - b
    if ages.min() > age:  # cohort first observed older than `age`: use first observation
        return float(col.iloc[0]), float(ages.min())
    if ages.max() < age:  # not that old yet: latest observation
        return float(col.iloc[-1]), float(ages.max())
    return float(np.interp(age, ages, col.values)), age


def denominators(ct: pd.DataFrame) -> pd.DataFrame:
    obs_years = ct.index.values
    rows = []
    for g in GENS:
        lo, hi = SPANS[g]
        births = [b for b in range(lo, hi + 1) if b in ct.columns]
        if not births:
            rows.append({"generation": g})
            continue
        peak_any = peak_adult = reached18 = 0.0
        first_age = None
        late, early = [], []
        for b in births:
            n18, used = count_at_age(ct[b], b)
            reached18 += n18
            if used > 18.5:
                late.append((b, used))
            elif used < 18.5:
                early.append((b, used))
            col = ct[b].dropna()
            ages = col.index.values - b
            peak_any += col.max()
            adult = col[ages >= 25]
            peak_adult += adult.max() if len(adult) else np.nan
            fa = int(ages.min())
            first_age = fa if first_age is None else max(first_age, fa)
        oldest_first_obs = int(ct[births[0]].dropna().index.min() - births[0])
        rows.append({"generation": g, "reached_18": reached18, "peak_any_age": peak_any, "peak_adult": peak_adult,
                     "first_observed_age_oldest": oldest_first_obs, "youngest_age_now": NOW - hi,
                     "n18_note": (f"{len(late)} birth years first counted at ages "
                                  f"{min(u for _, u in late):.0f}–{max(u for _, u in late):.0f} (1850 census)"
                                  if late else "") +
                                 (f"{len(early)} birth years not yet 18: current count used" if early else "")})
    d = pd.DataFrame(rows).set_index("generation")
    # A cohort first seen after ~30 has already lost members (and the 1850 top age group is
    # spread by assumption), so no usable peak: blank those denominators.
    bad = d.first_observed_age_oldest > 30
    d.loc[bad, ["peak_any_age", "peak_adult", "reached_18"]] = np.nan
    d["denominator_note"] = ""
    d.loc[bad | d.first_observed_age_oldest.isna(), "denominator_note"] = "no usable population data (pre-1850 cohorts)"
    d.loc[d.peak_adult.isna() & ~bad & d.first_observed_age_oldest.notna(), "denominator_note"] = "too young: not all 25 yet"
    d.loc[d.index.isin(["Gen X", "Millennial"]), "denominator_note"] = "still entering office"
    _ = obs_years
    return d


# ----------------------------------------------------------- politicians
def politicians() -> pd.DataFrame:
    p, _ = build.build_presidents(EVER)
    j = build.build_justices(EVER)
    s, _ = build.build_senators(build.load_legislators(), EVER)
    rows = []
    for office, df, key in [("President", p, "bioguide"), ("Justice", j, None), ("Senator", s, "bioguide")]:
        for _, r in df.iterrows():
            rows.append({"office": office, "name": r["name"], "birth_year": r.birth_year,
                         "start_year": r.start_year, "bioguide": r[key] if key else None})
    d = pd.DataFrame(rows)
    d["generation"] = d.birth_year.map(gen_of)
    d["entry_age"] = d.start_year - d.birth_year
    # one identity per person across offices: bioguide where present, else name + birth year
    d["person"] = np.where(d.bioguide.notna(), d.bioguide, d.name + "|" + d.birth_year.astype(str))
    # justices lack bioguide IDs; link to a senator/president with the same surname and birth year
    sen_pres = d[d.office != "Justice"]
    key = sen_pres.assign(k=sen_pres.name.str.split().str[-1].str.replace(",", "") + "|"
                          + sen_pres.birth_year.astype(str)).drop_duplicates("k").set_index("k").person
    jk = d.office.eq("Justice")
    k = (d.loc[jk, "name"].str.replace(r",? (Jr|Sr|II)\.?$", "", regex=True).str.split().str[-1] + "|"
         + d.loc[jk, "birth_year"].astype(str))
    d.loc[jk, "person"] = k.map(key).fillna(d.loc[jk, "person"])
    return d


def counts(d: pd.DataFrame) -> pd.DataFrame:
    c = d.pivot_table(index="generation", columns="office", values="person", aggfunc="nunique", fill_value=0)
    c["Any office"] = d.groupby("generation").person.nunique()
    first = d.sort_values("start_year").drop_duplicates("person")
    c["Any, entered by 45"] = first[first.entry_age <= 45].groupby("generation").person.nunique()
    c["Any, entered by 60"] = first[first.entry_age <= 60].groupby("generation").person.nunique()
    return c.reindex(GENS + ["Unknown"]).fillna(0).astype(int)


# ------------------------------------------------------ era-adjusted index
def adult_shares(ct: pd.DataFrame, min_age) -> pd.DataFrame:
    """Generation shares of the population aged >= min_age(year), every year from 1850,
    interpolated linearly between the decennial censuses before 1900."""
    rows = {}
    for y in ct.index:
        c = ct.loc[y].dropna()
        c = c[c.index <= y - min_age(y)]
        g = c.groupby(c.index.map(gen_of)).sum()
        rows[y] = g / g.sum()
    s = pd.DataFrame(rows).T.reindex(columns=GENS).fillna(0)
    return s.reindex(range(s.index.min(), s.index.max() + 1)).interpolate()


def expected_entrants(d: pd.DataFrame, shares: pd.DataFrame, start: int = 1850) -> pd.DataFrame:
    first = d.sort_values("start_year").drop_duplicates("person")
    first = first[first.start_year >= start]
    entrants = first.groupby("start_year").size().reindex(shares.index, fill_value=0)
    exp = shares.mul(entrants, axis=0).sum()
    act = first.groupby("generation").size().reindex(GENS, fill_value=0)
    return pd.DataFrame({"actual_entrants_since_1850": act, "expected_entrants": exp})


# ------------------------------------------------------------------- report
INK, INK2, GRID, BLUE = "#191919", "#666666", "#e4e4e4", "#257de0"


def chart(t: pd.DataFrame, path: Path):
    d = t[t.reached_18.notna() & (t["Any office"] > 0)]
    incomplete = d.index.isin(["Gen X", "Millennial"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150, sharey=True)
    y = np.arange(len(d))[::-1]
    for ax, col, title, fmt in [
            (axes[0], "Any per M", "Office-holders per million who reached 18 here (raw)", "{:.1f}"),
            (axes[1], "Lifetime index (adults)", "Era-adjusted lifetime index (1.0 = fair share)", "{:.2f}×")]:
        for yi, (g, v), inc in zip(y, d[col].items(), incomplete):
            ax.barh(yi, v, color="white" if inc else BLUE, edgecolor=BLUE, hatch="////" if inc else None, height=0.68)
            ax.text(v, yi, " " + fmt.format(v), va="center", fontsize=8, color=INK)
        ax.set_yticks(y, d.index, fontsize=9, color=INK)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[1].axvline(1, color=INK, lw=1, ls=(0, (3, 2)))
    axes[1].set_xlim(0, max(1.6, d["Lifetime index (adults)"].max() * 1.15))
    fig.suptitle("Presidents, justices and senators each generation has produced, all time",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, "Raw: unique office-holders ÷ members of the generation who reached 18 in the U.S. "
             "Index: office-holders who first took office 1850+ ÷ the number expected if each year's newcomers "
             "matched the voting-age population's generational mix. Hatched = still entering office.",
             fontsize=7.2, color=INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    ct, notes = cohort_table()
    den = denominators(ct)
    d = politicians()
    c = counts(d)
    t = c.join(den)
    M = 1e6
    base = t.reached_18
    t["Senators per M"] = t.Senator / base * M
    t["Any per M"] = t["Any office"] / base * M
    t["Any by 45 per M"] = t["Any, entered by 45"] / base * M
    t["Any by 60 per M"] = t["Any, entered by 60"] / base * M
    t["Presidents per 100M"] = t.President / base * 1e8
    t["Justices per 100M"] = t.Justice / base * 1e8
    t["Any per M (peak adults 25+)"] = t["Any office"] / t.peak_adult * M
    t["Added after 18, %"] = 100 * (t.peak_adult / t.reached_18 - 1)
    for lab, fn in [("adults", rep.voting_age), ("30+", lambda y: 30)]:
        e = expected_entrants(d, adult_shares(ct, fn))
        t[f"expected ({lab})"] = e.expected_entrants
        t[f"Lifetime index ({lab})"] = e.actual_entrants_since_1850 / e.expected_entrants
    t["actual_entrants_since_1850"] = expected_entrants(d, adult_shares(ct, rep.voting_age)).actual_entrants_since_1850
    # generations whose adult lives began before 1850 are only partly in the window
    partial = t.denominator_note.eq("no usable population data (pre-1850 cohorts)")
    t.loc[partial, ["Lifetime index (adults)", "Lifetime index (30+)"]] = np.nan
    t.round(4).to_csv(OUT / "lifetime.csv", index_label="generation")
    chart(t, OUT / "lifetime.png")
    (OUT / "lifetime.md").write_text(report(t, d, notes))
    pd.set_option("display.width", 250)
    print("\n".join(notes))
    print(t.round(2).to_string())


def report(t: pd.DataFrame, d: pd.DataFrame, notes: list[str]) -> str:
    rated = t[t.reached_18.notna() & (t["Any office"] > 0)]
    complete = rated[~rated.index.isin(["Gen X", "Millennial"])]
    li = complete["Lifetime index (adults)"]
    pop_growth = t.loc["Boomer", "reached_18"] / t.loc["Gilded", "reached_18"]
    raw_drop = t.loc["Gilded", "Any per M"] / t.loc["Boomer", "Any per M"]
    first = d.sort_values("start_year").drop_duplicates("person")
    youngest_any = first[first.generation == "Millennial"].sort_values("start_year")
    t1 = pd.DataFrame({
        "Senators": t.Senator, "Presidents": t.President, "Justices": t.Justice, "Any office (unique)": t["Any office"],
        "Reached 18, M": (t.reached_18 / 1e6).round(1),
        "Per million reaching 18": t["Any per M"].round(2), "Senators per M": t["Senators per M"].round(2),
        "Presidents per 100M": t["Presidents per 100M"].round(1), "Justices per 100M": t["Justices per 100M"].round(1),
        "Note": t.denominator_note.fillna(""),
    })
    t1b = pd.DataFrame({
        "Reached 18, M": (t.reached_18 / 1e6).round(2), "Peak alive at 25+, M": (t.peak_adult / 1e6).round(2),
        "Peak ÷ reached 18": (t.peak_adult / t.reached_18).round(3),
        "Per M (reached 18)": t["Any per M"].round(2), "Per M (peak 25+)": t["Any per M (peak adults 25+)"].round(2),
        "Coverage note": t.n18_note.fillna(""),
    }).loc[[g for g in t.index if g not in ("Awakening", "Liberty", "Republican", "Compromise", "Unknown")]]
    t2 = pd.DataFrame({
        "Entered office 1850+": t.actual_entrants_since_1850.astype("Int64"),
        "Expected (voting-age share)": t["expected (adults)"].round(1),
        "Index (voting-age)": t["Lifetime index (adults)"].map(lambda v: "—" if pd.isna(v) else f"{v:.2f}×"),
        "Expected (30+ share)": t["expected (30+)"].round(1),
        "Index (30+)": t["Lifetime index (30+)"].map(lambda v: "—" if pd.isna(v) else f"{v:.2f}×"),
        "Per M, entered by 45": t["Any by 45 per M"].round(2), "Per M, entered by 60": t["Any by 60 per M"].round(2),
        "Note": t.denominator_note.fillna(""),
    }).loc[[g for g in t.index if g not in ("Awakening", "Liberty", "Unknown")]]
    lines = [
        "# Lifetime representation by generation", "",
        "_Generated by `lifetime.py`. Counts are all-time (every senator since 1789, every president, every justice), "
        "unlike the 1900+ scope of the other files._", "",
        "## Short answer", "",
        f"- **Raw per-capita rates mostly measure population growth.** The Gilded Generation produced "
        f"{t.loc['Gilded', 'Any per M']:.1f} office-holders per million members who reached 18; Boomers "
        f"{t.loc['Boomer', 'Any per M']:.1f} "
        f"({raw_drop:.0f}× fewer). {pop_growth:.1f}× as many Boomers as Gilded reached 18 in the U.S., "
        "while the number of seats barely grew (62 senators in 1850, 100 since 1959; one president; 9 justices since "
        "1869). Every later, larger generation looks under-represented on this measure.",
        f"- **Era-adjusted, most generations are near parity; three are not.** Comparing each generation's "
        f"office-holders with the number it would have had if each year's newcomers matched that year's voting-age "
        f"population: " + ", ".join(f"{g} {v:.2f}×" for g, v in li.items()) + ". "
        f"The **Silent Generation** is the clear outlier on the high side ({li['Silent']:.2f}×); the **Greatest** "
        f"({li['Greatest']:.2f}×) and **Lost** ({li['Lost']:.2f}×) on the low side.",
        f"- **Why the Greatest Generation comes out low** despite {int(t.loc['Greatest', 'President'])} presidents: it "
        f"is the widest bucket (27 birth years) and was the largest share of adults for decades "
        f"({t.loc['Greatest', 'reached_18'] / 1e6:.0f}M reached 18, more than any generation before the Boomers), "
        "and it lived long past its office-holding years, so "
        "its expected share is large. The small Silent cohort, squeezed between it and the Boomers, picked up seats "
        "out of proportion to its size: the same pattern as in `representation.md`.",
        f"- **Still in progress:** Gen X ({t.loc['Gen X', 'Lifetime index (adults)']:.2f}× so far) and Millennials "
        f"({t.loc['Millennial', 'Lifetime index (adults)']:.2f}×) are mid-career; the first Millennial office-holder "
        f"took office in {int(youngest_any.start_year.min())}. Equal-age comparisons (entered by 45, by 60) are in the "
        "second table.",
        "",
        "![Lifetime](lifetime.png)", "",
        "## Counts and raw rates", "",
        "Denominator = **members of the generation who reached 18 in the U.S.**: for each birth year, the number "
        "counted alive at age 18 (interpolated along the cohort between the 1850–1890 censuses, annual estimates "
        "since 1900), summed over the generation's birth years. That is births minus deaths before 18, measured "
        "rather than modelled from life tables; it includes children who immigrated and excludes people who "
        "arrived as adults.", "",
        t1.to_markdown(), "",
        "### Denominator check", "",
        "The alternative denominator is the most members ever alive here at once at ages 25+. Their ratio shows "
        "the net effect of adult immigration minus deaths after 18: below 1 for the 19th-century generations "
        "(high young-adult mortality, the Civil War, and peaks only observed at decennial censuses), above 1 for "
        "later ones (adult immigration). Either way the per-million rates move by about 10% or less and the "
        "ranking does not change.", "",
        t1b.to_markdown(), "",
        "## Era-adjusted lifetime index", "",
        "For each year from 1850, the people who first took any of the three offices that year are spread across "
        "generations in proportion to the voting-age population (21+ before 1971, 18+ after; or, alternatively, "
        "everyone 30+). Summed over the years, that is the number each generation would have had if newcomers had "
        "always mirrored the electorate. Index = actual ÷ expected. Generations whose adult lives began before 1850 "
        "are left out because only part of their careers falls in the window.", "",
        t2.to_markdown(), "",
        "## Method notes", "",
        "- 1850–1890 population by age: *Historical Statistics of the United States, Colonial Times to 1970*, "
        "series A119–134 (U.S. Census Bureau, 1975), transcribed from the scanned table. Ten-year bands (1850, 1860) "
        "and five-year bands are spread evenly across single years; open-ended top groups decay geometrically. "
        "In 1860 and 1870 the columns above age 50 are illegible or overprinted in the scan, so 50+ is taken as "
        "the printed total minus the legible groups (exact by construction). Years between censuses are "
        "interpolated.",
        *[f"- Transcription check: {n} (probably one digit the scan does not resolve)." for n in notes],
        "- The 1850 and 1860 totals include enslaved people, who could not hold office; women could not vote "
        "nationally before 1920. The denominator is everyone, because the question is how the population as a "
        "whole was represented.",
        f"- {int(t.loc['Unknown', 'Senator'])} senators, all of whom entered office by 1864, have no birthdate in the "
        "source and are counted as Unknown; they belong to the Transcendental generation or earlier and do not "
        "affect any rated row.",
        "- People who held more than one office (e.g. Truman, senator then president; Black, senator then justice) "
        "count once in \"any office\" and in the index.",
        "- Generation buckets differ in width (Gilded 21 birth years, Greatest 27, Millennial 16); the index is "
        "insensitive to that, the raw per-million rate is not.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
