"""How over- or under-represented has each generation been, relative to its share
of the population, in the Senate, the presidency and the Supreme Court?

Usage:  python -I representation.py [CACHE_DIR]      (run build.py first)

Population baseline: Census Bureau national population estimates by single
year of age, July 1 of each year, 1900-2025:
  1900-79  PE-11 tables                      (top-coded 75+ to 1939, 85+ after)
  1980-89  E-series quarterly files (July)    (100+)
  1990-99  US-EST90INT-07 monthly files (July 1)  (100+)
  2000-09  US-EST00INT-ALLDATA (MONTH==7)     (85+)
  2010-19  NC-EST2020-AGESEX-RES              (100+)
  2020-25  NC-EST2025-AGESEX-RES              (100+)
"""
from __future__ import annotations

import csv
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
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))  # `python -I` drops the script directory
import build  # noqa: E402

CACHE = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / ".cache"
build.CACHE = CACHE
CEN = CACHE / "census"
POP = "https://www2.census.gov/programs-surveys/popest/"
TODAY = build.TODAY
GENS = [g for g in build.GEN_ORDER if g != "Unknown"]
# middle birth year of each generation (Gen Z closed at Pew's 2012)
MIDS = {g: (lo + min(hi, 2012)) / 2 for g, lo, hi in build.GENERATIONS}

# reference palette (dataviz skill): diverging blue <-> red, gray midpoint
BLUE, RED, GRAY_MID = "#257de0", "#ec4647", "#efefef"
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"


# ------------------------------------------------------------- population
def fetch(rel: str) -> Path:
    CEN.mkdir(parents=True, exist_ok=True)
    p = CEN / rel.rsplit("/", 1)[1]
    if not p.exists():
        req = urllib.request.Request(POP + rel, headers={"User-Agent": "generations-dataset/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            p.write_bytes(r.read())
    return p


def num(x: str) -> float:
    return float(str(x).replace(",", "").strip())


def pe11(year: int) -> pd.Series:
    p = fetch(f"tables/1900-1980/national/asrh/pe-11-{year}.csv")
    ages = {}
    for cells in csv.reader(io.StringIO(p.read_text(encoding="latin-1"))):
        m = re.fullmatch(r"(\d+)\+?", cells[0].strip()) if cells else None
        if m and len(cells) > 1 and cells[1].strip():
            ages[int(m[1])] = num(cells[1])
    return pd.Series(ages).sort_index()


def e80s() -> dict[int, pd.Series]:
    out = {}
    for y in range(1980, 1990):
        z = fetch(f"tables/1980-1990/national/asrh/e{y % 100:02d}{(y + 1) % 100:02d}pqi.zip")
        with zipfile.ZipFile(z) as zf:
            txt = zf.read(zf.namelist()[0]).decode("latin-1")
        for line in txt.splitlines():
            # fixed width: "2I" + month(2) + year(2) + age(3) + total
            if not line.startswith("2I"):
                continue
            month, yy, age = int(line[2:4]), int(line[4:6]), int(line[6:9])
            if month == 7 and age != 999:
                out.setdefault(1900 + yy, {})[age] = float(line[9:].split()[0])
    return {y: pd.Series(a).sort_index() for y, a in out.items()}


def e90s() -> dict[int, pd.Series]:
    out = {}
    for y in range(1990, 2000):
        p = fetch(f"tables/1990-2000/intercensal/national/us-est90int-07-{y}.csv")
        ages = {}
        for cells in csv.reader(io.StringIO(p.read_text(encoding="latin-1"))):
            if len(cells) >= 3 and cells[0].startswith("July 1") and re.fullmatch(r"\d+\+?", cells[1]):
                ages[int(cells[1].rstrip("+"))] = num(cells[2])
        out[y] = pd.Series(ages).sort_index()
    return out


def e00s() -> dict[int, pd.Series]:
    d = pd.read_csv(fetch("datasets/2000-2010/intercensal/national/us-est00int-alldata.csv"),
                    usecols=["MONTH", "YEAR", "AGE", "TOT_POP"])
    d = d[(d.MONTH == 7) & (d.AGE != 999) & (d.YEAR < 2010)]
    return {y: g.set_index("AGE").TOT_POP.astype(float).sort_index() for y, g in d.groupby("YEAR")}


def nc_est(rel: str, years) -> dict[int, pd.Series]:
    d = pd.read_csv(fetch(rel))
    d = d[(d.SEX == 0) & (d.AGE != 999)].set_index("AGE")
    return {y: d[f"POPESTIMATE{y}"].astype(float).sort_index() for y in years}


def expand_top(s: pd.Series, span: int = 30) -> pd.Series:
    """Spread the open-ended top age group over `span` single years, decaying
    geometrically at the survival rate implied by the five ages below it."""
    top = s.index.max()
    r = min((s[top - 1] / s[top - 6]) ** (1 / 5), 0.95)
    w = r ** np.arange(span)
    out = s.drop(top)
    return pd.concat([out, pd.Series(s[top] * w / w.sum(), index=range(top, top + span))])


def population() -> dict[int, pd.Series]:
    pops = {y: pe11(y) for y in range(1900, 1980)}
    pops |= e80s() | e90s() | e00s()
    pops |= nc_est("datasets/2010-2020/national/asrh/nc-est2020-agesex-res.csv", range(2010, 2020))
    pops |= nc_est("datasets/2020-2025/national/asrh/nc-est2025-agesex-res.csv", range(2020, 2026))
    last = max(pops)
    if TODAY.year > last:  # carry the latest year forward one year by ageing it (no mortality)
        s = pops[last]
        pops[last + 1] = pd.Series(s.values, index=s.index + 1)
    missing = [y for y in range(1900, TODAY.year + 1) if y not in pops]
    assert not missing, missing
    return {y: expand_top(s) for y, s in sorted(pops.items())}


def gen_of(birth_year: int) -> str:
    g = build.generation(birth_year)
    return "Transcendental" if g == "Unknown" and birth_year < 1792 else g


def shares(pops: dict[int, pd.Series], min_age) -> pd.DataFrame:
    """Generation shares of the population aged >= min_age(year), July 1 of each year.
    Age a on July 1 of year Y means born in Y-a-1 (second half) or Y-a (first half)."""
    rows = {}
    for y, s in pops.items():
        s = s[s.index >= min_age(y)]
        acc = {}
        for a, n in s.items():
            for by in (y - a - 1, y - a):
                g = gen_of(by)
                acc[g] = acc.get(g, 0) + n / 2
        tot = sum(acc.values())
        rows[y] = {g: acc.get(g, 0) / tot for g in GENS}
    return pd.DataFrame.from_dict(rows, orient="index")[GENS]


def at(table: pd.DataFrame, when: pd.Timestamp) -> pd.Series:
    """Linear interpolation between July 1 estimates."""
    t = when.year + (when.dayofyear - 182) / 365.25
    y0 = int(np.floor(t))
    y0 = min(max(y0, table.index.min()), table.index.max() - 1)
    f = min(max(t - y0, 0), 1)
    return table.loc[y0] * (1 - f) + table.loc[y0 + 1] * f


def voting_age(y: int) -> int:
    return 21 if y < 1971 else 18  # 26th Amendment, July 1971


# --------------------------------------------------------- bodies over time
def senate(pop_adult: pd.DataFrame, pop_30: pd.DataFrame) -> pd.DataFrame:
    comp = pd.read_csv(OUT / "senate_by_congress.csv")
    rows = []
    for _, r in comp.iterrows():
        when = pd.Timestamp(r.start)
        known = r[GENS].sum()
        pa, pe = at(pop_adult, when), at(pop_30, when)
        for g in GENS:
            rows.append({"body": "Senate", "congress": r.congress, "date": r.start, "year": when.year,
                         "generation": g, "seats": r[g], "body_share": r[g] / known,
                         "pop_share_adult": pa[g], "pop_share_eligible": pe[g]})
    return pd.DataFrame(rows)


def seat_time(people: pd.DataFrame) -> pd.DataFrame:
    """Years of service by generation in each calendar year (spans capped at today)."""
    out = {}
    for _, p in people.iterrows():
        for s, e in p["_spans"]:
            e = TODAY if pd.isna(e) or e > TODAY else e
            for y in range(max(s.year, 1901), e.year + 1):
                lo, hi = max(s, pd.Timestamp(y, 1, 1)), min(e, pd.Timestamp(y + 1, 1, 1))
                if hi > lo:
                    out.setdefault(y, {}).setdefault(p.generation, 0.0)
                    out[y][p.generation] += (hi - lo).days / 365.25
    return pd.DataFrame.from_dict(out, orient="index").reindex(columns=GENS).fillna(0).sort_index()


def expected(st: pd.DataFrame, pop: pd.DataFrame) -> pd.DataFrame:
    """Seat-years each generation would hold if seats matched its population share."""
    tot = st.sum(axis=1)
    return pop.loc[st.index].mul(tot, axis=0)


# ------------------------------------------------------------------ charts
def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def heatmap(sen: pd.DataFrame, path: Path):
    gens = [g for g in GENS if sen[sen.generation == g].seats.sum() > 10]
    piv = sen.pivot(index="generation", columns="congress", values=["body_share", "pop_share_adult"])
    b, p = piv["body_share"].loc[gens], piv["pop_share_adult"].loc[gens]
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.log2(b / p)
    lr = lr.clip(-3, 3)
    lr[(b < 0.005) & (p < 0.01)] = np.nan  # generation essentially absent from both
    cmap = LinearSegmentedColormap.from_list("div", [RED, GRAY_MID, BLUE])
    cmap.set_bad("white")
    fig, ax = plt.subplots(figsize=(13, 4.6), dpi=150)
    im = ax.imshow(lr.values, aspect="auto", cmap=cmap, norm=TwoSlopeNorm(0, -3, 3), interpolation="nearest")
    # 2px-ish surface gaps between cells
    ax.set_xticks(np.arange(-0.5, lr.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, lr.shape[0]), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)
    cols = list(lr.columns)
    years = sen.drop_duplicates("congress").set_index("congress").year
    ticks = [i for i, c in enumerate(cols) if years[c] % 10 in (1, 2) and (i == 0 or years[cols[i - 1]] // 10 != years[c] // 10)]
    ax.set_xticks(ticks, [f"{years[cols[i]]}\n{build.ordinal(cols[i])}" for i in ticks], fontsize=8, color=INK2)
    ax.set_yticks(range(len(gens)), gens, fontsize=9, color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015, ticks=[-3, -2, -1, 0, 1, 2, 3])
    cb.ax.set_yticklabels(["⅛× or less", "¼×", "½×", "parity", "2×", "4×", "8×+"], fontsize=8, color=INK2)
    cb.outline.set_visible(False)
    ax.set_title("Senate seats vs. share of voting-age population, by generation and Congress",
                 loc="left", fontsize=12, color=INK, pad=10)
    fig.text(0.01, 0.01, "Blue = more seats than population share; red = fewer. Blank = generation absent from both "
             "(<1% of adults, no seats). Voting age 21 before 1971, 18 after. Sources: congress-legislators; Census "
             "population estimates.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def multiples(sen: pd.DataFrame, path: Path):
    gens = [g for g in GENS if sen[sen.generation == g].seats.sum() > 10]
    n = len(gens)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 2.6 * nrow), dpi=150, sharex=True, sharey=True)
    for ax, g in zip(axes.flat, gens):
        d = sen[sen.generation == g]
        x, b, p = d.year.values, d.body_share.values * 100, d.pop_share_adult.values * 100
        ax.fill_between(x, b, p, where=b >= p, color=BLUE, alpha=0.18, lw=0, interpolate=True)
        ax.fill_between(x, b, p, where=b < p, color=RED, alpha=0.18, lw=0, interpolate=True)
        ax.plot(x, p, color=INK2, lw=1.5, ls=(0, (3, 2)), label="Share of voting-age adults")
        ax.plot(x, b, color=BLUE, lw=2, label="Share of Senate seats")
        ax.set_title(g, loc="left", fontsize=10, color=INK)
        style(ax)
        ax.set_ylim(0, 90)
        ax.set_xlim(1901, sen.year.max())
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("%", color=INK2, fontsize=8)
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Senate seat share vs. voting-age population share, by generation", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.text(0.01, 0.005, "Blue fill: over-represented; red fill: under-represented. At the start of each Congress, "
             "57th–%s." % build.ordinal(sen.congress.max()), fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def lifecycle(sen: pd.DataFrame, path: Path):
    """Representation ratio against the generation's midpoint age, one panel per
    generation with every other generation in gray behind it."""
    mids = MIDS
    d = sen[sen.generation.isin(GENS)].copy()
    d["mid_age"] = d.year - d.generation.map(mids)
    d["ratio"] = d.body_share / d.pop_share_adult
    d = d[(d.pop_share_adult > 0.01)]
    gens = [g for g in GENS if d[(d.generation == g)].seats.sum() > 3]
    ncol = 3
    nrow = int(np.ceil(len(gens) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 2.6 * nrow), dpi=150, sharex=True, sharey=True)
    for ax, g in zip(axes.flat, gens):
        for h in gens:
            e = d[d.generation == h]
            ax.plot(e.mid_age, e.ratio.clip(lower=1 / 16), color="#c9c9c9" if h != g else BLUE,
                    lw=1 if h != g else 2.2, zorder=3 if h == g else 2)
        ax.axhline(1, color=INK2, lw=0.8, ls=(0, (3, 2)))
        ax.set_yscale("log", base=2)
        ax.set_yticks([1 / 8, 1 / 4, 1 / 2, 1, 2, 4], ["⅛×", "¼×", "½×", "1×", "2×", "4×"])
        ax.set_ylim(1 / 16, 6)
        ax.set_xlim(20, 100)
        ax.set_title(g, loc="left", fontsize=10, color=INK)
        style(ax)
    for ax in list(axes.flat)[len(gens):]:
        ax.set_visible(False)
    for ax in axes[-1, :]:
        ax.set_xlabel("Age of generation's middle birth year", color=INK2, fontsize=8)
    fig.suptitle("Life-cycle view: Senate representation by generation's age (gray = other generations)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.005, "Ratio = Senate seat share ÷ voting-age population share; 1× = parity. Points where the "
             "generation was under 1% of adults are omitted.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------- report
def fmt_ratio(x: float) -> str:
    if not np.isfinite(x):
        return "—"
    return f"{x:.2f}×"


def main():
    pops = population()
    adult = shares(pops, voting_age)
    elig30 = shares(pops, lambda y: 30)
    elig35 = shares(pops, lambda y: 35)

    sen = senate(adult, elig30)
    sen["ratio_adult"] = sen.body_share / sen.pop_share_adult
    sen["ratio_eligible"] = sen.body_share / sen.pop_share_eligible

    pres, _ = build.build_presidents()
    jus = build.build_justices()
    st_p, st_j = seat_time(pres), seat_time(jus)

    # long-form output
    long = [sen.assign(period=sen.congress.map(build.ordinal) + " Congress")]
    for body, st, el in [("President", st_p, elig35), ("Supreme Court", st_j, elig35)]:
        tot = st.sum(axis=1)
        for y in st.index:
            for g in GENS:
                long.append(pd.DataFrame([{
                    "body": body, "year": y, "period": str(y), "generation": g, "seats": st.loc[y, g],
                    "body_share": st.loc[y, g] / tot[y], "pop_share_adult": adult.loc[y, g],
                    "pop_share_eligible": el.loc[y, g]}]))
    long = pd.concat(long, ignore_index=True)
    long["ratio_adult"] = long.body_share / long.pop_share_adult
    long["ratio_eligible"] = long.body_share / long.pop_share_eligible
    long = long[(long.seats > 0) | (long.pop_share_adult > 0.001)]
    long[["body", "period", "year", "generation", "seats", "body_share", "pop_share_adult", "pop_share_eligible",
          "ratio_adult", "ratio_eligible"]].round(5).to_csv(OUT / "representation.csv", index=False)
    adult.round(5).to_csv(OUT / "population_shares_voting_age.csv", index_label="year")

    heatmap(sen, OUT / "representation_heatmap.png")
    multiples(sen, OUT / "representation_senate.png")
    lifecycle(sen, OUT / "representation_lifecycle.png")

    (OUT / "representation.md").write_text(report(sen, adult, elig30, elig35, st_p, st_j, pres, jus))
    print("wrote representation.md, representation.csv, 3 charts")


def cumulative(st: pd.DataFrame, pop: pd.DataFrame, pop_el: pd.DataFrame, unit: str) -> pd.DataFrame:
    exp, exp_el = expected(st, pop), expected(st, pop_el)
    t = pd.DataFrame({f"Actual {unit}": st.sum(), "Expected (adults)": exp.sum(),
                      "Expected (eligible)": exp_el.sum()})
    t["Ratio (adults)"] = t[f"Actual {unit}"] / t["Expected (adults)"]
    t["Ratio (eligible)"] = t[f"Actual {unit}"] / t["Expected (eligible)"]
    return t[(t[f"Actual {unit}"] > 0) | (t["Expected (adults)"] > 0.5)]


def md_cumulative(t: pd.DataFrame) -> str:
    u = t.copy()
    for c in u.columns:
        u[c] = u[c].map(fmt_ratio) if c.startswith("Ratio") else u[c].round(1)
    return u.to_markdown()


def senate_cumulative(sen: pd.DataFrame) -> pd.DataFrame:
    # each Congress snapshot stands for 2 years x seated senators
    s = sen.copy()
    seated = s.groupby("congress").seats.transform("sum")
    s["act"] = s.body_share * seated * 2
    s["exp"] = s.pop_share_adult * seated * 2
    s["exp_el"] = s.pop_share_eligible * seated * 2
    t = s.groupby("generation")[["act", "exp", "exp_el"]].sum().reindex(GENS)
    t.columns = ["Actual seat-years", "Expected (adults)", "Expected (eligible)"]
    t["Ratio (adults)"] = t.iloc[:, 0] / t.iloc[:, 1]
    t["Ratio (eligible)"] = t.iloc[:, 0] / t.iloc[:, 2]
    return t[(t.iloc[:, 0] > 0) | (t.iloc[:, 1] > 0.5)]


def life_stage_table(sen: pd.DataFrame) -> str:
    mids = MIDS
    rows = []
    for g in GENS:
        d = sen[sen.generation == g].copy()
        if d.seats.sum() <= 3:
            continue
        d["age"] = d.year - mids[g]
        d["r"] = d.ratio_adult
        row = {"Generation": g}
        for a in (45, 55, 65, 75):
            near = d.iloc[(d.age - a).abs().argsort()[:1]]
            ok = not near.empty and abs(near.age.iloc[0] - a) <= 1.5 and near.pop_share_adult.iloc[0] > 0.01
            row[f"at ~{a}"] = fmt_ratio(near.r.iloc[0]) if ok else ""
        v = d[d.pop_share_adult > 0.01]
        pk = v.loc[v.r.idxmax()]
        row["Peak ratio"] = f"{pk.r:.2f}× ({pk.year}, age ~{pk.age:.0f})"
        over = v[v.r >= 1]
        row["Over-represented"] = (f"{over.year.min()}–{over.year.max()}" if not over.empty else "never")
        if not over.empty and over.year.max() == sen.year.max():
            row["Over-represented"] = f"{over.year.min()}–present"
        rows.append(row)
    return pd.DataFrame(rows).to_markdown(index=False)


def ratio_table(sen: pd.DataFrame) -> str:
    gens = [g for g in GENS if sen[sen.generation == g].seats.sum() > 10]
    piv = sen.pivot(index="congress", columns="generation", values="ratio_adult")[gens]
    pop = sen.pivot(index="congress", columns="generation", values="pop_share_adult")[gens]
    seats = sen.pivot(index="congress", columns="generation", values="seats")[gens]
    t = piv.map(fmt_ratio)
    t[(pop < 0.005) & (seats == 0)] = "·"
    t.insert(0, "Start", sen.drop_duplicates("congress").set_index("congress").date.str[:4])
    t.index = [build.ordinal(c) for c in t.index]
    return t.to_markdown()


def report(sen, adult, elig30, elig35, st_p, st_j, pres, jus) -> str:
    cs = senate_cumulative(sen)
    cp = cumulative(st_p, adult, elig35, "years")
    cj = cumulative(st_j, adult, elig35, "seat-years")
    last = sen[sen.congress == sen.congress.max()].set_index("generation")
    youngest_justice = min((s.year - int(r.born[:4]), r["name"]) for _, r in jus.iterrows() for s, _ in r._spans[:1])
    lines = [
        "# Generational representation, 1901–present", "",
        f"_Generated by `representation.py` on {TODAY.date()}._", "",
        "## Method", "",
        "**Representation ratio** = a generation's share of seats ÷ its share of a population baseline. "
        "1× is parity; 2× means twice its population share; ½× means half.", "",
        "- **Primary baseline: voting-age population** (21+ before the 26th Amendment in 1971, 18+ after). "
        "Senators represent voters, so this asks *whose generation holds power relative to who is governed.*",
        "- **Sensitivity baseline: the constitutionally eligible** (30+ for the Senate, 35+ for the presidency; "
        f"35+ for the Court by convention: there is no age floor, and the youngest post-1900 appointee was "
        f"{youngest_justice[1]} at about {youngest_justice[0]}). This strips out the structural "
        "under-representation of people too young to serve.",
        "- **Population**: Census Bureau national estimates by single year of age, July 1 of each year 1900–2025 "
        "(PE-11 tables, 1980s E-series, 1990s and 2000s intercensal files, Vintage 2020 and 2025). Age *a* on July 1 "
        "of year *Y* is split evenly between birth years *Y−a−1* and *Y−a*. Open-ended top age groups "
        "(75+ to 1939, 85+ to 1979 and in the 2000s, 100+ otherwise) are spread geometrically over 30 years. "
        f"{TODAY.year} is {TODAY.year - 1}'s estimate aged forward one year. Values are interpolated to each "
        "Congress's opening date. Pre-1940 figures exclude Alaska and Hawaii; 1940–79 include armed forces overseas.",
        "- **Senate** uses the per-Congress snapshot from `senate_by_congress.csv`. **President** and **Court** "
        "use time in office (years, and justice seat-years of active service) per calendar year.", "",
        "## Headlines", "",
    ]
    lines += headlines(sen, cs, cp, cj, last)
    lines += [
        "", "![Heatmap](representation_heatmap.png)", "",
        "## Life-cycle comparison (Senate)", "",
        "Every generation is under-represented young and over-represented old, so comparing raw ratios across "
        "eras mostly measures age. This table compares generations **at the same age** (age of the generation's "
        "middle birth year at the start of a Congress). Blank = outside the data window or under 1% of adults.", "",
        life_stage_table(sen), "",
        "![Life-cycle](representation_lifecycle.png)", "",
        "## Cumulative representation, 1901–present", "",
        "Actual vs. expected seat-time if each body had mirrored the population every year. Generations at the "
        "edges of the window are only observed in part of their lives (Gilded and Progressive only when old; "
        "Gen X and Millennials only when young) so their cumulative ratios reflect life stage, not cohort.", "",
        "**Senate** (seat-years; each Congress snapshot counts for 2 years)", "", md_cumulative(cs), "",
        "**Presidency** (years in office)", "", md_cumulative(cp), "",
        "**Supreme Court** (seat-years of active service)", "", md_cumulative(cj), "",
        "## Senate ratio by Congress (vs. voting-age population)", "",
        "`·` = generation under 0.5% of adults and holding no seats.", "",
        ratio_table(sen), "",
        "![Senate small multiples](representation_senate.png)", "",
        "## Files", "",
        "- `representation.csv`: long form, one row per body × period × generation: seats, shares, both ratios.",
        "- `population_shares_voting_age.csv`: generation shares of the voting-age population, July 1 each year.",
        "- `representation_heatmap.png`, `representation_senate.png`, `representation_lifecycle.png`.",
    ]
    return "\n".join(lines) + "\n"


def headlines(sen, cs, cp, cj, last) -> list[str]:
    out = []
    r = last.ratio_adult
    pa = last.pop_share_adult
    yr = int(last.year.iloc[0])
    cur = [g for g in GENS if last.loc[g, "seats"] > 0 or pa[g] > 0.01]
    out.append(f"- **Today ({build.ordinal(sen.congress.max())} Congress, {yr}):** " + "; ".join(
        f"{g} {last.loc[g, 'body_share']:.0%} of seats vs {pa[g]:.0%} of adults ({fmt_ratio(r[g])})" for g in cur) + ".")
    # Silent vs Boomer: life-stage at ~65
    mids = MIDS

    def ratio_at(g, age):
        d = sen[sen.generation == g]
        i = (d.year - mids[g] - age).abs().idxmin()
        return d.loc[i, "ratio_adult"], d.loc[i, "year"]
    s55, sy = ratio_at("Silent", 55)
    b55, by = ratio_at("Boomer", 55)
    g55, gy = ratio_at("Greatest", 55)
    out.append(f"- **Same age, very different clout.** At a middle-birth-year age of ~55, the Silent Generation held "
               f"{s55:.1f}× its share of adults ({sy}), the Greatest {g55:.1f}× ({gy}), Boomers only {b55:.1f}× ({by}). "
               "The Silent Generation was small (Depression and war-time birth dearth), so a normal turnover of "
               "seats gave it outsized weight; the huge Boomer cohort needed far more seats just to reach parity.")
    sx = cs.loc["Silent", "Ratio (adults)"]
    bx = cs.loc["Boomer", "Ratio (adults)"]
    out.append(f"- **Cumulatively, the Silent Generation is the most over-represented in the Senate** among "
               f"generations observed over their whole careers: {sx:.2f}× its adult share across 1901–{yr}, vs "
               f"{cs.loc['Greatest', 'Ratio (adults)']:.2f}× for the Greatest and {bx:.2f}× (so far) for Boomers.")
    gx = sen[sen.generation == "Gen X"]
    gx_last = gx.iloc[-1]
    first_par = gx[gx.ratio_adult >= 1].year.min()
    status = (f"only crossed parity in {first_par}" if pd.notna(first_par) else "has never reached parity")
    out.append(f"- **Gen X {status}** in the Senate ({gx_last.ratio_adult:.2f}× in {gx_last.year}), at a "
               f"middle-birth-year age of ~{gx_last.year - mids['Gen X']:.0f}; at the same age the Silent "
               f"Generation was at {ratio_at('Silent', gx_last.year - mids['Gen X'])[0]:.2f}× and Boomers at "
               f"{ratio_at('Boomer', gx_last.year - mids['Gen X'])[0]:.2f}×.")
    mil = sen[sen.generation == "Millennial"].iloc[-1]
    largest = last.pop_share_adult.idxmax() == "Millennial"
    out.append(f"- **Millennials** are {'the largest adult generation' if largest else 'a large adult generation'} "
               f"({mil.pop_share_adult:.0%} of adults) and hold {int(mil.seats)} seats ({fmt_ratio(mil.ratio_adult)}). "
               f"Against the 30+ eligible pool they are {mil.pop_share_eligible:.0%}, so still "
               f"{fmt_ratio(mil.ratio_eligible)}: age eligibility explains little of the gap.")
    pr = cp["Ratio (adults)"]
    out.append("- **Presidency:** across 1901–present, " + ", ".join(
        f"{g} {fmt_ratio(pr[g])}" for g in pr.index if cp.loc[g, 'Actual years'] > 0) +
        f" of their adult share of time. The Silent Generation held {cp.loc['Silent', 'Actual years']:.1f} years "
        f"against {cp.loc['Silent', 'Expected (adults)']:.1f} expected.")
    jr = cj["Ratio (adults)"]
    out.append("- **Supreme Court:** " + ", ".join(
        f"{g} {fmt_ratio(jr[g])}" for g in jr.index if cj.loc[g, 'Actual seat-years'] > 0) + ".")
    return out


if __name__ == "__main__":
    main()
