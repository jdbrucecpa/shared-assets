"""Generational Power Parity (GPP): one score per year for how closely the
generational make-up of the Senate, the presidency and the Supreme Court
matches the voting-age population.

Usage:  python -I parity.py [CACHE_DIR]    (after build.py)

Per body b and year t:
    D_b(t) = 1/2 * sum_g | seat_share_bg(t) - pop_share_g(t) |
the dissimilarity index: the fraction of seats that would have to change
generational hands for the body to mirror the electorate.
    parity_b(t) = 100 * (1 - D_b(t))
    GPP(t)      = 100 * (1 - mean_b D_b(t))      (Senate, President, Court equally)

Seat shares are time-weighted within the calendar year (actual service dates).
A boundary-free companion: age_gap_b(t) = mean age of office-holders minus mean
age of the voting-age population, in years.
"""
from __future__ import annotations

import json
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
GENS, TODAY = rep.GENS, build.TODAY
BODIES = ["Senate", "President", "Court"]
FIRST, LAST = 1901, TODAY.year


def birth_frac(born: str) -> float:
    if len(born) == 4:
        return int(born) + 0.5
    d = pd.Timestamp(born)
    return d.year + (d.dayofyear - 0.5) / 365.25


def service(spans: list[tuple], generation: str, born: str) -> list[dict]:
    """Per-calendar-year seat-years and age-weighted seat-years for one person."""
    out = []
    bf = birth_frac(born)
    for s, e in spans:
        e = TODAY if pd.isna(e) or e > TODAY else e
        for y in range(max(s.year, FIRST), e.year + 1):
            lo, hi = max(s, pd.Timestamp(y, 1, 1)), min(e, pd.Timestamp(y + 1, 1, 1))
            if hi <= lo:
                continue
            yrs = (hi - lo).days / 365.25
            mid = lo + (hi - lo) / 2
            age = mid.year + (mid.dayofyear - 0.5) / 365.25 - bf
            out.append({"year": y, "generation": generation, "seat_years": yrs, "age_x_years": age * yrs})
    return out


def holders() -> pd.DataFrame:
    pres, _ = build.build_presidents()
    jus = build.build_justices()
    legs = build.load_legislators()
    sen, terms = build.build_senators(legs)
    rows = []
    for body, df in [("President", pres), ("Court", jus)]:
        for _, p in df.iterrows():
            rows += [dict(r, body=body) for r in service(p["_spans"], p.generation, p.born)]
    info = sen.set_index("bioguide")[["generation", "born"]]
    for _, t in terms.iterrows():
        g, b = info.loc[t.bioguide]
        rows += [dict(r, body="Senate") for r in service([(t.start, t.end)], g, b)]
    return pd.DataFrame(rows)


def adult_mean_age(pops: dict[int, pd.Series], min_age) -> pd.Series:
    out = {}
    for y, s in pops.items():
        s = s[s.index >= min_age(y)]
        out[y] = float((s * (s.index + 0.5)).sum() / s.sum())
    return pd.Series(out)


def compute() -> tuple[pd.DataFrame, pd.DataFrame]:
    pops = rep.population()
    adult = rep.shares(pops, rep.voting_age)
    elig = {"Senate": rep.shares(pops, lambda y: 30), "President": rep.shares(pops, lambda y: 35),
            "Court": rep.shares(pops, lambda y: 35)}
    mean_age = adult_mean_age(pops, rep.voting_age)

    h = holders()
    seats = h.pivot_table(index=["year", "body"], columns="generation", values="seat_years", aggfunc="sum",
                          fill_value=0).reindex(columns=GENS, fill_value=0)
    share = seats.div(seats.sum(axis=1), axis=0)
    age = h.groupby(["year", "body"]).apply(lambda d: d.age_x_years.sum() / d.seat_years.sum(), include_groups=False)

    rows = []
    for (y, b), s in share.iterrows():
        if y > LAST:
            continue
        p, pe = adult.loc[y], elig[b].loc[y]
        rows.append({"year": y, "body": b,
                     "dissimilarity": 0.5 * (s - p).abs().sum(),
                     "dissimilarity_eligible": 0.5 * (s - pe).abs().sum(),
                     "holder_mean_age": age.loc[(y, b)], "adult_mean_age": mean_age.loc[y]})
    long = pd.DataFrame(rows)
    long["parity"] = 100 * (1 - long.dissimilarity)
    long["parity_eligible"] = 100 * (1 - long.dissimilarity_eligible)
    long["age_gap"] = long.holder_mean_age - long.adult_mean_age

    wide = long.pivot(index="year", columns="body", values=["parity", "parity_eligible", "age_gap"])
    annual = pd.DataFrame(index=wide.index)
    for b in BODIES:
        annual[f"parity_{b.lower()}"] = wide["parity"][b]
    annual["gpp"] = wide["parity"][BODIES].mean(axis=1)
    annual["gpp_eligible"] = wide["parity_eligible"][BODIES].mean(axis=1)
    annual["gpp_senate_weighted"] = (0.5 * wide["parity"]["Senate"] + 0.25 * wide["parity"]["President"]
                                     + 0.25 * wide["parity"]["Court"])
    for b in BODIES:
        annual[f"age_gap_{b.lower()}"] = wide["age_gap"][b]
    annual["age_gap"] = wide["age_gap"][BODIES].mean(axis=1)
    annual["adult_mean_age"] = mean_age.reindex(annual.index)
    return annual.round(3), long


# ------------------------------------------------------------------ chart
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
SLOTS = ["#257de0", "#f47230", "#00b894"]  # reference categorical slots 1-3


def chart(a: pd.DataFrame, path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), dpi=150, sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2]})
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    x = a.index
    for b, c in zip(BODIES, SLOTS):
        ax1.plot(x, a[f"parity_{b.lower()}"], color=c, lw=1.2, alpha=0.9, label=b)
        ax1.text(x[-1] + 0.8, a[f"parity_{b.lower()}"].iloc[-1], b, color=INK2, fontsize=8, va="center")
    ax1.plot(x, a.gpp, color=INK, lw=2.4, label="GPP (mean of the three)")
    ax1.text(x[-1] + 0.8, a.gpp.iloc[-1], "GPP", color=INK, fontsize=9, va="center", fontweight="bold")
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Parity score (100 = mirrors electorate)", color=INK2, fontsize=9)
    ax1.legend(loc="lower left", frameon=False, fontsize=8, ncol=4)
    ax1.set_title("Generational Power Parity, 1901–%d" % x[-1], loc="left", fontsize=13, color=INK)
    for b, c in zip(BODIES, SLOTS):
        ax2.plot(x, a[f"age_gap_{b.lower()}"], color=c, lw=1.2, alpha=0.9)
    ax2.plot(x, a.age_gap, color=INK, lw=2.4)
    ax2.axhline(0, color=INK2, lw=0.8)
    ax2.set_ylabel("Office-holders' mean age\nminus adults' mean age (yrs)", color=INK2, fontsize=9)
    ax2.set_xlim(x[0], x[-1] + 6)
    fig.text(0.01, 0.01, "Parity = 100 × (1 − dissimilarity index) between seat-time shares and voting-age population "
             "shares across generations. Sources: congress-legislators, FJC, Census.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    annual, long = compute()
    annual.to_csv(OUT / "parity.csv", index_label="year")
    chart(annual, OUT / "parity.png")
    (CACHE / "parity_meta.json").write_text(json.dumps({"years": [int(annual.index.min()), int(annual.index.max())]}))
    print(annual[["gpp", "parity_senate", "parity_president", "parity_court", "age_gap"]].describe().round(1))


if __name__ == "__main__":
    main()
