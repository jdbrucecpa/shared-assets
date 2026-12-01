"""Build generation-tagged datasets of U.S. presidents, Supreme Court justices
and senators who served from 1900 to the present.

Usage:  python -I build.py [CACHE_DIR]

Sources (downloaded into CACHE_DIR if absent):
  * unitedstates/congress-legislators: legislators-historical.json,
    legislators-current.json, executive.json
  * Federal Judicial Center, Biographical Directory of Article III Federal
    Judges, judges.csv export
"""
from __future__ import annotations

import json
import sys
import urllib.request
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parent
CACHE = Path(sys.argv[1]) if len(sys.argv) > 1 and __name__ == "__main__" else OUT / ".cache"
CUTOFF = pd.Timestamp("1900-01-01")
TODAY = pd.Timestamp(date.today())

# theunitedstates.io is a CNAME for this GitHub Pages host; the vanity domain
# was resetting connections when this was built, so use the canonical host.
CL_BASE = "https://unitedstates.github.io/congress-legislators/"
SOURCES = {
    "legislators-historical.json": CL_BASE + "legislators-historical.json",
    "legislators-current.json": CL_BASE + "legislators-current.json",
    "executive.json": CL_BASE + "executive.json",
    "judges.csv": "https://www.fjc.gov/sites/default/files/history/judges.csv",
}

# (name, first birth year, last birth year). Strauss–Howe through 1900, Pew after.
# Transcendental is added because one 1900-era senator (Pettus, b. 1821)
# predates the requested Gilded start year.
GENERATIONS = [
    ("Transcendental", 1792, 1821),
    ("Gilded", 1822, 1842),
    ("Progressive", 1843, 1859),
    ("Missionary", 1860, 1882),
    ("Lost", 1883, 1900),
    ("Greatest", 1901, 1927),
    ("Silent", 1928, 1945),
    ("Boomer", 1946, 1964),
    ("Gen X", 1965, 1980),
    ("Millennial", 1981, 1996),
    ("Gen Z", 1997, 2100),
]
GEN_ORDER = [g[0] for g in GENERATIONS] + ["Unknown"]


def generation(y) -> str:
    if pd.isna(y):
        return "Unknown"
    for name, lo, hi in GENERATIONS:
        if lo <= y <= hi:
            return name
    return "Unknown"


def jones(y):
    if pd.isna(y):
        return pd.NA
    return 1954 <= y <= 1965


def full_name(n: dict) -> str:
    s = " ".join(x for x in [n.get("first"), n.get("middle"), n.get("last")] if x)
    return s + (f", {n['suffix']}" if n.get("suffix") else "")


def fetch() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    for fname, url in SOURCES.items():
        p = CACHE / fname
        if not p.exists():
            print(f"downloading {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "generations-dataset/1.0"})
            with urllib.request.urlopen(req) as r:
                p.write_bytes(r.read())


def tag(df: pd.DataFrame) -> pd.DataFrame:
    # `born` is an ISO date string, or just a year where the source gives only that
    df["birth_year"] = df["born"].str[:4].astype("Int64")
    df["generation"] = df["birth_year"].map(generation)
    df["jones"] = df["birth_year"].map(jones).astype("boolean")
    return df


# ---------------------------------------------------------------- presidents
def build_presidents(cutoff: pd.Timestamp = CUTOFF) -> tuple[pd.DataFrame, dict]:
    ex = json.loads((CACHE / "executive.json").read_text())
    rows, all_people, presidencies = [], 0, 0
    for p in ex:
        terms = [t for t in p["terms"] if t["type"] == "prez"]
        if not terms:
            continue
        all_people += 1
        # a presidency = a run of consecutive terms (Cleveland and Trump have 2)
        terms.sort(key=lambda t: t["start"])
        runs = 1 + sum(1 for a, b in zip(terms, terms[1:]) if a["end"] != b["start"])
        presidencies += runs
        if max(pd.Timestamp(t["end"]) for t in terms) < cutoff:
            continue
        start = pd.Timestamp(terms[0]["start"])
        end = pd.Timestamp(terms[-1]["end"])
        serving = end > TODAY
        n = p["name"]
        rows.append({
            "name": full_name(n),
            "born": p["bio"].get("birthday"),
            "start_year": start.year,
            "end_year": pd.NA if serving else end.year,
            "serving": serving,
            "party": terms[-1].get("party"),
            "presidencies": runs,
            "bioguide": p["id"].get("bioguide"),
            "wikidata": p["id"].get("wikidata"),
            "_spans": [(pd.Timestamp(t["start"]), pd.Timestamp(t["end"])) for t in terms],
        })
    df = tag(pd.DataFrame(rows)).sort_values("start_year").reset_index(drop=True)
    return df, {"people_all_time": all_people, "presidencies_all_time": presidencies}


# ------------------------------------------------------------------ justices
def build_justices(cutoff: pd.Timestamp = CUTOFF) -> pd.DataFrame:
    j = pd.read_csv(CACHE / "judges.csv", dtype=str, encoding="latin-1")
    rows = []
    for _, r in j.iterrows():
        apps = []
        for i in range(1, 7):
            if str(r.get(f"Court Name ({i})", "")).strip() != "Supreme Court of the United States":
                continue
            began = min(pd.to_datetime([r[f"Commission Date ({i})"],
                                        r[f"Recess Appointment Date ({i})"]],
                                       errors="coerce").dropna())
            # FJC keeps retired justices in office (28 U.S.C. 371) until death and
            # records retirement as "Senior Status Date"; active service ends at
            # whichever comes first.
            ended = pd.to_datetime([r[f"Senior Status Date ({i})"], r[f"Termination Date ({i})"]],
                                   errors="coerce").dropna()
            ended = ended.min() if len(ended) else pd.NaT
            apps.append({"title": r[f"Appointment Title ({i})"],
                         "president": r[f"Appointing President ({i})"],
                         "start": began, "end": ended})
        if not apps:
            continue
        apps.sort(key=lambda a: a["start"])
        serving = pd.isna(apps[-1]["end"])
        last_end = apps[-1]["end"]
        if not serving and last_end < cutoff:
            continue
        name = " ".join(x for x in [r["First Name"], r["Middle Name"], r["Last Name"]]
                        if isinstance(x, str) and x.strip())
        suf = r["Suffix"].strip() if isinstance(r["Suffix"], str) else ""
        if suf:
            name += f", {suf}"
        # FJC publishes only the birth year for living judges
        born = None
        if pd.notna(r["Birth Year"]):
            born = r["Birth Year"].strip()
            if pd.notna(r["Birth Month"]) and pd.notna(r["Birth Day"]):
                born = f"{born}-{int(r['Birth Month']):02d}-{int(r['Birth Day']):02d}"
        rows.append({
            "name": name,
            "born": born,
            "start_year": apps[0]["start"].year,
            "end_year": pd.NA if serving else last_end.year,
            "serving": serving,
            "appointing_president": "; ".join(a["president"] for a in apps),
            "roles": "; ".join(f"{a['title']} {a['start'].year}–{'' if pd.isna(a['end']) else a['end'].year}"
                               for a in apps),
            "fjc_nid": r["nid"],
            "_spans": [(a["start"], a["end"]) for a in apps],
        })
    df = pd.DataFrame(rows)
    # FJC lists both John Marshall Harlans under the same name; use the conventional "II".
    dup = (df.name == "John Marshall Harlan") & (df.born.str[:4] == "1899")
    df.loc[dup, "name"] = "John Marshall Harlan II"
    return tag(df).sort_values(["start_year", "name"]).reset_index(drop=True)


# ------------------------------------------------------------------ senators
def load_legislators() -> list[dict]:
    out = []
    for f in ["legislators-historical.json", "legislators-current.json"]:
        out += json.loads((CACHE / f).read_text())
    return out


def build_senators(legs: list[dict], cutoff: pd.Timestamp = CUTOFF) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, terms_rows = [], []
    for p in legs:
        terms = [t for t in p["terms"] if t["type"] == "sen"]
        if not terms or max(pd.Timestamp(t["end"]) for t in terms) < cutoff:
            continue
        terms.sort(key=lambda t: t["start"])
        bid = p["id"]["bioguide"]
        bday = p.get("bio", {}).get("birthday")
        born = bday or None
        n = p["name"]
        name = n.get("official_full") or full_name(n)
        end = pd.Timestamp(terms[-1]["end"])
        serving = end > TODAY and pd.Timestamp(terms[-1]["start"]) <= TODAY
        parties = list(dict.fromkeys(t.get("party") for t in terms if t.get("party")))
        states = list(dict.fromkeys(t["state"] for t in terms))
        rows.append({
            "name": name,
            "born": born,
            "start_year": pd.Timestamp(terms[0]["start"]).year,
            "end_year": pd.NA if serving else end.year,
            "serving": serving,
            "party": terms[-1].get("party"),
            "all_parties": "; ".join(parties),
            "state": "; ".join(states),
            "appointed": any(t.get("how") == "appointment" for t in terms),
            "gender": p.get("bio", {}).get("gender"),
            "bioguide": bid,
            "wikidata": p["id"].get("wikidata"),
        })
        for t in terms:
            terms_rows.append({"bioguide": bid, "seat": (t["state"], t["class"]),
                               "start": pd.Timestamp(t["start"]), "end": pd.Timestamp(t["end"])})
    df = tag(pd.DataFrame(rows)).sort_values(["start_year", "name"]).reset_index(drop=True)
    return df, pd.DataFrame(terms_rows)


def congress_start(n: int) -> pd.Timestamp:
    if n <= 73:  # March 4 of odd years through the 73rd (1933)
        return pd.Timestamp(1789 + 2 * (n - 1), 3, 4)
    return pd.Timestamp(1789 + 2 * (n - 1), 1, 3)  # 20th Amendment


def senate_by_congress(sen: pd.DataFrame, terms: pd.DataFrame) -> pd.DataFrame:
    gen = sen.set_index("bioguide")["generation"]
    out = []
    n = 57
    while congress_start(n) <= TODAY:
        d = congress_start(n)
        # Term dates in congress-legislators follow actual service (first session
        # convening, March 3 ends), so a single-day snapshot misses seats. Instead
        # take the first holder of each seat (state, class) during this Congress.
        nxt = congress_start(n + 1)
        live = terms[(terms.start < nxt) & (terms.end > d + pd.Timedelta(days=1))]
        sitting = live.sort_values("start").drop_duplicates("seat").bioguide.unique()
        counts = gen.loc[sitting].value_counts()
        row = {"congress": n, "start": d.date().isoformat(), "seated": len(sitting)}
        row.update({g: int(counts.get(g, 0)) for g in GEN_ORDER})
        out.append(row)
        n += 1
    return pd.DataFrame(out)


# ------------------------------------------------------------------- summary
def counts_table(dfs: dict[str, pd.DataFrame]) -> str:
    t = pd.DataFrame({k: v["generation"].value_counts() for k, v in dfs.items()})
    t = t.reindex([g for g in GEN_ORDER if g in t.index]).fillna(0).astype(int)
    t.loc["**Total**"] = t.sum()
    jones_row = {k: int(v["jones"].fillna(False).sum()) for k, v in dfs.items()}
    t.loc["*Jones (1954–65, overlaps Boomer/X)*"] = pd.Series(jones_row)
    return t.to_markdown()


def firsts_lasts(df: pd.DataFrame, body: str) -> str:
    lines = [f"**{body}**", "", "| Generation | First to take office | Last to take office | Last to leave |",
             "|---|---|---|---|"]
    for g in GEN_ORDER:
        sub = df[df.generation == g]
        if sub.empty or g == "Unknown":
            continue
        first = sub.sort_values(["start_year", "born"]).iloc[0]
        latest = sub.sort_values(["start_year", "born"]).iloc[-1]
        still = sub[sub.serving]
        if len(still):
            last = f"*{len(still)} still serving*"
        else:
            ly = sub.end_year.max()
            last = ", ".join(f"{r['name']} ({ly})" for _, r in sub[sub.end_year == ly].iterrows())
        lines.append(f"| {g} | {first['name']} ({first.start_year}) | "
                     f"{latest['name']} ({latest.start_year}) | {last} |")
    return "\n".join(lines)


def ordinal(n: int) -> str:
    n = int(n)
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def thresholds(comp: pd.DataFrame) -> str:
    gens = [g for g in GEN_ORDER if g != "Unknown" and comp[g].sum() > 0]
    known = comp[gens].sum(axis=1)
    lines = ["| Generation | Peak share (Congress) | First plurality | First majority |", "|---|---|---|---|"]
    for g in gens:
        share = comp[g] / known
        leader = comp[gens].idxmax(axis=1)
        # plurality = strictly largest generation; ties noted
        maxv = comp[gens].max(axis=1)
        is_plur = (comp[g] == maxv) & ((comp[gens] == maxv.values[:, None]).sum(axis=1) == 1)
        _ = leader
        plur = comp[is_plur]
        maj = comp[share > 0.5]
        pk = share.idxmax()

        def fmt(x):
            if x.empty:
                return "—"
            r = x.iloc[0]
            if r["congress"] == comp.congress.min():
                return f"already at {r['start'][:4]} ({ordinal(r['congress'])})"
            return f"{r['start'][:4]} ({ordinal(r['congress'])})"
        lines.append(f"| {g} | {share.max():.0%} ({ordinal(comp.loc[pk, 'congress'])}, {comp.loc[pk, 'start'][:4]}) "
                     f"| {fmt(plur)} | {fmt(maj)} |")
    return "\n".join(lines)


def comp_share_table(comp: pd.DataFrame) -> str:
    gens = [g for g in GEN_ORDER if comp[g].sum() > 0]
    t = comp[["congress", "start", "seated"]].copy()
    known = comp[[g for g in gens if g != "Unknown"]].sum(axis=1)
    for g in gens:
        if g == "Unknown":
            t[g] = comp[g]
        else:
            t[g] = (100 * comp[g] / known).round(0).astype(int).astype(str) + "%"
            t.loc[comp[g] == 0, g] = "·"
    return t.to_markdown(index=False)


def chart(comp: pd.DataFrame, path: Path) -> None:
    gens = [g for g in GEN_ORDER if g != "Unknown" and comp[g].sum() > 0]
    share = comp[gens].div(comp[gens].sum(axis=1), axis=0) * 100
    x = pd.to_datetime(comp["start"]).dt.year
    palette = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#b07aa1", "#9c755f", "#ff9da7",
               "#76b7b2", "#edc948", "#17becf", "#bab0ac"][:len(gens)]
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=150)
    ax.stackplot(x, share.T.values, labels=gens, colors=palette, alpha=0.9, edgecolor="white", linewidth=0.4)
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of seated senators (%)")
    ax.set_title(f"U.S. Senate by generation, at the start of each Congress (57th–{ordinal(comp.congress.max())})",
                 loc="left", fontsize=13)
    sec = ax.secondary_xaxis("top", functions=(lambda y: (y - 1789) / 2 + 1, lambda c: 1789 + 2 * (c - 1)))
    sec.set_xlabel("Congress")
    for spine in ("right",):
        ax.spines[spine].set_visible(False)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, reverse=True)
    # label each band at its peak
    cum = share.cumsum(axis=1)
    for g in gens:
        i = share[g].idxmax()
        if share[g][i] >= 12:
            ha, xi = "center", x[i]
            if i == 0:
                ha, xi = "left", x[i] + 0.5
            elif i == len(x) - 1:
                ha, xi = "right", x[i] - 0.5
            ax.text(xi, cum[g][i] - share[g][i] / 2, g, ha=ha, va="center", fontsize=9,
                    color="#1a1a1a", fontweight="bold")
    ax.axhline(50, color="#1a1a1a", lw=0.7, ls=(0, (4, 3)), alpha=0.5)
    ax.text(x.min() + 0.5, 51, "50%", color="#1a1a1a", fontsize=8, va="bottom", alpha=0.7)
    fig.text(0.01, 0.01, "Sources: unitedstates/congress-legislators; generations by birth year "
             "(Strauss–Howe pre-1901, Pew after).", fontsize=8, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def share_of(comp: pd.DataFrame, g: str) -> pd.Series:
    known = comp[[x for x in GEN_ORDER if x != "Unknown"]].sum(axis=1)
    return comp[g] / known


def findings(pres, jus, sen, terms, comp) -> str:
    out = []
    pc, jc, sc = (d.generation.value_counts() for d in (pres, jus, sen))
    silent_p = pres[pres.generation == "Silent"]
    boom_before = pres[(pres.generation == "Boomer") & (pres.start_year < silent_p.start_year.min())]
    out.append(
        f"- **The Silent Generation was skipped, then came back.** {int(pc.get('Silent', 0))} president "
        f"({', '.join(silent_p.name)}) against {int(jc.get('Silent', 0))} justices and {int(sc.get('Silent', 0))} "
        f"senators. The White House went straight from the Greatest Generation (G.H.W. Bush) to Boomers in 1993; "
        f"{len(boom_before)} Boomer presidents served before the first Silent one took office in "
        f"{silent_p.start_year.min()}. No other post-1900 generation reached the presidency after its successor.")
    b46 = pres[pres.born.str[:4] == "1946"].sort_values("born")
    if len(b46) >= 3:
        span = (pd.Timestamp(b46.born.iloc[-1]) - pd.Timestamp(b46.born.iloc[0])).days
        out.append(f"- **Three presidents born within {span} days.** "
                   f"{', '.join(f'{n} ({d})' for n, d in zip(b46.name, b46.born))}: the very first Boomer "
                   f"birth cohort supplied three of the four Boomer presidents.")
    gx_j = jus[(jus.generation == "Gen X")]
    out.append(f"- **Gen X runs on the Court, not the ballot.** {len(gx_j)} of 9 sitting justices are Gen X, "
               f"zero presidents are, and Gen X is {comp.iloc[-1]['Gen X']} of {comp.iloc[-1].seated} senators "
               f"at the start of the {ordinal(comp.congress.iloc[-1])} Congress, never a plurality. The Senate's "
               f"first Gen X member arrived in "
               f"{sen[sen.generation == 'Gen X'].start_year.min()}; Boomers needed "
               f"{int(comp[share_of(comp, 'Boomer') > 0.5].start.iloc[0][:4]) - sen[sen.generation == 'Boomer'].start_year.min()}"
               f" years from their first senator to a majority.")
    gens = [g for g in GEN_ORDER if g != "Unknown"]
    share = comp[gens].div(comp[gens].sum(axis=1), axis=0)
    top = share.max().idxmax()
    out.append(f"- **Peak dominance was a century ago.** The {top} Generation held "
               f"{share[top].max():.0%} of the Senate in {comp.loc[share[top].idxmax(), 'start'][:4]}, the most "
               f"any generation has managed. Boomers have peaked at {share['Boomer'].max():.0%}, Silent at "
               f"{share['Silent'].max():.0%}, Greatest at {share['Greatest'].max():.0%}.")
    gil = sen[sen.generation == "Gilded"].sort_values("end_year")
    gg, prev = gil.iloc[-1], gil.iloc[-2]
    first_woman = sen[sen.gender == "F"].sort_values("start_year").iloc[0]
    days = (terms[terms.bioguide == gg.bioguide].end - terms[terms.bioguide == gg.bioguide].start).dt.days.sum()
    if first_woman.bioguide == gg.bioguide:
        out.append(f"- **The last Gilded senator was the first woman senator.** {gg['name']} (born {gg.born}) "
                   f"was appointed at {gg.start_year - int(gg.born[:4])} in {gg.start_year}; the appointment lasted "
                   f"{days} days. The previous Gilded senator to leave was {prev['name']} in {prev.end_year}.")
    lj = jus[jus.generation == "Lost"].sort_values("end_year").iloc[-1]
    gj = jus[jus.generation == "Greatest"].sort_values("end_year").iloc[-1]
    lp = pres[pres.generation == "Lost"].end_year.max()
    gp = pres[pres.generation == "Greatest"].end_year.max()
    out.append(f"- **Justices outlast their generation's politicians.** {lj['name']} (Lost) sat until "
               f"{lj.end_year}, {lj.end_year - lp} years after the last Lost-generation president left; "
               f"{gj['name']} (Greatest) sat until {gj.end_year}, {gj.end_year - gp} years after the last "
               f"Greatest-generation president.")
    jp = pres[pres.jones.fillna(False)]
    out.append(f"- **Generation Jones** (1954–65) has {len(jp)} president ({', '.join(jp.name)}), "
               f"{int(jus.jones.fillna(False).sum())} justices "
               f"({', '.join(jus[jus.jones.fillna(False)].name)}) and {int(sen.jones.fillna(False).sum())} senators. "
               f"Pew files Obama as a Boomer; under Jones he is the only one in the White House.")
    return "\n".join(out)


def main() -> None:
    fetch()
    pres, pres_meta = build_presidents()
    jus = build_justices()
    legs = load_legislators()
    sen, terms = build_senators(legs)
    comp = senate_by_congress(sen, terms)

    cols = ["name", "born", "birth_year", "generation", "jones", "start_year", "end_year"]
    pres[cols + ["serving", "party", "presidencies", "bioguide", "wikidata"]].to_csv(OUT / "presidents.csv", index=False)
    jus[cols + ["serving", "appointing_president", "roles", "fjc_nid"]].to_csv(OUT / "justices.csv", index=False)
    sen[cols + ["serving", "party", "all_parties", "state", "appointed", "gender", "bioguide", "wikidata"]].to_csv(
        OUT / "senators.csv", index=False)
    comp.to_csv(OUT / "senate_by_congress.csv", index=False)
    chart(comp, OUT / "senate_generations.png")

    # pickle intermediates for summary/verify scripts
    meta = {"pres_meta": pres_meta, "current_court": int(jus.serving.sum()),
            "current_senate": int(sen.serving.sum())}
    (CACHE / "meta.json").write_text(json.dumps(meta))

    summary = [
        "# Generations in the White House, the Court and the Senate, 1900–present", "",
        f"_Built {TODAY.date()} by `build.py`. Generations by birth year: Strauss–Howe through 1900 "
        "(Transcendental 1792–1821, Gilded 1822–42, Progressive 1843–59, Missionary 1860–82, Lost 1883–1900), "
        "Pew from 1901 (Greatest 1901–27, Silent 1928–45, Boomer 1946–64, Gen X 1965–80, "
        "Millennial 1981–96, Gen Z 1997+). `jones` = born 1954–1965._", "",
        "## Counts by generation", "", counts_table({"Presidents": pres, "Justices": jus, "Senators": sen}), "",
        "## Senate: generation share at the start of each Congress", "",
        "Snapshot = the first holder of each Senate seat (state + class) during the Congress, i.e. "
        "who held or first filled each seat as the Congress opened (March 4 through the 73rd, January 3 "
        "from the 74th). This is needed because congress-legislators dates terms by actual service "
        "(first-session convening), not the constitutional term start. Shares exclude unknown "
        "birthdates; `seated` is the raw headcount (90 for 45 states in 1901, 96 from 1912, 100 from 1959).", "",
        comp_share_table(comp), "",
        "### When each generation first led", "",
        "Plurality = strictly the largest generation in the snapshot; majority = over 50% of seated senators "
        "with known birthdates.", "",
        thresholds(comp), "",
        "![Senate generational share](senate_generations.png)", "",
        "## Firsts and lasts", "",
        "Scope is people who served on or after 1900-01-01, so the first Gilded/Progressive senators listed "
        "are the earliest-entering among those still around in 1900, not their generation's true firsts.", "",
        firsts_lasts(pres, "Presidents"), "", firsts_lasts(jus, "Supreme Court"), "",
        firsts_lasts(sen, "Senate"), "",
        "## Surprises", "", findings(pres, jus, sen, terms, comp), "",
        "## Notes on sources", "",
        "- Senators and presidents: unitedstates/congress-legislators (fetched from unitedstates.github.io, the "
        "host behind theunitedstates.io, whose vanity domain was resetting connections). Data current through the "
        "source's latest commit, e.g. it records Lindsey Graham leaving in July 2026 and Darline Graham's appointment.",
        "- Justices: FJC Biographical Directory `judges.csv`. FJC treats retired justices as still holding office "
        "until death (\"senior status\"), so `end_year` here is the end of *active* service (retirement, "
        "resignation or death), not FJC's termination date. Recess appointments start at the recess commission.",
        "- `start_year`/`end_year` are the person's first and last year in that office (including pre-1900 "
        "service); `end_year` is blank while serving. Senators who served non-consecutive stints have one row.",
        "- No Wikipedia scraping. bioguide.congress.gov blocks automated clients (Cloudflare challenge), so "
        "spot checks use the bioguide-derived congress-legislators fields, FJC pages and Wikidata (structured data).",
        "",
        "<!-- NOTES -->",
    ]
    (OUT / "summary.md").write_text("\n".join(summary))
    for f in ["presidents.csv", "justices.csv", "senators.csv"]:
        print(f, len(pd.read_csv(OUT / f)))


if __name__ == "__main__":
    main()
