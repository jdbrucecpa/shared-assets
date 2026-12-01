"""Verification for build.py outputs. Appends a report to summary.md.

Usage:  python -I verify.py [CACHE_DIR]

bioguide.congress.gov sits behind a Cloudflare bot challenge that blocks
automated clients, so the checks use:
  * Presidents: executive.json birthdays vs the bioguide-derived birthdays in
    congress-legislators (for presidents who served in Congress) and vs
    Wikidata P569 (date of birth), for all 22.
  * Justices: judges.csv vs each justice's FJC web page (birth, appointing
    president, start/end of active service), plus Wikidata P569.
  * Senators: 10 random rows (seed 1900) vs Wikidata P569 and Wikidata's
    "position held: United States senator" start/end years.
"""
from __future__ import annotations

import html
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent
CACHE = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / ".cache"
UA = {"User-Agent": "generations-dataset-verifier/1.0 (research; low volume)"}
SENATOR_Q = "Q4416090"  # United States senator
ASSOC_Q, CHIEF_Q, PRES_Q = "Q11144", "Q11147", "Q11696"


def get(url: str) -> bytes:
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if attempt == 5 or e.code not in (429, 500, 502, 503, 504):
                raise
            time.sleep(int(e.headers.get("Retry-After") or 0) or 5 * 2 ** attempt)
        except urllib.error.URLError:
            if attempt == 5:
                raise
            time.sleep(5 * 2 ** attempt)
    raise RuntimeError


def wd_entities(qids: list[str]) -> dict:
    # Special:EntityData is CDN-cached; api.php rate-limits shared egress IPs hard.
    d = CACHE / "wikidata"
    d.mkdir(exist_ok=True)
    out = {}
    for q in qids:
        p = d / f"{q}.json"
        if not p.exists():
            p.write_bytes(get(f"https://www.wikidata.org/wiki/Special:EntityData/{q}.json"))
            time.sleep(1)
        ent = json.loads(p.read_text())["entities"]
        out[q] = next(iter(ent.values()))  # follows redirects
    return out


def wd_births(ent: dict) -> set[str]:
    """All P569 values, as YYYY-MM-DD (day precision) or YYYY."""
    out = set()
    for c in ent.get("claims", {}).get("P569", []):
        v = c["mainsnak"].get("datavalue", {}).get("value")
        if not v:
            continue
        t = v["time"].lstrip("+")
        out.add(t[:10] if v["precision"] >= 11 else t[:4])
    return out


def wd_positions(ent: dict, qids: set[str]) -> list[tuple[str | None, str | None]]:
    spans = []
    for c in ent.get("claims", {}).get("P39", []):
        if c["mainsnak"].get("datavalue", {}).get("value", {}).get("id") not in qids:
            continue
        def q(p):
            try:
                return c["qualifiers"][p][0]["datavalue"]["value"]["time"].lstrip("+")[:4]
            except (KeyError, IndexError):
                return None
        spans.append((q("P580"), q("P582")))
    return spans


def born_matches(ours: str, theirs: set[str]) -> bool:
    if pd.isna(ours):
        return False
    return any(t == ours or (len(ours) == 4 and t[:4] == ours) or (len(t) == 4 and ours[:4] == t)
               for t in theirs)


def fjc_page(nid: str) -> str:
    d = CACHE / "fjc_pages"
    d.mkdir(exist_ok=True)
    p = d / f"{nid}.html"
    if not p.exists():
        p.write_bytes(get(f"https://www.fjc.gov/node/{nid}"))
        time.sleep(0.5)
    t = p.read_text(encoding="utf-8", errors="replace")
    t = re.sub(r"<script.*?</script>|<style.*?</style>", "", t, flags=re.S)
    t = html.unescape(re.sub(r"<[^>]+>", "\n", t))
    return re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n", t))


MONTHS = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July",
                                      "August", "September", "October", "November", "December"], 1)}


def parse_date(s: str) -> str:
    s = s.strip().rstrip(",")
    m = re.match(r"([A-Z][a-z]+) (\d{1,2}), (\d{4})", s)
    if m:
        return f"{m[3]}-{MONTHS[m[1]]:02d}-{int(m[2]):02d}"
    m = re.match(r"(\d{4})", s)
    return m[1] if m else s


def check_justices(jus: pd.DataFrame) -> tuple[list[str], list[str]]:
    probs, rows = [], []
    for _, r in jus.iterrows():
        t = fjc_page(str(r.fjc_nid))
        born = re.search(r"Born ((?:[A-Z][a-z]+ \d{1,2}, )?\d{4})", t)
        page_born = parse_date(born[1]) if born else None
        # only the Supreme Court paragraphs
        sc = re.findall(r"(?:Associate|Chief) Justice, Supreme Court of the United States\n(.*?)\n", t)
        presidents = [re.search(r"(?:Nominated|Received a recess appointment) (?:by|from) (.*?)(?: on|,)", p)
                      for p in sc]
        presidents = [p[1] for p in presidents if p]
        ends = []
        for p in sc:
            for pat in [r"(?:Assumed senior status|Retired from active service|Retired)[^.]*? on ([A-Z][a-z]+ \d{1,2}, \d{4})",
                        r"Service terminated on ([A-Z][a-z]+ \d{1,2}, \d{4})"]:
                m = re.search(pat, p)
                if m:
                    ends.append(parse_date(m[1]))
                    break
        page_end = None if len(ends) < len(sc) else max(ends)[:4]
        issues = []
        if page_born != r.born:
            issues.append(f"born CSV {r.born} vs page {page_born}")
        if "; ".join(presidents) != r.appointing_president:
            issues.append(f"appointing CSV '{r.appointing_president}' vs page '{'; '.join(presidents)}'")
        ours_end = None if pd.isna(r.end_year) else str(int(r.end_year))
        if page_end != ours_end:
            issues.append(f"active-service end CSV {ours_end} vs page {page_end}")
        if issues:
            probs.append(f"- {r['name']}: " + "; ".join(issues))
        rows.append(r["name"])
    return probs, rows


def wikidata_holders(*positions: str) -> pd.DataFrame:
    vals = " ".join(f"wd:{p}" for p in positions)
    q = f"""SELECT ?p ?pLabel ?dob ?bg WHERE {{
      ?p p:P39/ps:P39 ?pos . VALUES ?pos {{ {vals} }}
      OPTIONAL {{ ?p wdt:P569 ?dob }} OPTIONAL {{ ?p wdt:P1157 ?bg }}
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }} }}"""
    d = json.loads(get("https://query.wikidata.org/sparql?format=json&query=" + urllib.parse.quote(q)))
    rows = [{"qid": b["p"]["value"].rsplit("/", 1)[1], "label": b["pLabel"]["value"],
             "dob": b.get("dob", {}).get("value", "")[:10], "bioguide": b.get("bg", {}).get("value")}
            for b in d["results"]["bindings"]]
    return pd.DataFrame(rows)


def match(wd: pd.DataFrame, name: str, qid=None, bioguide=None) -> pd.DataFrame:
    """Candidate Wikidata rows for a person: by QID, then bioguide ID, then first+last name."""
    if isinstance(qid, str) and (wd.qid == qid).any():
        return wd[wd.qid == qid]
    if isinstance(bioguide, str) and (wd.bioguide == bioguide).any():
        return wd[wd.bioguide == bioguide]
    toks = norm(name).split()
    lab = wd.label.map(lambda x: norm(x).split())
    c = wd[lab.map(lambda t: bool(t) and t[-1] == toks[-1])]
    if c.qid.nunique() > 1:
        c2 = c[c.label.map(lambda x: norm(x).split()[0]) == toks[0]]
        c = c2 if not c2.empty else c
    return c


def norm(s: str) -> str:
    s = re.sub(r"[^a-z ]", "", s.lower())
    return " ".join(t for t in s.split() if t not in {"jr", "sr", "ii", "iii"})


def main() -> None:
    pres = pd.read_csv(OUT / "presidents.csv", dtype={"born": str})
    jus = pd.read_csv(OUT / "justices.csv", dtype={"born": str, "fjc_nid": str})
    sen = pd.read_csv(OUT / "senators.csv", dtype={"born": str})
    meta = json.loads((CACHE / "meta.json").read_text())
    report = ["## Verification", ""]

    # --- missing birthdates
    report += ["### Missing birthdates", ""]
    for label, df in [("presidents", pres), ("justices", jus), ("senators", sen)]:
        miss = df[df.born.isna()]
        report.append(f"- {label}: {len(miss)} missing"
                      + ("" if miss.empty else " — " + ", ".join(
                          f"{r['name']} ({r.get('state', '')}, {r.start_year}–{'' if pd.isna(r.end_year) else int(r.end_year)})"
                          for _, r in miss.iterrows())))
    yo = jus[jus.born.str.len() == 4]
    report.append(f"- justices with year-only birthdates (FJC withholds month/day for living judges): "
                  f"{len(yo)} — {', '.join(yo.name)}. Generation needs only the year, so tagging is unaffected.")
    report.append("")

    # --- sanity checks
    pm = meta["pres_meta"]
    report += ["### Sanity checks", "",
               f"- executive.json, all time: {pm['people_all_time']} people, {pm['presidencies_all_time']} "
               f"presidencies (non-consecutive terms counted separately). Expected 45 people / 47 presidencies "
               f"through Trump's 2nd term — the brief's \"46 presidencies\" is off by one (Biden was the 46th, "
               f"Trump's second term is the 47th). {'OK' if (pm['people_all_time'], pm['presidencies_all_time']) == (45, 47) else 'MISMATCH'}.",
               f"- Presidents serving on/after 1900: {len(pres)} people (McKinley through Trump).",
               f"- Current Court: {meta['current_court']} justices {'OK' if meta['current_court'] == 9 else 'MISMATCH'}.",
               f"- Current Senate: {meta['current_senate']} serving senators "
               f"{'OK' if meta['current_senate'] == 100 else '(check vacancies)'}.", ""]

    # --- presidents
    legs = []
    for f in ["legislators-historical.json", "legislators-current.json"]:
        legs += json.loads((CACHE / f).read_text())
    bg = {p["id"]["bioguide"]: p.get("bio", {}).get("birthday") for p in legs}
    wdp = wikidata_holders(PRES_Q)
    probs = []
    n_bg = 0
    for _, r in pres.iterrows():
        issues = []
        if pd.notna(r.bioguide) and r.bioguide in bg:
            n_bg += 1
            if bg[r.bioguide] != r.born:
                issues.append(f"bioguide-derived {bg[r.bioguide]}")
        cands = match(wdp, r["name"], r.wikidata, r.bioguide)
        wd = set(cands.dob)
        if cands.qid.nunique() != 1:
            issues.append(f"ambiguous/no Wikidata match ({cands.label.unique().tolist()})")
        elif not born_matches(r.born, wd):
            issues.append(f"Wikidata {sorted(wd)}")
        if issues:
            probs.append(f"- {r['name']} (ours {r.born}): " + "; ".join(issues))
    report += ["### Presidents (all 22)", "",
               f"Birthdates checked against Wikidata P569 (all 22, matched by QID, bioguide ID or name) and against the bioguide-derived congress-legislators "
               f"record for the {n_bg} who also served in Congress.", ""]
    report += probs or ["No discrepancies."]
    report.append("")

    # --- justices
    fj_probs, _ = check_justices(jus)
    wdj = wikidata_holders(ASSOC_Q, CHIEF_Q)
    wd_probs = []
    for _, r in jus.iterrows():
        cands = match(wdj, r["name"])
        if cands.qid.nunique() > 1:  # the two John Marshall Harlans: narrow by "II" in the label
            ii = cands.label.str.endswith(" II")
            cands = cands[ii] if r["name"].endswith(" II") else cands[~ii]
        if cands.qid.nunique() > 1:
            wd_probs.append(f"- {r['name']}: ambiguous Wikidata match {cands.label.unique().tolist()}")
            continue
        if cands.empty:
            wd_probs.append(f"- {r['name']}: not found in Wikidata SCOTUS query")
            continue
        dobs = set(cands.dob)
        if not born_matches(r.born, dobs):
            wd_probs.append(f"- {r['name']} (ours {r.born}): Wikidata {sorted(dobs)}")
    report += ["### Justices (all 68)", "",
               "judges.csv vs each justice's FJC page (birth date, appointing president(s), end of active "
               "service), and birth date vs Wikidata.", "", "**FJC page vs CSV:**", ""]
    report += fj_probs or ["No discrepancies."]
    report += ["", "**Wikidata:**", ""]
    report += wd_probs or ["No discrepancies."]
    report.append("")

    # --- senators
    sample = sen.sample(10, random_state=1900)
    ents = wd_entities(sample.wikidata.dropna().tolist())
    lines = ["| Senator | State | Born (ours) | Born (Wikidata) | Service (ours) | Senate service (Wikidata P39) | Result |",
             "|---|---|---|---|---|---|---|"]
    for _, r in sample.iterrows():
        e = ents.get(r.wikidata, {})
        wd = wd_births(e)
        spans = wd_positions(e, {SENATOR_Q})
        ours_span = f"{r.start_year}–{'' if pd.isna(r.end_year) else int(r.end_year)}"
        wd_span = ", ".join(f"{a or '?'}–{b or ''}" for a, b in sorted(spans, key=lambda s: s[0] or "")) or "n/a"
        ok_b = born_matches(r.born, wd)
        starts = [int(a) for a, _ in spans if a]
        ends = [int(b) for _, b in spans if b]
        ok_s = not spans or (starts and min(starts) == r.start_year and
                             (pd.isna(r.end_year) or (ends and max(ends) == int(r.end_year))))
        res = "OK" if ok_b and ok_s else ("birth mismatch" if not ok_b else "service-year mismatch")
        lines.append(f"| {r['name']} | {r.state} | {r.born} | {', '.join(sorted(wd)) or 'n/a'} | {ours_span} | {wd_span} | {res} |")
    report += ["### Senators (10 random, seed 1900)", "",
               "Birth dates in senators.csv come straight from congress-legislators, which is itself compiled "
               "from bioguide; the independent check here is Wikidata.", ""] + lines + [""]

    # --- final counts
    report += ["### Final row counts", ""]
    for f, df in [("presidents.csv", pres), ("justices.csv", jus), ("senators.csv", sen)]:
        report.append(f"- {f}: {len(df)}")
        print(f, len(df))

    s = (OUT / "summary.md").read_text()
    s = s.split("<!-- NOTES -->")[0] + "<!-- NOTES -->\n" + "\n".join(report) + "\n"
    (OUT / "summary.md").write_text(s)
    print("\n".join(report))


if __name__ == "__main__":
    main()
