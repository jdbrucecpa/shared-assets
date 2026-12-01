# Generations in U.S. government, 1900–present

Presidents, Supreme Court justices and senators who served on or after 1900-01-01,
tagged by birth-year generation (Strauss–Howe through 1900, Pew from 1901) plus a
`jones` flag for births 1954–1965.

| File | Contents |
|---|---|
| `presidents.csv`, `justices.csv`, `senators.csv` | One row per person |
| `senate_by_congress.csv` | Senate headcount by generation, 57th Congress onward |
| `senate_generations.png` | Stacked-area chart of the same |
| `summary.md` | Counts, Senate shares and thresholds, firsts/lasts, surprises, verification |

Rebuild (downloads sources into `.cache/`, then checks against FJC pages and Wikidata):

```sh
pip install pandas matplotlib tabulate
python -I build.py && python -I verify.py
```
