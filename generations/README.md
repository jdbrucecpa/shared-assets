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
| `representation.md` | Over/under-representation of each generation vs. its population share (Senate, presidency, Court) |
| `representation.csv` | Long form: body × period × generation, seat share, population shares, ratios |
| `population_shares_voting_age.csv` | Generation shares of the voting-age population, 1900–present (Census) |
| `representation_*.png` | Heatmap, small multiples, and life-cycle charts |
| `parity.csv`, `parity.png` | Generational Power Parity score per year (overall, per body, variants, age gap) |
| `outcomes.csv` | Annual prosperity, productivity and well-being series used for comparison |
| `parity_outcomes.md` | Does parity line up with good times? Tests, terciles, robustness |
| `parity_good_times.png`, `parity_outcomes_scatter.png` | Charts for the above |
| `parity_politics.md` | Parity vs. presidential/congressional approval, trust in government, confidence in the branches |
| `politics.csv`, `politics_tests.csv` | Annual approval/trust/confidence series and the test results |
| `parity_politics.png`, `parity_presidencies.png` | Charts for the above |
| `lifetime.md`, `lifetime.csv`, `lifetime.png` | All-time office-holders per generation vs. how many of that generation ever lived here; era-adjusted lifetime index |

Rebuild (downloads sources into `.cache/`, then checks against FJC pages and Wikidata):

```sh
pip install pandas matplotlib tabulate xlrd openpyxl statsmodels lxml
python -I build.py && python -I verify.py && python -I representation.py \
  && python -I parity.py && python -I outcomes.py && python -I politics.py \
  && python -I lifetime.py
```
