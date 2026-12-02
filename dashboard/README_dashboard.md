# Dashboard

Quarto dashboard for "Does Policy Uncertainty Move Renewable Generation?". Same layout as the course reference repo:
`dashboard/_quarto.yml` (writes to `../docs`), `dashboard/index.qmd`, `dashboard/dashboard-theme.scss`.

## Before the first render
1. In `index.qmd`, replace `REPO-NAME` (two places, in `nav-buttons`) with the name of your repository.
2. Make sure `paper/paper.pdf` exists in the repo, because the second navbar button links to it.

## Inputs (nothing else is read)
`data/clean/state_monthly.csv`, `national_monthly.csv`, `regulatory_events.csv`, and the result tables in `output/`
(`table13`, `table14`, `table21` to `table26`). `assets/usa_states_110m.json` holds the state outlines (Natural Earth, public domain).

## Render and publish
```
cd dashboard
quarto render          # writes ../docs/index.html
touch ../docs/.nojekyll   # once
cd ..
git add . && git commit -m "Add project dashboard" && git push
```
GitHub: Settings, Pages, Deploy from a branch, main, folder /docs. Then put
`**Dashboard:** https://mhere2001.github.io/REPO-NAME/` at the top of the main README.

## Libraries
pandas, numpy, plotly, jupyter (and Quarto 1.4 or newer).

## New input (Estimation page)
The impulse-response and variance-decomposition charts read `output/table28_var5_irf_fevd_paths.csv`.
Run the updated `script_08_final_models.py` once to create it. Tables 21 to 27 do not change.
The "Unit roots (ADF)" tab reads `output/table3_unit_root_tests.csv` (script 02).
