# Chess form forecasting

This repository contains the code for the ESE 4380/5380 time-series project by Aaryaman Jaising. It asks whether a player's recent performance adds predictive value beyond the rating system in Lichess games. The main model is a two-state finished-games-only filter with fast and slow residual states. The preregistered 2018 held-out comparison is the confirmatory result; opponent form, openings, style, engine accuracy, and LightGBM are exploratory. The claim is a forecasting one.

## Data

Download the public Lichess standard-rated database from <https://database.lichess.org/>. The paper uses April–December 2017 for training and rolling validation, then January–February 2018 as the held-out test. The parser streams each `.pgn.zst` file and writes local Parquet files under `data/`; the compressed dump is not saved. For example:

```bash
mkdir -p data/months
scripts/fetch_month.sh 2017-04
# repeat for 2017-05 through 2017-12
scripts/fetch_month.sh 2018-01
scripts/fetch_month.sh 2018-02
```

## Setup

Use Python 3.12 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Reproduction order

Run commands from the repository root. The commands that read `data/` require the months listed above.

```bash
# 1. Parse the downloaded months and inspect counts
python -m scripts.data_summary

# 2. Build game-length and player-row tables used by the models
python -m scripts.build_extra
python -m scripts.glicko_replay

# 3. Fit the April baseline and select the frozen fast/slow scales on 2017 validation months
python -m scripts.form_kernel
python -m scripts.form_kernel2

# 4. Run the no-form calibration and freeze its margin
python -m scripts.false_positive_sim
python -m scripts.freeze_prereg

# 5. Run the rolling-origin primary evaluation and diagnostics
python -m scripts.b4safe_by_month
python -m scripts.twoway_primary
python -m scripts.endtime_sensitivity

# 6. Run the preregistered January–February 2018 test once
python -m scripts.final_test

# 7. Rebuild the paper figures and tables
python -m scripts.key_figure
python -m scripts.paper_figures
python -m scripts.fig_timeline
```

The exploratory analyses are separate. Their scripts use the same data root and write any large intermediate files below `data/`:

```bash
python -m exploratory.opp_quick
python -m exploratory.opp_expand all
python -m exploratory.rep_openings popeff
python -m exploratory.rep_open_fit
python -m exploratory.ceiling_features
python -m exploratory.ceiling_lgbm
```

## Folder map

- `src/`: data parsing, feature construction, filters, models, bootstrap, and accuracy utilities.
- `scripts/`: paper pipeline, baselines, simulations, held-out test, diagnostics, and figures.
- `exploratory/`: opponent-form, opening, style, engine, volatility, and LightGBM ceiling analyses.
- `results/`: small summaries used in the paper. Large data and intermediate Parquet files are excluded.
- `exploratory/results/`: small exploratory summaries.
- `PREREG.md`: the preregistered protocol and amendments.

## Links

Code: [CODE_LINK]


Paper: [docs/paper.pdf](docs/paper.pdf) · Slides: [docs/slides.pdf](docs/slides.pdf)

## License and author

MIT. Author: Aaryaman Jaising.
