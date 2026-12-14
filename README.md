# How much will a new signing play?

Team **Arab Favela**: Mohammed Suleiman, Kareem Elshamy, Hussein Serageldin, Yuri Santos Lage.
Deep Learning, AIT-Budapest, 2026.

A club choosing between possible signings asks: **if we sign him, how much will he play?** For a
given player and club, our model predicts the player's **share of the club's league minutes in his
first 12 months**, from 0 (never played) to 1 (every minute). A club can use it to order its own
shortlist by expected minutes.

It **doesn't say whom to sign**: it never sees the price, whether the player is for sale, or how
well he would play (decision D35 in [Plan.md](Plan.md)).

- **Poster:** [presentation/teamArabFavela_poster.pdf](presentation/teamArabFavela_poster.pdf)
- **Slides:** [presentation/teamArabFavela_talk.pdf](presentation/teamArabFavela_talk.pdf)
- **Final notebook:** [handin/final/arab_favela_final.ipynb](handin/final/arab_favela_final.ipynb)
  (executed, with all outputs saved)

## Result

On the test season (525 transfers after 2022/23), evaluated **once**, after every choice was made
on validation:

| Model | Test MSE (lower = better) | Spearman (higher = better) |
|---|---|---|
| Recent-seasons mean (the score to beat) | 0.0719 | – |
| Linear model, player features | 0.0696 | 0.254 |
| Network, player features | 0.0701 | 0.268 |
| Linear model, + club features | 0.0642 | 0.350 |
| **Our network, + club features** | **0.0628** | **0.361** |

- **12.7% less error** than the score to beat (difference −0.0091, 95% CI −0.0141 to −0.0041).
- **The club features are the gain, not the network:** a linear model with the same inputs does
  as well. For people without an ML background, the linear model is the one to show.
- **Trust the order, not the number:** the model explains 12.0% of the variance, and its
  predictions bunch up near the middle. Spearman measures how well its *order* of players matches
  who really played most.

## The model

`N-club-avg`: a small network with 29 inputs, two hidden layers of 32 ReLU units and a sigmoid
output (2,049 weights), trained with 5 seeds whose predictions are averaged. The inputs describe:

- **the player's last season:** minutes share, age, market value, goals, position, ...
- **the club he joins:** how big a step up it is in strength (ClubElo), how his value ranks among
  the club's players in his position, and how his value compares with the squad.

With player features only, doubling the training data barely helped: we were short of
information, not of rows. Adding the club was what worked.

## Data

2,865 transfers out of big-five-league clubs (1,755 players), split **by season** so the model
always predicts a window it hasn't seen:

| Split | Transfers |
|---|---|
| Train (2014/15 – 2020/21 seasons) | 1,854 = 1,576 to fit + 278 for early stopping |
| Validation (2021/22) | 486 |
| Test (2022/23) | 525 |

The season is the one **before** the transfer, from which the features come. Every feature uses
only data from before the transfer; the leakage checks are in `src/pipelines/check_leakage.py`.

## Reproduce the final notebook

Needs Python 3.12 with `numpy`, `pandas`, `matplotlib`, `scikit-learn` and `torch` (tested with
torch 2.15, pandas 3.0, numpy 2.5, scikit-learn 1.9, matplotlib 3.11), plus `jupyter` to run it.
From the repository root:

```bash
python src/data/download_data.py --eafc   # raw data into data/raw/ (EA FC needs a Kaggle token, see below)
python -m src.pipelines.export_final      # builds the tables, runs every leakage check, writes handin/final/data/
cd handin/final
jupyter nbconvert --to notebook --execute --inplace arab_favela_final.ipynb   # ~1.5 min
```

`export_final` refuses to export if a leakage check fails. The notebook reads only its `data/`
folder and imports none of the project code, so it also runs on its own (e.g. on Colab) once
`data/` is next to it. It loads the final model from `checkpoints/n_club_final.pt` and its runs
are deterministic: it gives the same numbers every time.

To rebuild the tables step by step instead (each step's outputs are git-ignored, ~5 minutes in
total):

```bash
python -m src.pipelines.build_transfers_multiseason   # transfers + labels
python -m src.pipelines.build_player_season_features  # player features
python -m src.pipelines.build_club_features           # club and fit features
python -m src.pipelines.build_eafc_features           # EA FC features
python -m src.pipelines.build_eafc_roles --k-table    # player roles from EA FC
python -m src.pipelines.check_leakage                 # must say "0 failed"
```

## Limitations

- **Goalkeepers:** only one plays, so the squad features may mean something different for them.
  We haven't checked this.
- The squad is the one from the season before the transfer, not the squad at the transfer window,
  so new arrivals aren't counted as competition.
- Injuries and manager changes are not modelled.
- The label counts league games only.

The full list is in [Plan.md](Plan.md) §9.

## Repository map

```text
.
├── handin/
│   ├── final/        # final notebook, model checkpoint, run logs
│   ├── milestone2/   # milestone 2 notebook and report
│   └── milestone1/   # milestone 1 notebook
├── presentation/     # poster and slides (PDF + LaTeX), figure scripts
├── src/
│   ├── data/         # downloading, loading, cleaning, matching
│   ├── features/     # player, club and role features
│   ├── pipelines/    # build, leakage-check and export scripts
│   └── visualization/
├── notebooks/side_work/  # working notebooks behind milestone 1
├── docs/             # architecture, coding standards, hand-off notes
├── data/             # raw/, interim/, processed/ (not committed)
├── Plan.md           # plan, status, decisions D1 – D35, evaluation rules, limitations
└── AGENTS.md         # guide for AI agents working on the repo
```

The poster and slide figures are re-drawn from the final notebook's own variables:
`presentation/scripts/export_figure_data.py` runs a copy of the notebook and saves them,
`presentation/scripts/make_figures.py` draws the figures, and both LaTeX files compile with
`tectonic` (or `pdflatex`).

## Data sources

- [Transfermarkt datasets](https://github.com/dcaribou/transfermarkt-datasets): transfers,
  minutes, market values (the label and most player features). Pinned to the snapshot published
  2026-09-05 (data current to 2026-07-06); every file is checked against a stored MD5.
- [ClubElo](https://clubelo.com/) ratings, via the
  [Club-Football-Match-Data](https://github.com/xgabora/Club-Football-Match-Data) archive: club
  strength.
- [EA Sports FC 24 complete player dataset](https://www.kaggle.com/datasets/stefanoleone992/ea-sports-fc-24-complete-player-dataset)
  (Kaggle, CC0): EA's player ratings, used as expert ratings, not observed events (decision D11).
- [Wyscout Soccer Match Event Dataset](https://figshare.com/collections/Soccer_match_event_dataset/4415000):
  milestone 1 only (one season, 2017/18).
- [Understat](https://understat.com/), via the published
  [scraping-understat-dataset](https://github.com/douglasbc/scraping-understat-dataset) copy
  (2014/15 – 2020/21), approved by the professor (decision D8). Downloaded but not used by the
  final model, because it stops before the validation and test seasons. We never scrape Understat
  ourselves or redistribute the files.

**No data is committed to this repository.** Raw and generated data live in the git-ignored
`data/` folders.

## Downloading the data

From the repository root, on Windows, macOS or Linux:

```bash
python src/data/download_data.py          # Wyscout, Transfermarkt, ClubElo, Understat
python src/data/download_data.py --eafc   # the same, plus EA FC
```

- It needs only the Python standard library, and skips files that are already present, so re-run
  it to retry a failure. `--force` re-downloads everything.
- **EA FC** comes through the Kaggle CLI, which reads your API token from `~/.kaggle/`. Never put
  the token in the repository. Without a token, download `male_players.csv` by hand from the
  Kaggle page and put the unzipped file in `data/raw/eafc/`; its size is checked instead.
- From Python: `from src.data.download_data import download_all; download_all()`.

## Earlier milestones

- **Milestone 1** (`handin/milestone1/`): one season (Wyscout 2017/18, 267 transfers), player
  matching, the playing-time label, baselines and player-role clustering. Rebuild its data with
  `python -m src.pipelines.export_milestone1`.
- **Milestone 2** (`handin/milestone2/`): the multi-season dataset, verification and the first
  neural models. Rebuild its data with `python -m src.pipelines.export_milestone2`.
