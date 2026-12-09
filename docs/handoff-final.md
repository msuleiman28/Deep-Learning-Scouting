# Handoff: the final submission (finishing touches, code, A3 poster, 8 slides)

Written 2026-12-09 for an agent picking up this project with no prior context. Read this file
first, then `AGENTS.md` and `Plan.md` (the plan is the source of truth; this file summarises it and
adds what happened after milestone 2). The milestone 2 handoff (`docs/handoff-milestone2.md`) is
history: everything in it is done.

## 1. What is left

Milestone 2 is handed in (notebook, data zip, report PDF; no feedback yet). The final submission
is due **two weeks after the milestone 2 deadline** (exact date: ask the user). It contains:

1. **the code**: the GitHub repository with a final notebook that runs top to bottom;
2. **an A3 poster**;
3. **8 slides**.

The content is fixed: **follow the plan stated in the milestone 2 report** (section 6 of the
report, and the "Towards the final submission" part at the end of the milestone 2 notebook). The
course guide allows **finishing touches only** for the final submission: no new architectures,
datasets or tasks, no large hyperparameter searches. The plan:

| # | Plan item (milestone 2 report) | Section below |
|---|---|---|
| 1 | Choose and justify the final model between `N-club` and its linear twin `L-club`, which are equal within noise, by a rule stated in advance | 6.1 |
| 2 | Average the 5 seeds' predictions for the final network | 6.2 |
| 3 | Add a ranking metric (Spearman correlation per transfer window), since a scout ranks candidates | 6.3 |
| 4 | Feature importance (permutation importance) and the error analysis by player role | 6.4 |
| 5 | One worked scouting example: candidates for one club in a validation window, ranked by predicted playing time and filtered by role, using the role profiles | 6.5 |
| 6 | Clean the notebook: labelled figures, conclusions, limitations (positions from today's data, injuries and manager changes not modelled, arrivals not counted in the squad, transfer fee not used) | 6.7 |
| 7 | Address the milestone 2 feedback | 6.8 (not arrived yet) |

The course guide (§8.1) also expects, for the final submission: **retrain the best configuration
with fixed seeds and save the final checkpoint**, and **evaluate on the test set once, for the
final models only** (section 6.6 below).

## 2. How to work with the user (mandatory, from `AGENTS.md`)

- This is a **teaching project**. Before implementing anything, explain the approach and why, and
  wait for the user's go-ahead. The goal is that the team understands the work.
- Ask when a decision is genuinely the team's (they are flagged **Decision** below). Don't ask
  about things with a sensible default: pick it and say so.
- **Commit and push only when the user asks.** Work on a branch, never on `main` directly.
- Don't state football facts you can't check in the data (an earlier draft wrongly blamed a
  player's zero minutes on an injury). Every number in the notebook text, the poster and the
  slides must come from a cell output.
- The team: Mohammed Suleiman (repo owner on GitHub), Kareem Elshamy, Hussein Serageldin, Yuri
  Santos Lage (the user). The milestone 2 contribution split was: dataset/split/leakage (Mohammed),
  features (Kareem), baselines/verification/experiments (Hussein), evaluation/error
  analysis/report (Yuri).

## 3. The project in one paragraph

A football scouting model: for a player transferring to a new club, predict his **playing-time
share in the 12 months after the transfer** (his league minutes ÷ (90 × the club's league games),
between 0 and 1). The goal is to help a scout rank transfer candidates for a club. Data: 2,865
transfers out of big-5 clubs after the seasons 2014/15 – 2022/23, from Transfermarkt, plus
ClubElo ratings and EA FC player ratings. Metric: MSE. The split is by time: **train** =
transfers after 2014/15 – 2020/21 (1,854), **validation** = after 2021/22 (486), **test** = after
2022/23 (525). Milestone 1 (267 transfers): nothing beat "predict the average". Milestone 2: the
data-size curve showed the project was short of information, not of rows; adding **club strength
and player–team fit features** (`N-club`) gave the first model that beats the score to beat, on
validation and on test.

## 4. Repository and environment

- Repo: `/home/slage/Coding/Deep Learning/Project/Deep-Learning-Scouting` (WSL, Linux). Remote:
  `github.com/msuleiman28/Deep-Learning-Scouting` (public). Work branch: **`milestone2-data`**;
  `main` doesn't have milestone 2 yet (see 6.0).
- Python: `.venv/bin/python` (PyTorch 2.15 CPU, scikit-learn 1.9, pandas 3.0, nbformat, jupyter).
  No LaTeX and no poppler: PDFs can't be rendered here. Microsoft Word is installed on the Windows
  side and can be driven from WSL with `powershell.exe` (it was used to export the milestone 2
  report to PDF).
- Raw data is in `data/raw/` (git-ignored; never commit or redistribute it). EA FC needs a Kaggle
  token in `~/.kaggle/`: never print it or copy it anywhere.
- **Leave alone:** `handin/milestone1/` (the user has uncommitted edits in `milestone1.ipynb`) and
  `handin/milestone2/` (the submitted hand-in; don't re-run or edit its notebook).

**Rebuild everything** (each step's outputs are git-ignored, ~5 minutes in total):

```bash
python src/data/download_data.py --eafc                    # raw data (skips what's present, checks MD5)
python -m src.pipelines.build_transfers_multiseason        # transfers + labels (never use --write-split)
python -m src.pipelines.build_player_season_features       # player features (F0)
python -m src.pipelines.build_club_features                # club and fit features
python -m src.pipelines.build_eafc_features                # EA FC features
python -m src.pipelines.build_eafc_roles --k-table         # player roles from EA FC
python -m src.pipelines.check_leakage                      # 37 checks, must say "0 failed"
python -m src.pipelines.export_milestone2                  # runs the checks again, writes handin/milestone2/data/
```

**Hand-in pattern (decision D15, keep it):** the hand-in notebook imports nothing from `src/` and
reads only small exported CSVs in a `data/` folder next to it, so it runs anywhere (Colab
included). An export script builds those CSVs and refuses to run if a leakage check fails;
`src/pipelines/package_milestone2.py` zips notebook + logs + `data/` (zips are git-ignored because
they contain exported data).

## 5. Where things stand

**Milestone 2 notebook** `handin/milestone2/arab_favela_milestone2.ipynb` (96 cells, ~1.5 min):
1 Setup, 2 Data (2.1 – 2.3: split, label per split, leakage checks), 3 Verification (3.1 – 3.7),
4 Experiments (4.1 seeds/CI and run log, 4.2 data-size verdict, 4.3 – 4.8 experiments, 4.9
learning curves of `N-club`, 4.10 run table), 5 Results (the one test table), 6 Error analysis,
then "Towards the final submission" (the plan + the role profiles table).

Reusable helpers defined in it (copy them, don't import): `preprocessing_for`, `linreg`,
`tensors`, `MLP`, `train_mlp` (early stopping on a fixed 15% of training rows, never on
validation), `run_seeds`, `log_run`, `make_inputs`, `run_experiment`, `paired` and `compare`
(paired bootstrap of the MSE difference), `network_predictions`, `eval_frame`, `breakdown`.
Feature lists: `NUM` (F0), `NUM_FLAG`, `NUM_CLUB` (the final feature set), `NUM_EA`, `NUM_ROLES`;
categorical `CAT`. Seeds: `SEEDS = [42, 43, 44, 45, 46]`.

**Results** (validation MSE; networks mean ± std over 5 seeds):

| Run | Change | Val MSE | Test MSE |
|---|---|---|---|
| Average | trivial baseline (milestone 1's) | 0.0769 | 0.0741 |
| Recent-seasons mean | **score to beat** | 0.0750 | 0.0719 |
| M1 model | linear regression, player features | 0.0767 | 0.0696 |
| R0 | network 2 × 32, player features | 0.0767 ± 0.0007 | 0.0701 ± 0.0012 |
| N-flag | + `subs_flag` (within noise, kept) | 0.0747 ± 0.0014 | – |
| **N-club** | **+ club and fit features (best)** | **0.0678 ± 0.0010** | **0.0634 ± 0.0009** |
| N-EA | + 43 EA FC ratings (no gain) | 0.0678 ± 0.0006 | – |
| L-lasso | Lasso, all features (diagnostic) | 0.0678 | – |
| N-roles | + role-level competition (no gain) | 0.0677 ± 0.0006 | – |
| L-club | linear regression, `N-club`'s inputs | 0.0666 | 0.0642 |

Not shown in the notebook, both no gain (`handin/milestone2/run_log_not_shown.csv`): weight decay
(0.0677) and the squad at the transfer date (0.0684). On test, `N-club` beats the score to beat by
−0.0084 (paired 95% CI −0.0134 to −0.0034).

**Error analysis** (found on validation, confirmed on test): predictions shrink towards the middle
(SD 0.12 vs 0.27); experienced players with a low market value are underestimated; goalkeepers are
the hardest position (MSE 0.132); clubs without squad features (mostly promoted) are worse than the
score to beat; moves out of the big-5 leagues gain nothing. Lasso keeps 16 of 115 inputs: last
year's playing time, the step in club strength (`elo_step`), the value against the destination
squad (`mv_vs_dest_squad`) and the value rank in his position (`dest_pos_mv_rank`) lead.

**Data available for the new work:**
- `handin/milestone2/data/transfers.csv`: every transfer with `y`, `split`, all features, the
  player's EA role (`role`), audit dates. Validation transfer dates: 385 in the summer window
  (June – October 2022), 101 in the winter window (January – February 2023).
- `handin/milestone2/data/role_profiles.csv`: each role's profile (16 roles: DF 5, MF 6, FW 4, GK 1).
- `data/processed/player_season_features.csv` (17,651 big-5 regular player-seasons) and
  `player_season_roles.csv` (34,627 player-seasons with an EA role): the candidate pool for the
  scouting example.
- `src/features/club_features.py`: `elo_with_date`, `latest_value`, `fit_features`,
  `squad_features`, `club_features(t, tm, elo, link)`. They take a table `t` of transfers
  (`player_id`, `from_club_id`, `to_club_id`, `transfer_date`, ...), so they can compute the fit
  features for **hypothetical** player–club pairs too (section 6.5).

## 6. The tasks, in order

### 6.0 Loose ends from milestone 2 (first, small)

- `src/pipelines/package_milestone2.py` has an **uncommitted change** (the zip no longer includes
  the report PDF, which was submitted separately). Commit it when the user asks.
- `handin/milestone2/` still has the report `.docx` (an outdated draft with a placeholder) and the
  final PDF, both committed. The user asked whether they can be deleted: they can (the packaging no
  longer needs them). Ask before removing them from Git.
- **Decision:** merge `milestone2-data` into `main` through a pull request before the final work,
  and start the final work on a new branch (e.g. `final-submission`), so the final GitHub link
  points at a clean branch. `main`'s last commit is from 2026-11-05.

### 6.1 The rule for choosing the final model (plan item 1) — **Decision, before any new result**

`N-club` and `L-club` are equal within noise (validation 0.0678 ± 0.0010 vs 0.0666; test 0.0634 vs
0.0642). The rule must be written down (notebook + `Plan.md`) **before** looking at items 2 – 5,
otherwise it's chosen after the fact. Options to put to the team:

- **"Equal within noise → the simpler model"**: `L-club`. Deterministic, no seed spread, and its
  weights explain each ranking directly, which suits a scout. Recommended by the previous agent.
- **"The network, with the linear twin as evidence"**: `N-club` (seed-averaged, item 2). Defensible
  in a deep-learning course if the report says openly that the two are tied.

Either way the other model stays in the results as the comparison.

### 6.2 Seed averaging (plan item 2)

Average the 5 seeds' validation predictions of `N-club` into one prediction (`N-club-avg`) and
report its validation MSE next to the per-seed mean ± std, with `compare` against `N-club`
(paired bootstrap). Averaging usually lowers MSE slightly; say so only if it beats the noise.
Validation only.

### 6.3 Ranking metric (plan item 3)

Spearman correlation between prediction and `y`, **per transfer window** (validation: summer 2022,
winter 2022/23; also pooled), for `M1 model`, `R0`, `N-club` (seed-averaged and per seed), `L-club`
and the "plays as much as last year" baseline (`prev_share_tm`). Note: the constant baselines
(average, recent-seasons mean) have no ranking, so their Spearman is undefined: say so instead of
reporting 0. Add a bootstrap CI over transfers. Validation only. This is the metric the slides and
poster should lead with for the scouting use ("trust the order, not the number").

### 6.4 Permutation importance and errors by role (plan item 4)

- **Permutation importance** of the final model on validation: shuffle one input at a time (or one
  feature group: player, club/fit, flag), 20 repeats, MSE increase with its spread; for the network
  average over the 5 seeds. Compare with the Lasso chart (4.7): agreement is a useful check.
- **Error analysis by player role**: MSE and mean error per EA role (`role` in `transfers.csv`),
  with counts; roles with few transfers flagged as noisy. Validation first, then the same table on
  test inside the single final evaluation (6.6).

### 6.5 One worked scouting example (plan item 5) — the only item that needs new code

**Goal:** "for club X in the summer 2022 window, which centre-backs (or another position/role)
would get the most minutes?" Ranked by the final model, filtered by role, each row explained by
its fit features ("worth more than all your current centre-backs", "big step up in club strength").

**How:** build pseudo-transfers (one row per candidate, `to_club_id` = X, `transfer_date` = the
window's start, e.g. 2022-07-01) for the candidate pool (big-5 regulars of the 2021/22 season in
the chosen position, from `player_season_features.csv` / `player_season_roles.csv`), compute their
features with the existing functions in `src/features/club_features.py` and the player-feature
code, and export a small CSV for the notebook (D15 pattern; e.g. `scouting_example.csv`). Only
pre-transfer information may be used: the same time windows as the training features, so the
leakage checks' logic applies (add a check that every date behind a candidate's features is before
the window's start).

**Scope and honesty:** present it as an illustration of how the model is used, not as a new result
(the course guide forbids new tasks in the final submission; this only applies the trained model).
Pick a validation-season window, never the test season. If one of the candidates actually moved to
X, it's fine to show what happened, but don't cherry-pick the club to make the model look good:
**Decision** for the team: which club and position (suggest choosing before looking at the
output). Keep it to one example.

Known limits to state with it: a weak signal (about 9% of the variance explained), predictions
shrink towards the middle (trust the order more than the number), it predicts minutes, not success,
it learned only from transfers clubs chose to make, and its blind spots (veterans with low value,
backup goalkeepers, promoted clubs, moves out of the big 5).

### 6.6 Final model: retrain, checkpoint, one test evaluation (guide §8.1)

- Retrain the final configuration (chosen by the 6.1 rule) on the training seasons with the fixed
  seeds, and **save the checkpoint** (network weights per seed, or the fitted linear model) next to
  the final notebook; the notebook should load it if present and retrain otherwise (say so in a
  comment).
- **The test season was already used once, in milestone 2.** The guide allows one evaluation "for
  the final models only". So: everything in 6.1 – 6.5 is decided on validation; then one cell
  evaluates the final model(s) on test, once, and the milestone 2 test numbers are reported next to
  it, not hidden. If the final model is `N-club` or `L-club` unchanged, its test numbers already
  exist; a seed-averaged `N-club` is the one genuinely new test number. Write the protocol down
  before running it (decision **D32** in `Plan.md`).

### 6.7 The final notebook (plan item 6)

**Decision** (suggested default): a new folder `handin/final/` with `arab_favela_final.ipynb`
started as a copy of the milestone 2 notebook, plus an export script (`export_final.py`, reusing
`export_milestone2.py`, adding the scouting CSV) and a packaging script. Don't edit the submitted
milestone 2 notebook.

- Guide checklist: no dead cells or debug prints; restart and run all passes; final table and
  labelled figures; short conclusions and limitations (Plan.md §9 lists every known limitation).
- Add sections for 6.1 – 6.6; keep the six-section structure and the "What this shows" cells.
- Edit notebooks with small nbformat scripts that find cells by content, never by regenerating the
  whole notebook; execute it top to bottom and read the outputs before writing any text.

### 6.8 Milestone 2 feedback (plan item 7)

Not arrived. When the user shares it, put it in `Plan.md` (like the milestone 1 feedback near the
top) and fold its requests into the tasks above.

## 7. The poster and the slides

Ask the user first: the deadline, the presentation length, whether the poster is printed, and the
file format they want (PowerPoint, Google Slides or PDF). Build them **after** 6.1 – 6.6, from the
final notebook's outputs only. Audience: the professor and classmates (deep learning, not
football analytics). Lead with the question and the scouting use, not with the pipeline.

**8 slides, a suggested outline:**
1. The question: "if we sign this player, how much will he play for us?" and why a club cares.
2. Data: 2,865 transfers, nine seasons, time-based split; the label.
3. Milestone 1 → 2: nothing beat the average; the data-size curve said "short of information".
4. Verification in one picture: the four sanity checks (initial loss, overfit, shuffled labels,
   learning curves).
5. What worked: club and fit features (results chart, Lasso/permutation importance).
6. Final results: the test table, with the ranking metric (Spearman).
7. The scouting example: the ranked shortlist with its explanations.
8. Limitations and what a scout should take from it.

**A3 poster (297 × 420 mm, portrait unless told otherwise):** title and one-sentence result; the
question and the data; the method in one diagram (features → network/linear → playing-time share
→ ranking); the results chart and test table; the scouting example; error analysis and
limitations; team names. Large figures, little text, every number from the notebook.

## 8. Rules that are easy to break

- **Test season:** used once in milestone 2; one more evaluation for the final models only (6.6).
  No tuning, no choices, no "just checking" on test.
- **One change per experiment**, 5 seeds (42 – 46), paired bootstrap against its reference; a gain
  counts only if it beats the seed spread **and** its 95% interval excludes zero.
- **Every model input is registered** in `src/features/registry.py` with its time window; every new
  feature gets leakage checks in `src/pipelines/check_leakage.py` plus a mutation test (feed a
  deliberately wrong input and confirm the check fails); the script must report 0 failures.
- **Update `Plan.md` in the same commit as the work:** add a "Final submission" section with task
  rows (e.g. F1 – F8 following section 6 here) and decision entries starting at **D32**.
- Never commit raw data, processed CSVs, `handin/*/data/` or zips, and never commit secrets.

## 9. Before you hand back

- [ ] `python -m src.pipelines.check_leakage` → 0 failed (including any new checks)
- [ ] final notebook: restart and run all, no errors; every number in its text matches an output
- [ ] the test season used once, for the final models only, with the protocol written down first
- [ ] checkpoint saved and loadable
- [ ] poster and slides: every number traced to a notebook output
- [ ] `Plan.md` updated (final-submission tasks, decisions from D32)
- [ ] nothing from `data/` or `~/.kaggle/` staged; commit and push only when the user asks

## 10. Questions to ask the user early

1. The final deadline and the presentation format/length; the poster and slides file format.
2. The rule for the final model (6.1).
3. The club and position for the scouting example (6.5).
4. Merge to `main` and a new branch (6.0)? Delete the milestone 2 `.docx`/PDF from Git?
5. Any milestone 2 feedback.
