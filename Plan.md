# Project Plan

**Every team member and every AI agent follows this plan.** Read it before
starting work. Anyone can pick up any task: say which one you're taking so
work isn't duplicated. If a task is not in this plan, raise it with the team
before doing it. When something changes (a task finishes, a decision is made),
update the **Status** and **Decisions** sections in the same commit.

Last updated: 2026-12-09

## 1. Goal

For a candidate player and a destination team, predict the player's
**playing-time share in the 12 months after the transfer** and use that score
to rank candidates. The model must beat the baselines (constant mean, linear
regression) on mean squared error (MSE) to justify being a neural network.
Player-role and team-style clusters make recommendations interpretable. Scores
are scouting support, not a replacement for human judgement.

## 2. Milestones

The professor's milestone 1 feedback (9/10) said the full plan is "four
projects" (ID matching, player-role clustering, team-style clustering, neural
fit model) and asked us to get the join working first, with **one clustering**
in milestone 1. Everything else stays in the project and comes in later
milestones.

### Milestone 1: join, baselines, one clustering (Wyscout 2017/18, small model)

| Task | Status |
|---|---|
| Reproducible, pinned data download (`src/data/download_data.py`) | ✅ done |
| Player matching Wyscout ↔ Transfermarkt | ✅ 98.5% matched (2,523 / 2,561) |
| 12-month playing-time label (league games only, D2) + transfer funnel, loan pass-throughs removed (D16) | ✅ N = 267 eligible transfers |
| Matching, label and funnel moved into `src/` (`python -m src.pipelines.build_transfers`), reproducing notebook 01 exactly | ✅ |
| Fixed train/test split (`data/processed/split.csv`) | ✅ 213 train / 54 test (regenerated for D16) |
| Constant-mean and linear-regression baselines | ✅ cross-validation MSE 0.0756 / 0.0799; test MSE 0.0943 / 0.1041 |
| Player features table for clustering (§5, step 3): per-90 stats + location features, 2,561 players | ✅ `data/processed/player_features.csv` |
| **Player-role clustering** (§5, D14): 12 roles, 1,947 players | ✅ `data/processed/player_roles.csv`, `notebooks/side_work/03_player_roles.ipynb` |
| EA FC light add-on (D12): download, 2017/18 matching, role-cluster check, optional baseline features | ⏭ not done (optional); EA work moved to M2.8 |
| Milestone 1 hand-in notebook, in the brief's five parts + roles (D15) | ✅ `handin/milestone1/` (notebook + data + team text) |
| Milestone 1 written report | ✅ handed in; graded 9/10, professor's answer under Milestone 2 |

N = 267 is under the 300 threshold in our proposal, so milestone 1 follows the
proposal's mitigation: **small models, few features**. After milestone 1 the
multi-season dataset removes that limit (D7, D11).

**EA FC in milestone 1 is a light add-on (D12):**
- It is used as an outside check on the role clusters (§5, step 5) and,
  optionally, for a handful of extra baseline features compared by
  cross-validation.
- Every other milestone 1 task must be finished and reportable **without**
  it: if the download or the matching runs into trouble, drop the add-on
  rather than delay the milestone.

### Milestone 2: full data, verified pipeline, first neural model

**The professor's answer to our milestone 1 report:**

> Your diagnosis is right. With 267 rows and player only features, predicting
> the average should win, and it does.
>
> Do experiment 3 first. Ten times more rows answers the question your other
> two only circle around, which is whether you are short of data or short of a
> model. Lasso and new features get much more informative once you know that.
>
> On the substitution rule, add a simple before and after 2021 flag rather
> than a full season feature.

What it changes:
- **Experiment 3 of our report (≈ 10× more rows) comes first** (D17). On the
  full data we first answer "short of data, or short of a model?" with a
  learning curve over training-set size: the **data-size verdict**, M2.7.
  The other two experiments, Lasso and new features, come after it and are
  interpreted through it.
- **Substitution rule:** a single before/after-2021 flag, not a per-season
  feature (D18).

**The brief's rubric (15 points)** and what we hand in for each criterion.
Staying on the milestone 1 subset scores zero on criterion 1, and so does
tuning anything on the test set.

| Rubric criterion | Pts | Full marks (brief) | Our deliverable |
|---|---|---|---|
| 1. Data at full scale, clean splits | 3 | Full data (or a justified subset). Splits fixed before experiments. Label distribution per split. Leakage check. | Multi-season big-5 dataset (D13, N = 2,865). Time-based split (D10) committed **before** any experiment. Label distribution per split (done, M2.2). Automated leakage and duplicate checks (M2.4). Scalers fitted on the training split only. The milestone 1 leakage demo, re-run on the full data. |
| 2. Pipeline verification | 3 | All four checks shown and interpreted: initial loss, overfit one batch, label-shuffle control, learning curves | For the MLP, each with one interpreting sentence: **(a)** initial loss vs its expected value (sigmoid output starts at ≈ 0.5, so MSE ≈ Var(y) + (ȳ − 0.5)² ≈ 0.078 on train; ≈ Var(y) if the output bias starts at logit(ȳ)); **(b)** overfit one batch (e.g. 32 rows) to training MSE ≈ 0; **(c)** label-shuffle control: validation MSE no better than the constant mean; **(d)** learning curves over epochs and over training-set size (the latter shared with M2.7). |
| 3. Experiments | 4 | ≥ 3 experiments beyond M1, **one change each**, logged with hyperparameters and validation results. Best beats M1, or a clear explanation why not. | R0 + the data-size experiment E1 + ≥ 3 single-change runs, 5 seeds each, in `handin/milestone2/run_log.csv`. Each result is compared with the seed spread. Choices are explained by the data-size verdict. Two changes in one run (e.g. learning rate *and* batch size) cost a point. |
| 4. Evaluation and error analysis | 3 | Metric fits the task. All models on the same test set. Seed std or CI. ≥ 2 concrete error observations. | MSE (the metric choice explained, as in milestone 1) + RMSE + the "overestimated by ≥ 0.25" count. **One test table**, test season used once: constant mean, M1 baseline, M1 model, best model, each ± seed std with a bootstrap CI. ≥ 2 concrete error observations. Never report validation as test. |
| 5. Reproducibility and communication | 2 | Restart-and-run-all works (checkpoints allowed). Seeds fixed. Clear sections. Short report with plan. | `handin/milestone2/` notebook runs top to bottom after a restart, from small exported CSVs (D15), loading saved MLP checkpoints if training is slow (noted in a comment). Seeds fixed. ~3-page report with the final-submission plan and who did what. |

**Rules from the brief:**
- A negative result with a sound explanation can earn full marks on
  criterion 3.
- A gain smaller than the test-set confidence interval or the seed spread
  counts as **no gain**, unless we say so ourselves.
- Not graded, but required: keep API keys and tokens (our Kaggle token) out
  of notebooks, outputs, reports and GitHub.

**Definitions:**
- **F0, the player-only features** (built in M2.3):
  - from `player_season_features.csv`: `fs_league_minutes`, `fs_apps`,
    `fs_minutes_per_app` (stand-in for starts, D19), `fs_goals_p90`,
    `fs_assists_p90`, `fs_yellow_p90`, `fs_red_cards`
  - from `transfers_multiseason.csv`: `prev_share_tm` (minutes share),
    `age`, `log_mv`, `position`

  They play the role of milestone 1's player features, whose Wyscout
  per-90 stats don't exist for other seasons.
- **M1 model:** milestone 1's linear regression, re-fitted on F0 and the full
  training split, so the comparison is fair.
- **M1 baseline:** milestone 1's best baseline, the constant training mean.
- **R0:** the reference MLP on F0. Its hyperparameters are fixed in M2.6 and
  logged; every experiment states which run it changes.

**Tasks, in order** (status in the right column):

| # | Task | Rubric | Status |
|---|---|---|---|
| M2.1 | Multi-season transfers + labels from Transfermarkt: milestone 1 funnel per feature season 2014/15 – 2022/23, big-5 selling clubs (D13), `feature_season`, `covid_label` (D9). `src/pipelines/build_transfers_multiseason.py` → `transfers_multiseason.csv` + funnel per season | 1 | ✅ N = **2,865** (2026-11-18) |
| M2.2 | Fixed time-based split (D10) → `split_multiseason.csv`, committed; label distribution per split (mean, sd, share of 0s, quartile bins) | 1 | ✅ 1,854 / 486 / 525 (2026-11-18). ⚠ File not yet committed: commit it before M2.5. |
| M2.3 | F0: Transfermarkt player-season features (league minutes, appearances, minutes per appearance, goals/assists/yellow cards per 90, red cards) → `player_season_features.csv` (`python -m src.pipelines.build_player_season_features`); `subs_flag` (D18) and the market-value rule (D19) in `transfers_multiseason.csv` | 1, 3 | ✅ 17,651 player-seasons; all 2,865 transfers covered, no missing values (2026-12-01) |
| M2.4 | Leakage and split checks: `python -m src.pipelines.check_leakage` recomputes each check from the raw tables and prints PASS / FAIL (→ `leakage_checks.csv`): split integrity and sizes, no duplicates, season features only from games before the transfer (D20), market value dated ≥ 7 days before it (D19), `y` and `prev_share_tm` windows recomputed on 100 random transfers, feature registry (`src/features/registry.py`), selection-rule audit; plus the milestone 1 leakage demo on **validation** (→ `leakage_demo.csv`). Re-run after every new feature | 1 | ✅ 17 passed, 0 failed; each check shown to catch a deliberate error (2026-12-01). Now 28 checks with the club features (M2.9) and EA FC (M2.8) |
| M2.5 | Baselines on F0, validation MSE: constant mean, recent-seasons mean (last two training seasons, for the label drift), mean per position, "plays as much as last year", M1 model (linear regression), ridge. All preprocessing (imputation, scaling, one-hot) inside a scikit-learn pipeline fitted on the training split only, as in the leakage demo | 3, 4 | ✅ notebook section 4 (2026-12-01); **bar = recent-seasons mean, 0.0750** (D21) |
| M2.6 | PyTorch MLP R0 on F0 (sigmoid output, MSE) + the four verification checks | 2 | ✅ notebook section 5: all four checks pass; R0 0.0767 ± 0.0007, not better than the bar (D22, 2026-12-01) |
| M2.7 | **E1, data-size verdict (the professor's priority):** constant mean, M1 model and R0 trained on random training subsets of 267 rows (milestone 1's size), 25%, 50%, 75% and 100%, 5 draws per size, scored on validation. Read the verdict as described below. This is also criterion 2's learning curve over training-set size | 2, 3 | ✅ notebook section 6: **short of information** (D23, 2026-12-01) |
| M2.8 | EA FC: pinned Kaggle download (`python src/data/download_data.py --eafc`, version 4 by MD5, needs a Kaggle token), EA ↔ Transfermarkt matching (date of birth + name, then a club-checked second pass; D26), 43 features from the latest update on or before 15 May (§6, item 6). `python -m src.pipelines.build_eafc_features` → `data/interim/eafc_tm_link.csv`, `player_season_eafc.csv`; checked by `check_leakage` and live in the notebook | 1, 3 | ✅ 99.2% of transfer players matched; EA for 98.2% of transfers (2026-12-01, D26) |
| M2.9 | Club and player–team fit features: Elo for both clubs (D4) + destination squad depth in his position + his market-value rank among the destination's players in his position + his value vs the squad median. `python -m src.pipelines.build_club_features` → `transfer_club_features.csv` (one row per transfer); 16 hand-checked ClubElo links added; checked by `check_leakage` (dates + squad depth recomputed from raw) and live in the notebook | 3 | ✅ coverage: Elo 99.7% / 96.8%, squad 88.8% (2026-12-01, D25) |
| M2.10 | Experiments E2 – E5 (below), one change each, 5 seeds, `handin/milestone2/run_log.csv` | 3 | ✅ all four done (2026-12-01): **E3 beats the bar** (0.0678 ± 0.0010, D25); E5 kept by decision (D24); E4 and E2 no gain (D26, D27) |
| M2.11 | Single test-season evaluation of every model; seed std + bootstrap CI; error analysis by position, league, destination strength, label bin, squad features, value rank, over-/underestimation (COVID flag: not possible, 0 for every test transfer) | 4 | ✅ notebook section 8: **E3 test MSE 0.0634 ± 0.0009, beats the bar** (D28, 2026-12-01) |
| M2.12 | `handin/milestone2/` notebook + export script + report of at most 6 pages, easy to read and visual (professor, 2026-12-02), organised by the five grading criteria plus what changed, the final-submission plan and who did what. Built as we go: each task adds its section when it's done. `python -m src.pipelines.export_milestone2` runs the leakage checks, refuses to export if any fails, and writes `handin/milestone2/data/` (8 CSVs, ~2.7 MB, git-ignored); the notebook imports nothing from `src/` (D15) | 5 | ✅ ready to hand in (2026-12-07) except the contribution statement: `python -m src.pipelines.package_milestone2` builds `handin/milestone2.zip` (git-ignored: notebook, report PDF, run logs, `data/`, README), and warns while the report has a placeholder. Notebook renamed `arab_favela_milestone2.ipynb` (the name the report uses); the two runs not shown (`N-wd`, `N-squad`) kept in `run_log_not_shown.csv`, since the notebook rewrites `run_log.csv`; report exported to PDF with Word (6 pages); leakage checks 37 passed, 0 failed; the unzipped hand-in runs top to bottom with no errors. History: sections 1–6 done (data, split, leakage checks run live, baselines, R0 + sanity checks, data-size verdict), sections 7 and 8 done (all experiments, test evaluation, error analysis); worksheet exercises E1 – E9 and the student guide's requirements all covered and mapped in tables at the top (2026-12-01 additions: E1 with 5 training + 5 validation decoded examples, E3 training log, learning-rate check 5.7, smallest meaningful difference, combined run table 7.5 with train MSE and the M1 model as the guide's R0, error analysis on validation and test side by side, Colab note); 2026-12-02: E7 added as section 7.6, run table renumbered 7.7 (with `L-squad`); then polished for the professor and restructured to the guide's six sections (D31): experiments renamed, write-up notes turned into final "What this shows" cells, summary tables instead of full ones, no references to this plan or to decision numbers; notebook runs top to bottom in ~100 s; report drafted as `handin/milestone2/arab_favela_milestone2.docx` (2026-12-02; contribution statement to be written by the team) |
| M2.13 | **Second clustering: player roles from EA FC** (every season, every squad): profile-shape k-means per EA position (D29), fitted on training seasons; role-level competition features; experiment E6. `python -m src.pipelines.build_eafc_roles --k-table`; checked by `check_leakage` (32 checks) and live in the notebook (section 7.5) | 1, 3 | ✅ roles stable and nameable (DF 5, MF 6, FW 4 + GK); **E6 no gain over E3**, validation only (2026-12-01) |
| M2.14 | **The squad at the transfer date** (experiment E7, D30): E3's three squad features recomputed without the incumbents who had left the destination before the transfer (`*_at_t` columns in `transfer_club_features.csv`, built by `build_club_features`; E3's columns unchanged). Checked by `check_leakage` (37 checks: +5, each shown to catch a deliberate error) and live in the notebook (sections 3.1 and 7.6) | 1, 3 | ✅ 12,382 incumbents removed in 2,385 transfers; **E7 no gain over E3**, validation only (2026-12-02) |

**Reading the data-size verdict (M2.7):**
- **Validation MSE still falling at 100%, with a large train–validation
  gap: short of data.** Regularisation and smaller models come first (E2).
  The only lever for more rows is widening the selling clubs, so revisit
  D13.
- **Flat from a few hundred rows on, close to the constant mean: short of
  information.** Player-only features are used up and a bigger network won't
  help; gains must come from club and fit features (E3) and EA FC (E4).
- **Falling below the constant mean as N grows:** milestone 1's failure was
  sample size. Keep the MLP and widen it only as far as validation supports.

**Result (2026-12-01, D23): short of information.** The curves are flat
from 50% to 100% within twice the draw spread, and at full size no better
than the constant mean beyond noise. So D13 stays, and the experiments
below run in the order the verdict gives.

**Experiments after E1** (one change each; order and interpretation follow
the verdict; each log row names its reference run):

| Order | Run | The one change | Reference | Why here (D23) |
|---|---|---|---|---|
| 1 | E5 ✅ | + `subs_flag` (D18) | R0 | the level shift costs ~0.004 and hides the features' signal; needs no new data |
| 2 | E3 ✅ | + club and fit features (M2.9) | R1 = R0 + `subs_flag` (D24) | new information: the destination club |
| 3 | E4 ✅ | + EA FC features (M2.8), with a "source available" flag | E3 (D25) | new information: richer player description |
| 4 | E2 ✅ | E2a: Lasso vs linear regression on **all** features (α chosen inside the training seasons, as for ridge, D21); E2b: weight decay (AdamW) on **E3**, chosen on the stopping set. Run on the rich feature sets instead of M1 model / R0 (team decision, D27) | linear regression, all features / E3 | a diagnostic now: which features carry the little signal there is |
| 5 | E6 ✅ | + role-level competition (EA roles, D29); validation only, added after the test look | E3 | finer competition: does the role matter more than the broad position? |
| 6 | E7 ✅ | squad at the transfer date: E3's three squad features **replaced** by versions without the incumbents who had already left (D30); validation only | E3 | the fit features carry E3's signal, and 17% of the incumbents they count had left |

**M2.1 / M2.2 results (2026-11-18):**
- **Rule:** milestone 1's funnel per season window; "big-5 selling player" =
  ≥ 450 big-5 league minutes in the feature season, from Transfermarkt
  appearances (replaces ≥ 450 Wyscout minutes; not
  `clubs.domestic_competition_id`, which is the club's league today).
- **Check:** the 2017/18 slice contains all 267 milestone 1 transfers with
  identical labels, plus 4 players Wyscout didn't have.
- **Per feature season (2014/15 → 2022/23):** 167, 194, 254, 271, 333, 287,
  348, 486, 525. 1,755 players; 206 appear in both train and test (different
  seasons).

  | Split | N | mean y | sd | y = 0 | y < 0.25 | y > 0.75 |
  |---|---|---|---|---|---|---|
  | train (2014/15 – 2020/21) | 1,854 | 0.477 | 0.278 | 3.6% | 24.7% | 20.4% |
  | val (2021/22) | 486 | 0.430 | 0.273 | 3.9% | 31.5% | 14.4% |
  | test (2022/23) | 525 | 0.425 | 0.267 | 3.4% | 31.2% | 13.5% |
- **Label drift:** mean y falls from ≈ 0.50 (feature seasons 2014/15 –
  2017/18) to ≈ 0.43 (2021/22 – 2022/23), and regular starters become rarer.
  Likely cause: five substitutes (permanent from 2020–22), so fewer full 90s.
  The training mean is therefore biased for val/test. Handled by the
  recent-seasons mean baseline (M2.5) and `subs_flag` (D18, E5).
- **Leakage found:** milestone 1's `dest_comp` is the club's league in 2026.
  Replaced by `dest_league` / `from_league`, each club's league in that
  season from `games`.

Understat player features stay last (§6 build order) and are only added if
they improve validation. Team-style clustering and weakness features stay
in later milestones; M2.9's squad depth is their first, simple version.

**Gate:** if no MLP beats the best baseline on validation by more than the
seed spread, keep it small and report a negative result with its
explanation, using the data-size verdict. The brief allows full marks on
criterion 3 for that.

### Final submission: finishing touches (code, A3 poster, 8 slides)

The course guide (§8.1) allows **finishing touches only**: no new architectures, datasets or tasks,
no large searches. The tasks follow the plan in the milestone 2 report (section 6) and
`docs/handoff-final.md`. Work branch: `final-submission`. Hand-in folder: `handin/final/` (D15
pattern: the notebook reads only `handin/final/data/`, built by `python -m src.pipelines.export_final`).

| Task | Status |
|---|---|
| F1 Rule for the final model, fixed before any new result (D32) | ✅ `N-club`, seed-averaged |
| F2 Seed averaging of `N-club` (`N-club-avg`), validation (notebook 4.11) | ✅ 0.0671 vs 0.0678 ± 0.0010 per seed: consistent (−0.0007, CI −0.0008 to −0.0006) but below the seed spread, so no gain by our rule; still tied with `L-club` |
| F3 Ranking metric: Spearman per transfer window, with bootstrap CI, validation (4.12) | ✅ final 0.33 (summer 0.31, winter 0.41), `L-club` 0.34, player-only 0.17 – 0.18, "as last year" 0.12 |
| F4 Permutation importance of the final model (4.13), and errors by EA role (6) | ✅ club/fit group 0.0177 vs player group 0.0103; top inputs = Lasso's (`prev_share_tm`, `dest_pos_mv_rank`, `elo_step`, `mv_vs_dest_squad`); no role is a stable weak spot |
| F5 One worked scouting example: centre-backs for Chelsea, summer 2022 (D34; notebook 7) | ✅ `src/pipelines/build_scouting_example.py`, 11 leakage checks (mutation-tested: 7 deliberate leaks all caught) |
| F6 Final model retrained with the fixed seeds, checkpoint saved; one test evaluation (D33) | ✅ `handin/final/checkpoints/n_club_final.pt` (loaded if present, else retrained identically); test MSE 0.0628 vs 0.0719 for the bar (−0.0091, CI −0.0141 to −0.0041); Spearman 0.36 |
| F7 Final notebook `handin/final/arab_favela_final.ipynb`: clean, conclusions, limitations | ✅ 119 cells, ~1.5 min, restart-and-run-all clean; `export_final`, `package_final` |
| F8 Milestone 2 feedback | ✅ arrived and answered (2026-12-13), in the poster and the slides. (1) Train 1,854 vs data-size curve 1,576: the other 278 rows are the fixed early-stopping set (notebook 3.3); now said on slide 3 and the poster. (2) N-club and L-club tie within noise, and the linear one is easier to explain: we keep `N-club-avg` as the final model (D32, chosen before the test) but recommend the linear twin for stakeholders (slide 7, poster). (3) Spearman windows: summer = May – Dec (n = 429, 0.384), winter = Jan – Feb (n = 96, 0.200, too few to trust); on slide 5 and the poster. The notebook 4.12 text said "June – October", now fixed to "May – December" (markdown only, no re-run). (4) Goalkeepers: only one plays, so the squad features may mean something else for them. Not checked; stated as a limitation (slide 7, poster, §9) |
| F9 A3 poster and 8 slides | ✅ final (2026-12-14), on the course templates: `presentation/teamArabFavela_talk.pdf` (8 slides, 8 min, Yuri speaks all; script in `presentation/talk/script.md`) and `presentation/teamArabFavela_poster.pdf` (A1 page, printed on A3; 474 words, all text ≥ 12 pt on A3). Figures re-plotted from a copy of the final notebook (`presentation/scripts/`), numbers from its outputs. Example on slide 3 and the poster: Cucurella (predicted 0.50, played 0.49; notebook 7). His inputs are read from the notebook's `data` table, not printed in a cell (noted in `talk.tex`). Slide 6 lists all 9 Chelsea signings (MAE 0.08) so the example isn't cherry-picked. README rewritten for the final model. Due Mon 14 Dec 23:59 on Moodle; talk Wed 16 Dec, slot 5. Left: rehearsal with a timer, merge `final-submission` into `main` (the QR code points to the repo) |

### Later milestones (in this order) — pending the professor's view on scope

> **Scope check (2026-12-01):** the milestone 2 student guide (§8.1) says the final submission,
> two weeks after milestone 2, is **finishing touches only**: no new architectures, datasets or
> tasks, no large searches. The items below go beyond that. Team decision: keep them here,
> **marked pending until the professor confirms what's allowed**. The milestone 2 report's plan
> lists only in-scope finishing touches (e.g. retrain the best configuration with fixed seeds and
> save a checkpoint; clean notebook; final table and labelled figures; conclusions and
> limitations; address the M2 feedback).


1. **Team-style features and clustering:** team style vectors and clusters.
   Rich version from Wyscout for 2017/18. A multi-season version from:
   - Transfermarkt formations
   - Understat shot/xG profiles
   - Elo
   - possibly EA FC team ratings and tactics settings (§6, item 6)
2. **Team weakness features:** where each squad was weak or thin, expressed in
   player roles and positions (e.g. few minutes from ball-winning midfielders).
   With EA FC (D11), roles can be described for every position in every
   season, not only for Wyscout 2017/18.
3. **Neural fit model** (§8, steps 2–3): player and team encoders, then
   ranking. Milestone 2 builds only step 1, the plain MLP.
4. **Evaluation:**
   - a single run on the time-based test season (D10)
   - case studies ranking candidates for 2–3 teams
   - a comparison with the rich-feature Wyscout 2017/18 model
   - limitations and the poster

Rough timing from the proposal: features weeks 6–7, neural model weeks 8–10,
tuning weeks 11–12, back-test and case studies week 13, poster week 14.

### Already built, outside the milestones

- **Club context** (`notebooks/side_work/02_club_context_features.ipynb`,
  `src/features/club_context.py`): ClubElo team strength and destination
  manager tenure. No standalone gain on the 276 transfers (checked before
  D16). Kept for fit features and error analysis (D4), and reusable for every
  season.

**Result to keep in mind:** neither the linear regression nor the club context
beats the constant mean on the milestone 1 transfers, and the professor agrees
that with 267 rows and player-only features the average should win. Whether
that is a data problem or an information problem is what M2.7 answers; the
project's value has to come from **player–team fit** and from **more data**.

## 3. Decisions

### Open

- **D3. Manager at summer transfers** (low priority): 21% of transfers have a
  different manager before and after the move. Keep the strict pre-transfer
  definition, or use the manager in the first game after the transfer?
### Made

- **D35. What the model is for: "if signed, how much would he play?"** (2026-12-09, team decision):
  - The model predicts, for a given player and club, his playing-time share **if the transfer
    happens**. It knows nothing about price, availability or how well he would play, so it is
    **not** a recommender of the best players to sign (the Chelsea example showed it: the top of
    the ranking were players who weren't for sale).
  - Ranking possible signings by predicted minutes stays meaningful ("of these, who would play
    most?"), so Spearman (F3) stays. The notebook, poster and slides use this framing.
  - Notebook polish at the same time: milestone 2 scaffolding removed (worksheet map, leakage demo,
    agreement with milestone 1's roles), tables and older "What this shows" cells shortened, imports
    moved to the setup cell. No result changed.
- **D34. The scouting example: club, position and window** (2026-12-09, team decision):
  - **Position: centre-backs**, i.e. Transfermarkt position `Defender` (the model's input) **and** an
    EA role of `Defensive centre-back`, `Ball-playing centre-back` or `Aerial centre-back` in
    2021/22. Full-backs are left out. First version: strikers (`Attack` + penalty-box or
    pace-and-power striker); none of those 189 candidates joined Chelsea, so nothing could be
    checked. The team switched to centre-backs **because Chelsea signed two in that window**
    (Koulibaly and Fofana, both validation transfers), so the example has an observed outcome: where
    the real signings rank, and their predicted vs actual share. Chosen before any centre-back was
    scored. Caveat for the text: a high rank for a real signing is weak evidence, because clubs sign
    valuable players and value rank drives the model.
  - **Club: Chelsea (Transfermarkt 631), chosen by the team.** First plan: a club drawn at random
    (seed 42) among the 84 clubs in a big-5 league in both 2021/22 and 2022/23, to avoid
    cherry-picking. The draw gave Borussia Mönchengladbach, and its top 10 were all stars worth more
    than every Gladbach attacker (Lewandowski, Kane, Haaland, ...): the model predicts minutes *if
    signed* and never sees the price (transfer fee not used), so the shortlist was unrealistic for
    that club. The team then chose Chelsea, a club that could afford the whole candidate pool, so the
    "if signed" question is realistic. The notebook says so openly. The model and the candidates'
    features were not changed.
  - **Window:** the summer 2022 window of the validation season, transfer date t = 2022-07-01, so
    the model trained on the training seasons only scores it. Never the test season.
  - **Candidates:** every player-season with ≥ 450 big-5 league minutes in 2021/22 (the funnel's
    rule) who fits the position, is not already at the club, and has a market value. Features
    computed with the same code and time windows as the transfers' (pseudo-transfers), checked by
    `check_leakage.py`. Shown: the top 10 by predicted playing time, each with its fit features; what
    actually happened is shown afterwards, never used.
  - It is an **illustration of how the model is used**, not a new result.
- **D33. The one test evaluation of the final submission** (2026-12-09, written before running it):
  - The test season was used once in milestone 2. The guide allows one evaluation "for the final
    models only", so **one cell** evaluates on test, after every choice of F1 – F5 has been made on
    validation.
  - **What it reports:** `N-club-avg` (the final model; its test MSE is the only genuinely new test
    number), next to the milestone 2 rows (constant mean, recent-seasons mean, M1 model, R0,
    `N-club` per seed, `L-club`) recomputed from the same, unchanged models. Plus, for the same
    models, Spearman per transfer window, and the final model's errors by EA role.
  - Nothing is changed, chosen or re-run after it. `N-roles` and the runs not shown stay
    validation-only.
- **D32. The final model: `N-club`, seed-averaged** (2026-12-09, team decision, fixed before F2 – F5):
  - `N-club` and its linear twin `L-club` are tied within noise (validation 0.0678 ± 0.0010 vs
    0.0666; test 0.0634 vs 0.0642).
  - **Rule:** this is a deep-learning course and the project's model is the network, so the final
    model is `N-club` with its 5 seeds' predictions averaged (`N-club-avg`), whatever F2 – F5 show.
    `L-club` stays in every results table as the tied linear twin, and the report says openly that
    the gain comes from the club and fit features, not from the network.

- **D31. Experiment names in the hand-in, and notebook polish** (2026-12-02, team decision):
  - **Why:** the course worksheet already uses E1 – E9 for its exercises, so our E1 – E7 were
    confusing. The notebook also referred to this plan and to decision numbers the professor can't
    see.
  - **New names** (notebook, run table, report; this plan keeps the old names in its history):

    | Old | New run | Change |
    |---|---|---|
    | E1 | `size-267` … `size-1576` | data-size curve |
    | E5 (= R1) | `N-flag` | + `subs_flag` |
    | E3 | `N-club` | + club and fit features (best) |
    | E4 | `N-EA` | + EA FC ratings |
    | E2a / E2b | `L-lasso` / `N-wd` | Lasso / weight decay |
    | E6 | `N-roles` | + role-level competition |
    | E7 | `N-squad` | squad at the transfer date |

    Linear twins keep their names (`L-flag`, `L-club`, `L-EA`, `L-roles`, `L-squad`).
  - **Polish:** the 15 "notes for the write-up" cells became final "What this shows" cells, using
    only numbers shown in outputs (new outputs added for this: agreement with milestone 1's roles,
    mean y with nobody in his role, the Lasso weights, players' age in the worst mistakes); the
    preprocessing pipeline is defined once; the feature list and the check report are shown as
    summaries; the run log is shown once (7.7); dropped: the error breakdowns by destination
    strength and by value rank, and E7's breakdown by players removed. Every validation and test
    number checked identical before and after. Output strings in `registry.py` and
    `check_leakage.py` no longer carry decision numbers (the code comments still do).
  - **Restructured to the guide's six notebook sections** (§8 table; 148 → 101 cells): 1 Setup,
    2 Data (sizes, label per split, subset justification, leakage checks), 3 Verification
    (duplicates, refreshed baselines, R0, batch, initial loss, overfit, shuffled labels),
    4 Experiments (seeds and CI, data-size verdict, the experiments in 3 cells each, learning
    curves of the best model, run table), 5 Results (test table), 6 Error analysis, then a closing
    "Towards the final submission" part with the plan and the role profiles (useful for the
    scouting example). Cut: learning-rate check, ridge penalty plot, MSE split into level shift and
    ranking, preprocessing-means table (now an assert), second decoded batch, per-seed tables of the
    experiments, role playing-time and milestone 1 comparison tables (agreement score kept). The
    learning curve is now `N-club`'s (the guide asks for the best model), with R0's validation curve
    for contrast. All other numbers checked identical.
  - **Trimmed to the scouting storyline** (team decision; 101 → 96 cells): `N-squad` (D30) and
    `N-wd` (D27) are no longer shown, only named in one sentence in 4.3 with their numbers; their
    code, data and leakage checks stay. `L-lasso` stays, with a chart of the 16 inputs it keeps, so
    the features that matter are visible.
- **D30. The squad at the transfer date, and E7** (2026-12-02):
  - **Why:** E3's squad features count season S's squad, so players who
    had already left the destination still counted as competition. The
    fit features carry E3's signal, so cleaning them was the most
    promising change left.
  - **Rule** (`src/features/club_features.py`, `departures`): an
    incumbent is removed when his latest Transfermarkt move to or from
    the destination, dated **strictly before t**, is a move away from it,
    dated after his last league game for it in season S.
    - A player who left and came back before t stays. A fixed 300-day
      window would have removed 2,392 such players, mostly loanees
      returning on 30 June.
    - Loan returns from the destination count as departures.
    - Departures dated on or after t are kept: not known at t.
    - Arrivals are not added (team decision: departures only).
  - **Columns:** `dest_pos_fte_at_t`, `dest_pos_mv_rank_at_t`,
    `mv_vs_dest_squad_at_t`; audit columns `dest_n_departed`,
    `dest_last_departure_date` (always < t) and `dest_n_moved_elsewhere`
    (kept although recorded moving between two other clubs: 456
    incumbents in 368 transfers, departures Transfermarkt probably
    missed). E3's columns are unchanged (checked byte for byte).
  - **Removed:** 12,382 of 71,232 incumbents (17.4%), in 2,385 of 2,865
    transfers; median 4 per transfer (summer 4, winter 7). Depth in his
    position falls from 3.15 to 2.66 full-time players on average.
  - **Checks:** 5 new in `check_leakage` (37 pass): departure dated
    before t; date recorded exactly when someone was removed; depth
    never rises; `dest_pos_fte_at_t` and `dest_n_departed` recomputed
    from raw on 100 transfers by an independent per-row rule. Mutation
    tests: same-day departures leaking in, returns ignored, audit date
    on t, count wiped, depth raised: each is caught by at least one check.
  - **E7 = E3 with the three squad columns replaced by the `_at_t`
    versions (team decision: replace, not add):** 0.0684 ± 0.0010 vs
    0.0678 ± 0.0010, difference +0.0006 (−0.0004 to +0.0016): **no
    gain**. The linear model agrees (0.0668 vs 0.0666; +0.0003, −0.0007
    to +0.0012). Correlations with y barely move (value rank 0.276 →
    0.284, value vs squad 0.278 → 0.268).
  - **Reading:** the departures are real and measured, but correcting
    them doesn't help. A possible reason (not tested): clubs replace the
    players they lose, so the squad without arrivals isn't closer to the
    real competition than season S's squad. The largest squad-related
    errors are the transfers with no squad features at all (promoted
    clubs), which E7 can't change.
  - **Test:** validation only, like E6. E3 stays the best model.
- **D29. Second clustering: player roles from EA FC, and E6** (2026-12-01):
  - **Why:** the fit features carry E3's signal but compare a player only
    within 4 broad positions. Roles from EA exist for every season and
    every squad (milestone 1's Wyscout roles cover 2017/18 only). Done in
    milestone 2 because the guide limits the final submission to
    finishing touches.
  - **Method** (`src/features/eafc_roles.py`):
    - **Population:** every regular player-season (≥ 450 league
      minutes, any league) matched to EA: 34,627 player-seasons. The EA
      link was extended with pass 1 (date of birth + name) to the
      destination squads' regulars, +6,370 players.
    - **Position per season** from EA's position list, not the 2026
      Transfermarkt snapshot.
    - **Profile shape:** attributes standardised within the edition and
      the position, then each player's own mean subtracted. Without that
      the clusters sorted players by quality (Messi, Kane, Lewandowski and
      Salah in one cluster).
    - **k-means** per position (seed 42, 20 starts), fitted on the
      training seasons; other seasons are assigned to the nearest
      centre.
    - **k:** the largest stable k (bootstrap ARI 0.915 / 0.891 / 0.891;
      the next k drops to 0.69 for DF and 0.83 for FW; k = 6 was the
      largest tested for MF). That gives DF 5, MF 6, FW 4, plus one
      goalkeeper role. Roles are named by anchor players.
  - **Roles:**
    - DF: overlapping full-back (Alba), playmaking full-back (Alaba),
      ball-playing centre-back (Hummels), defensive centre-back (Ramos),
      aerial centre-back (Zouma)
    - MF: creative (De Bruyne), deep playmaker (Kroos), holding
      (Busquets), ball-winning (Kanté), box-to-box (Goretzka), wide
      (Cuadrado)
    - FW: creative forward (Messi), penalty-box striker (Lewandowski),
      wide forward (Salah), pace-and-power striker (Vardy)
  - **Agreement with milestone 1's Wyscout roles** (2017/18): modest,
    ARI 0.20 / 0.14 / 0.20. Broad lines agree, detail differs: EA rates
    ability, Wyscout counts actions shaped by team possession (D14).
  - **E6 = E3 + `dest_role_fte`, `dest_role_mv_rank`:** 0.0677 ± 0.0006 vs
    0.0678, difference −0.0000 (−0.0008 to +0.0007): **no gain**. The
    linear model agrees. With ~1–2 regulars per role, the role rank says
    less than the position rank (r 0.19 vs 0.28), and "nobody in his
    role" doesn't raise playing time on average (0.48 vs 0.48).
  - **Test:** validation only. E6 was added after the test look (team
    decision), so it is not in the test table. E3 stays the best model.
    The roles stay as a description for scouts: who a player is, and
    where a squad is thin.
- **D28. Test-season evaluation (M2.11), done once** (2026-12-01):
  - **Protocol (team decision):** the validated models, trained on the
    training seasons only (no refit on train + val). The networks are
    retrained with the same seeds and asserted to reproduce their
    validation predictions exactly. All test predictions come from one
    cell, and nothing was changed after seeing them.

    | Model | Val MSE | Test MSE | vs bar on test (paired 95% CI) | Overestimated ≥ 0.25 |
    |---|---|---|---|---|
    | Constant mean | 0.0769 | 0.0741 | +0.0022 (+0.0009 to +0.0035) | 28.2% |
    | Recent-seasons mean (bar) | 0.0750 | 0.0719 | – | 26.1% |
    | M1 model (linear, F0) | 0.0767 | 0.0696 | −0.0022 (−0.0056 to +0.0011) | 27.6% |
    | R0 (network, F0) | 0.0767 | 0.0701 ± 0.0012 | −0.0018 (−0.0058 to +0.0021) | 28.6% |
    | **E3 (network, F0 + flag + club)** | 0.0678 | **0.0634 ± 0.0009** | **−0.0084 (−0.0134 to −0.0034)** | 19.0% |
    | Linear, F0 + flag + club | 0.0666 | 0.0642 | −0.0077 (−0.0128 to −0.0025) | 20.0% |
  - **Reading:** E3's gain holds on the unseen season, and validation was
    honest: every model scores slightly better on test, and the order is
    the same. The network and its linear twin are equal within noise.
  - **Error analysis:**
    1. **Predictions shrink to the middle** (sd 0.12 vs 0.27): players
       who barely played are overestimated by 0.35, regulars
       underestimated by 0.29. Calibration is good in the middle.
    2. **Moves out of the five main leagues** are worse than the bar
       (MSE 0.093 vs 0.081; 37% overestimated). The worst misses are
       veterans moving abroad.
    3. **Missing squad features** (mostly promoted clubs): MSE 0.088 vs
       0.060.
    4. **Big signings are underestimated** (e.g. N. Jackson to Chelsea):
       the fee signals intent, but it isn't known when ranking
       candidates, so it isn't used.
    5. **Goalkeepers are hardest** (MSE 0.105).
  - **For future work** (pending the scope check above): team-side fit
    (thin positions, style) and signals of the club's intent.
- **D27. E2: Lasso and weight decay, run as diagnostics on the rich
  feature sets** (2026-12-01):
  - **Scope (team decision):** the plan had E2 on the player-only models
    (M1 model, R0), which carry almost no signal. To find out which
    features carry E3's signal, E2a is Lasso vs linear regression on all
    features (F0, flag, club, EA), and E2b is weight decay on E3. One
    change each. Penalty strengths are never chosen on validation: Lasso
    by leave-one-training-season-out CV (α = 0.01), weight decay on the
    stopping set from {1e-4, 1e-3, 1e-2, 1e-1}.
  - **E2a:** val 0.0678 vs 0.0667 for the plain linear regression
    (+0.0011, paired −0.0019 to +0.0041), so no gain; it still beats
    the bar. It keeps 16 of 115 input columns:
    - 4 of the 6 club / fit features (value vs squad, Elo step, value
      rank in position, destination Elo)
    - 5 of 43 EA columns, all small
    - the strongest weight is `prev_share_tm`: last year's playing time
      matters once it's corrected for the step up or down (it was the
      worst baseline on its own)
  - **E2b:** the stopping-set error is flat across the decays (0.0637),
    and validation changes by −0.0001 (0.0677 ± 0.0011): no gain. Early
    stopping (~10 epochs) already regularises enough.
  - **Section 7 summary:** E3 (network 0.0678; the linear regression on
    the same features 0.0666) are the best models and go to M2.11.
- **D26. EA FC (M2.8) and E4: no gain over E3** (2026-12-01):
  - **Data:** Kaggle version 4 (MD5-pinned zip; Kaggle token in
    `~/.kaggle/`, never in the repo). One update per edition, at launch,
    so season S gets the launch ratings of September S, the latest
    update on or before 15 May S+1. No leakage (8+ months before the
    window), but about a season staler than the Transfermarkt features.
    All feature seasons are covered, including 2014/15, which the plan
    had wrongly excluded.
  - **Matching:**
    - **Pass 1:** same date of birth, name ≥ 80, a clear winner. It
      links 5,161 of the 5,412 population players.
    - **Reep, dropped:** the team chose Reep for the remaining
      players, but its `key_sofifa` column is not the SoFIFA id
      (Messi 229397 vs 158023, Ronaldo 201200 vs 20801). It agreed
      with only 2 of 1,690 pass-1 links, all of which are right.
    - **Pass 2 instead (team decision):** same birth year, name ≥ 90,
      and club agreement in at least one season. +198 links, all
      checked by eye, including three pairs of twins with a shared
      birth date, each matched correctly by club.
    - **Total:** 99.0% of the population and 99.2% of the transfer
      players (1,741 of 1,755). Club agreement: 90% of player-seasons;
      every disagreement we looked at was a club alias (Rennes, Brest)
      or a move or loan around the September snapshot.
  - **Features:** 43 columns: the 29 outfield and 6 goalkeeping
    attributes, overall and potential (all standardised per edition),
    height, weight, weak foot, both work rates, and `ea_available`.
  - **E4 = E3 + EA:** 0.0678 ± 0.0006 vs 0.0678 ± 0.0010, difference
    0.0000 (−0.0020 to +0.0019): no gain. The linear model agrees
    (0.0667 vs 0.0666). The quality EA measures (`overall` r = 0.16) is
    already in the market value and the fit features, more up to date.
    The style ratings hardly relate to playing time. **E3 stays the
    best run.** For future work, this points to team-side fit
    (weaknesses, style), not more player detail.
- **D25. Club and fit features (M2.9) and E3: the first model to beat the
  bar** (2026-12-01):
  - **Features** (`src/features/club_features.py`; dated before the
    transfer, checked by script and notebook):
    - `to_elo`, `from_elo`, `elo_step`
    - `dest_pos_fte`: the destination's league minutes in his position
      in season S ÷ 90 × its games
    - `dest_pos_mv_rank`: his value rank among the destination's regulars
      (≥ 450 minutes) in his position
    - `mv_vs_dest_squad`: his log value minus the regulars' median
    - **Limitations:** positions are the 2026 snapshot, and season S's
      squad stands in for the squad at the transfer date (tested in E7,
      D30: removing the players who had left gives no gain).
  - **ClubElo links:** re-matched for all 292 clubs. 16 hand-checked
    overrides added (e.g. Eintracht Frankfurt and Villarreal, rejected
    only because of a close runner-up). Gaziantep FK is left unlinked:
    ClubElo's candidate is a different club.
  - **Coverage:** Elo 99.7% (destination) and 96.8% (selling club);
    squad features 88.8%. The rest are mostly clubs promoted from a
    league we don't track; they get a missing indicator.
  - **Results** (validation, 5 seeds):

    | Run | Val MSE | vs R1 (paired 95% CI) | vs bar (paired 95% CI) |
    |---|---|---|---|
    | R1 = R0 + `subs_flag` | 0.0747 ± 0.0014 | – | −0.0003 (−0.0047 to +0.0041) |
    | **E3 = R1 + club features** | **0.0678 ± 0.0010** | −0.0069 (−0.0120 to −0.0017) | −0.0072 (−0.0132 to −0.0015) |
    | Linear + `subs_flag` + club (side check) | 0.0666 | −0.0069 vs the linear model + flag (−0.0114 to −0.0025) | −0.0084 (−0.0140 to −0.0029) |
  - **Reading:** the information about the destination does what more
    rows couldn't (D23), cutting the error by 9%. The signal is in the
    fit features: on training rows, the value rank and value vs squad
    correlate 0.28 with playing time, the destination's Elo −0.14, squad
    depth ~0. The linear model is as good as the network, slightly
    better: the gain comes from the features, not the network. Report
    this honestly.
  - **E3 is the new reference** ("best run so far") for E4.
- **D24. E5 result; `subs_flag` stays in the reference** (2026-12-01,
  M2.10):

  | Run | Val MSE | Mean error | vs reference (paired 95% CI) | vs bar (paired 95% CI) |
  |---|---|---|---|---|
  | R0 | 0.0767 ± 0.0007 | +0.063 | – | +0.0017 (−0.0027 to +0.0061) |
  | E5 = R0 + `subs_flag` | 0.0747 ± 0.0014 | +0.019 | −0.0020 (−0.0045 to +0.0006) | −0.0003 (−0.0047 to +0.0041) |
  | M1 model + `subs_flag` (side check) | 0.0735 | +0.029 | −0.0031 (−0.0048 to −0.0015) | −0.0015 (−0.0051 to +0.0019) |
  - **Reading:** the flag removes most of the level shift. For the network
    the gain beats the seed spread, but its interval just includes zero,
    so by our rule it is no gain. The seed spread also doubled, since the
    flag is learned from one season. For the linear model the gain is
    clear. Nothing beats the bar beyond noise yet.
  - **Decision (team, as the brief allows: "unless you say so
    yourselves"):** keep the flag. **R1 = R0 + `subs_flag`** is the
    reference for E3 and E4. Reasons:
    - the linear model's clear gain
    - the football reason, and the professor's suggestion
    - it keeps the drift from making new features look useful just by
      absorbing the level shift

    The notebook states this next to the result.
- **D23. Data-size verdict: short of information** (2026-12-01, M2.7):
  - **Setup:** constant mean, M1 model and R0 on random subsets of R0's
    1,576 training rows (267, 394, 788, 1,182, 1,576), 5 draws each. The
    validation season and stopping set are fixed; each subset refits its
    own preprocessing. The reading rule was fixed before the run.

    | Model | 267 rows | 50% | 100% | Fall 50% → 100% (2× spread) | vs constant mean at 100% (paired 95% CI) |
    |---|---|---|---|---|---|
    | M1 model | 0.0808 | 0.0775 | 0.0763 | 0.0012 (0.0038) | −0.0005 (−0.0040 to +0.0028) |
    | R0 | 0.0778 | 0.0785 | 0.0767 | 0.0018 (0.0046) | −0.0001 (−0.0040 to +0.0038) |
    | Constant mean | 0.0774 | 0.0771 | 0.0768 | | |
  - **Reading:** flat, and no better than the mean, so **short of
    information**. Milestone 1's linear regression lost partly to the
    small sample: at 267 rows it overfits, with training error 0.012
    below validation. But more rows only bring it up to the mean, not
    past it.
  - **Without the level shift,** both models improve with more rows
    (error variance 0.0727 at full size vs the mean's 0.0746), but by
    only ~0.001–0.002 per doubling, while the drift costs ~0.004.
  - **Decisions:**
    - D13 is not revisited: about 2× the rows would gain about one seed
      spread.
    - No bigger network.
    - Experiment order: E5 (`subs_flag`) → E3 (club features) → E4 (EA
      FC) → E2 (Lasso, now a diagnostic).
  - **A slip, corrected:** the first run of the verdict code compared
    the models with the mean without the noise check, and printed "beats
    the constant mean" for a gain of 0.0005. The rule we fixed (§4: a
    gain inside its interval is no gain) needs the paired bootstrap, so
    the code now uses it. The rule itself didn't change.
- **D22. R0 and its sanity checks** (2026-12-01, M2.6):
  - **R0:** 2 hidden layers of 32 (ReLU), sigmoid output with its bias at
    logit(training mean), Adam (learning rate 1e-3), batch 64, MSE, at most
    300 epochs. 16 inputs: F0 plus 2 missing-value indicators and 4 position
    columns.
  - **Early stopping** on a fixed random 15% of the training rows (seed 42,
    278 rows; patience 20, best weights kept). The validation season is
    never used inside a run, so the network's validation score is as honest
    as the baselines'. All later runs use the same stopping set.
  - **Checks**, all passing:
    - initial loss 0.0775 = Var(y) (0.0782 with bias 0, as expected)
    - one batch of 32 overfitted to 0.000002
    - shuffled labels 0.0775 ± 0.0004, no better than the mean (0.0769)
    - learning curves over epochs, discussed below
  - **R0:** validation 0.0767 ± 0.0007 over seeds 42–46, the same as the
    linear regression. Against the bar: +0.0017 (paired bootstrap −0.0027
    to +0.0061). It is too optimistic by ~0.06, like the linear models.
  - **Learning curves:** the training and stopping-set errors fall for
    ~25 epochs, but the validation error rises from epoch 1. What the
    network learns from 2014/15 – 2020/21 doesn't carry over to 2021/22.
    Part of it is the label drift, part is overfitting to the training
    seasons.
  - **Run log:** `handin/milestone2/run_log.csv` is written by the notebook,
    so the zipped folder still runs on its own (replaces
    `experiments/run_log.csv`).
- **D21. Baselines and the bar for milestone 2** (2026-12-01, M2.5):
  - **Ridge's penalty** is chosen inside the training seasons
    (leave-one-season-out CV, α ≈ 560), so validation stays an honest score
    for every baseline.
  - **Uncertainty:** a 2,000-sample bootstrap of the 486 validation
    transfers (seed 42); differences vs the constant mean use a paired
    bootstrap.

    | Model | Val MSE | Δ vs constant mean (95% CI) | Mean error |
    |---|---|---|---|
    | Constant mean | 0.0769 | – | +0.048 |
    | **Recent-seasons mean** (2019/20 – 2020/21) | **0.0750** | −0.0019 (−0.0034 to −0.0005) | +0.018 |
    | Mean per position | 0.0764 | −0.0006 (−0.0021 to +0.0009) | +0.047 |
    | Plays as much as last year | 0.1306 | +0.0537 (+0.0401 to +0.0683) | +0.030 |
    | M1 model (linear regression on F0) | 0.0767 | −0.0003 (−0.0039 to +0.0032) | +0.063 |
    | Ridge on F0 | 0.0758 | −0.0011 (−0.0042 to +0.0018) | +0.058 |
  - **Reading:** with 10× more rows, the player features alone still don't
    beat the mean beyond noise. The only significant gain is the
    recent-seasons mean, and it only removes the level shift from the label
    drift. The linear models are too optimistic by ~0.06, which costs them
    ~0.004 of MSE; without that shift their error variance (0.0727 for
    the linear regression) is below the mean's (0.0746). So F0 carries a
    little signal that the drift hides. That makes `subs_flag` (E5) worth
    testing early.
  - **The bar:** the recent-seasons mean, validation MSE 0.0750.
- **D20. Season features stop at the transfer date** (2026-12-01, M2.4):
  - **The finding:** big-5 seasons often end after 15 May (1,864 transfers
    have feature-season games between 15 May and their transfer, which is
    fine). But LaLiga 2019/20 resumed in June–July 2020, so 3 transfers had
    654 feature-season minutes played **after** their transfer date.
  - **The rule:** for a player who moved in the window after season S, his
    season-S features count only league games dated before his transfer.
    Each player has at most one transfer per window, so the table keeps one
    row per player-season; only those 3 rows changed.
  - **Not changed:** the funnel's "≥ 450 big-5 minutes in S" still uses
    the whole season, so the rows and the split stay the same. For 2 of
    the 3, the minutes before the transfer are under 450. It's a selection
    rule, never a feature, and it is listed with the others in the check
    report.
  - **Leakage demo on the full data** (validation season, linear
    regression on F0):

    | Model | Validation MSE |
    |---|---|
    | Always predict the training mean | 0.0769 |
    | Linear regression, value at the transfer | 0.0767 |
    | Linear regression, value one year later (leak) | **0.0688** |

    The leak "wins" by 0.008, more than F0 gains over the mean. This is a
    preview, not the M2.5 result: the linear regression barely moves from
    the mean.
- **D19. Market value and "starts" in F0** (2026-12-01, M2.3):
  - **Market value:** `log_mv` = the latest Transfermarkt valuation dated
    on or before `transfer_date − 7 days` (`MV_LAG_DAYS`). For 2,643 of the
    2,865 transfers the latest valuation falls between 15 May and the
    transfer, mostly Transfermarkt's June end-of-season update. That update
    reflects the feature season and a scout would see it, so a 15 May cutoff
    would throw away current information for a value up to half a season
    old. The 7-day lag drops valuations that may react to the move itself
    (109 within 7 days, 35 on the same day). The change from milestone 1's
    rule ("on or before the transfer date") alters `log_mv` in 67 rows.
  - **Starts:** Transfermarkt `appearances` has no starter flag; it is in
    `game_lineups`, which we don't download. Adding it now would mix a newer
    snapshot with the pinned one (D5), since Transfermarkt's URLs serve the
    latest files. `fs_minutes_per_app` stands in for it: regular starters
    average ~80 minutes per appearance, substitutes ~25.
  - **Checks:** league goals match the real totals (Kane 30 in 2017/18,
    Salah 32, Messi 36 in 2018/19, Lewandowski 41 in 2020/21). On the 267
    milestone 1 transfers, Transfermarkt vs Wyscout correlate 0.999
    (minutes), 0.998 (goals per 90) and 0.90 (assists per 90; the sources
    credit assists differently).
- **D17. Data-size verdict first** (2026-12-01, from the professor's answer
  to milestone 1):
  - Our report proposed three experiments: Lasso, new features, and ≈ 10×
    more rows. The professor asked for the rows first, because they answer
    whether we are short of data or short of a model.
  - So the first experiment on the full data is E1 (M2.7): baselines and the
    MLP on random training subsets from 267 rows (milestone 1's size) up to
    all 1,854, scored on validation. Lasso (E2) and new features (E3, E4)
    follow and are interpreted through it.
  - It also provides criterion 2's learning curve over training-set size.
- **D18. Substitution rule: one before/after-2021 flag** (2026-12-01, the
  professor's suggestion), not a per-season feature:
  - `subs_flag = 1` if the transfer window starts in 2021 or later (feature
    season ≥ 2020/21, i.e. `transfer_date` ≥ 2021-05-15, label seasons
    2021/22 on), else 0.
  - A per-season feature can't work with a time split anyway: validation
    and test seasons never appear in training.
  - Label season 2020/21 also had five substitutes in most leagues; it is
    already marked by `covid_label` (feature season 2019/20). The two flags
    don't overlap, and together they mark every label season with five
    substitutes.
  - Only 348 training rows (feature season 2020/21) have `subs_flag = 1`,
    while every validation and test row does. In effect it is a level shift
    learned from one season; say so in the report.
  - The drift was seen in the per-split label table the rubric asks for,
    which includes test. The flag is fixed by the rule date, not tuned, and
    its effect is judged on validation only (E5).
- **D9. COVID-affected labels: keep with a flag** (2026-11-18). Transfers
  after the 2018/19 and 2019/20 seasons have labels in the stoppage, or in
  seasons with 5 substitutes, crowded fixtures and no fans. They stay in the
  training data with `covid_label = 1`; validation results are reported with
  and without them.
- **D10. Multi-season split: time-based, test = transfers after 2022/23**
  (2026-11-18). Replaces the random split from milestone 2 on; `split.csv`
  stays the milestone 1 split.
  - **Train:** transfers after feature seasons 2014/15 – 2020/21.
  - **Validation:** transfers after 2021/22 (≈ 500), for every choice.
  - **Test:** transfers after 2022/23 (≈ 540, normal 2023/24 labels), used
    once, in M2.11.
  - Why: the largest and most recent test set, and it tests what a scout
    would do: train on the past, predict the next window. Cost: Understat
    stops at 2020/21, so validation and test rows have no Understat
    features; Understat is at most an optional add-on (§6 puts it last).
  - The same player can appear in different seasons on different sides of
    the split; acceptable for a time split, and reported.
- **D13. Selling clubs: big 5 only** (2026-11-18). ≈ 2,800 transfers instead
  of up to ≈ 5,800: EA's licensed leagues change by edition (e.g. Russia
  removed in 2022, generated names for some Brazilian players), so outside
  the big 5 the features would be patchy. Destinations can be any league
  Transfermarkt tracks. Per-season counts (D7 method, 2026-11-04, big 5 /
  other): 2015/16 202 / 204, 2016/17 264 / 262, 2017/18 282 / 281, 2018/19
  343 / 336, 2019/20 297 / 322, 2020/21 389 / 474, 2021/22 499 / 531,
  2022/23 539 / 568. Revisit only if the learning curve shows we're
  data-limited.

- **D1. Milestone 1 data** (2026-10-21): keep the current window (transfers
  15 May 2018 – 15 Feb 2019, ≥ 450 Wyscout minutes) with a small model.
  N = 278, then 276 after the league-only label (D2), then 267 after removing
  loan pass-throughs (D16). More data comes from D7, not from relaxing filters.
- **D4. Elo** (2026-10-21): keep the code and columns. Use them inside fit
  features (e.g. player level vs destination level) or for error analysis.
  Don't add them to the model on their own: no gain in cross-validation on
  the 278, re-checked on the 276 after D2.
- **D5. Data pinning** (2026-10-20/21):
  - Transfermarkt snapshot of 2026-09-05, checked by MD5
  - ClubElo archive commit `2e8632b`, checked by MD5
  - Understat repo commit `87960c2`, pinned by commit
- **D6. Milestone 1 clustering = player roles** (2026-10-21), not team styles.
  - ~1,900 players with ≥ 450 minutes vs only 98 teams, so the clusters are
    more stable.
  - Every milestone 1 transfer has a Wyscout player, so coverage is 100%.
  - Per-90 stats already exist.
  - Team weakness features will be expressed in roles, so roles are needed
    first anyway.
- **D7. More data after milestone 1** (2026-10-21): build a multi-season
  dataset (2014/15 – 2020/21 feature seasons) from Transfermarkt + Understat,
  instead of extra Wyscout tournaments, summer 2019 only, or StatsBomb.
  - Why: the bottleneck is Wyscout's single season, not missing players.
  - Estimated N per feature season: 172, 202, 264, 282, 343, 297, 389, so
    ≈ 1,950 in total. The method was checked against milestone 1 (282
    estimated vs 278 actual).
  - Trade-off: players are described less richly (Understat is mostly about
    attacking; no passes, duels or touch locations), so defenders are weakly
    described. Wyscout 2017/18 stays the rich, interpretable layer.
- **D2. Label counts league games only** (2026-11-04):
  - **Definition:** y = the player's league minutes for the new club ÷ (90 ×
    the club's league games) in the 365 days after the transfer, capped at 1.
    League = Transfermarkt `competition_type == "domestic_league"`.
  - **Why:** a player isn't penalised for cup or European games he wasn't
    registered for.
  - **Scope:** `prev_share_tm` (the year before the move) uses the same rule.
    Notebook 01's config flag `LABEL_LEAGUE_ONLY` switches it.
  - **Effect on milestone 1:**
    - N 278 → 276. The two dropped transfers were moves to Dinamo Zagreb,
      whose league Transfermarkt doesn't track. Under the old rule they got
      y = 0 from European games alone: fake zeros, now removed.
    - The other labels barely changed (correlation 0.991). Goalkeepers
      changed most (+0.03), as backup keepers often play the cups.
  - **Split and baselines:** `split.csv` was regenerated (220 / 56; only 28
    of the 56 test transfers are the same as before) and the baselines
    re-run:

    | Model | Cross-validation MSE | Test MSE |
    |---|---|---|
    | Constant mean | 0.0815 ± 0.0087 | 0.0973 |
    | Linear regression | 0.0865 | 0.1012 |

    Test MSE rose from 0.0833 mostly because the 56-transfer test set was
    reshuffled. It's a reminder of how noisy that test set is.
  - **Multi-season estimates:** D7 and D11 were computed with the old rule;
    expect slightly lower N.
- **D12. EA FC in milestone 1, used lightly** (2026-11-04):
  - Add the EA FC dataset in milestone 1 for the 2017/18 players, matched to
    Transfermarkt by date of birth + fuzzy name (§6, item 6). Use the latest
    update dated on or before 15 May 2018 (§4, Leakage).
  - Two uses only:
    1. an **outside check on the Wyscout role clusters** (§5, step 5)
    2. **optional** extra baseline features: at most the six summary
       ratings (pace, shooting, passing, dribbling, defending, physic),
       within the ≤ 20-input rule. Kept only if they beat the baseline in
       cross-validation.
  - The clustering itself stays Wyscout-based, and no milestone 1
    deliverable depends on EA. If the add-on causes trouble, drop it.
  - **Outcome:** not done in milestone 1. The EA work moved to M2.8 for
    every season; the 2017/18 role check (§5, step 5) can reuse it.
- **D8. Understat is acceptable** (2026-11-04, approved by the professor):
  use the published copy (`douglasbc/scraping-understat-dataset`, commit
  `87960c2`) for the course project. Understat's `robots.txt` asks not to be
  crawled and the copy has no licence, so the conditions stay as rules:
  - never scrape Understat ourselves
  - never commit or redistribute the files
  - credit both Understat and the copy in any write-up
- **D11. EA FC is a player-feature source for the multi-season dataset**
  (2026-11-04, approved by the professor). It **complements** Understat,
  since D8 keeps Understat. The professor accepted all three questions:
  1. the change of player-feature source
  2. EA ratings as features, even though they are expert opinions rather
     than observed events (the label stays observed Transfermarkt playing
     time)
  3. the licence: Kaggle lists CC0 (checked 2026-11-03, version 4)

  Why EA FC: Understat describes players mostly through attacking (the D7
  trade-off, weak for defenders). EA FC rates passing, defending, physical
  and mental attributes for every position, across feature seasons
  2015/16 – 2022/23. §6 item 6 describes how it's used; selling clubs
  outside the big 5 are still open (D13).
- **D16. Remove loan pass-throughs** (2026-11-05):
  - **The problem:** `flag_loan_returns` only caught a return to the club the
    player left in his previous move if it was within 400 days. Two-year
    loans ending slipped through: 13 of the 276 transfers, mostly dated 30
    June, and 69% of them had y = 0 (vs 2% for the rest). They made up most
    of the zero labels.
  - **The rule:** a transfer is a *pass-through* if the player returns to the
    club he left in his previous move (at any gap) **and leaves it again
    within 60 days** (`PASS_THROUGH_DAYS` in
    `src/pipelines/build_transfers.py`). Pass-throughs are dropped; genuine
    returns, where he stays, are kept (e.g. Spinazzola at Juventus).
  - **Where in the funnel:** after "first move per player", so the player
    drops out rather than his next move taking its place. That move's
    selling club would be the pass-through club, where he didn't play, so
    `prev_share_tm` would wrongly be 0.
  - **Effect:**
    - 13 removed at that step (464 → 451); 9 of them would have reached the
      final dataset, all with y = 0: Asano, Meret, Venuti, Sportiello,
      Caldara, Saponara, Wolf, Cristante, Mascarell.
    - N 276 → **267**; y = 0 falls from 5.4% to 2.2%; mean y 0.489 → 0.506.
    - `split.csv` regenerated (213 / 54), and the baselines re-run (D15).
      Nothing beats the average still holds.
  - **Caveat:** the rule looks up to 60 days past the transfer date. It
    decides which transfers count as signings, and is never a model feature.
- **D15. Milestone 1 hand-in** (2026-11-05), following the professor's worked
  example:
  - **Hand-in = one folder you can zip and send:** `handin/milestone1/`,
    with `milestone1.ipynb` and `data/` (4 small CSV files, ~700 KB).
    - The notebook imports nothing from `src/` and downloads nothing. It
      needs only numpy, pandas, matplotlib and scikit-learn.
    - `python -m src.pipelines.export_milestone1` prepares `data/`: it runs
      the pipeline and writes the files. They're git-ignored, so re-run it
      after any data change.
    - The k choice for the roles (silhouette + bootstrap stability) is inside
      the notebook. Its roles were checked identical, player by player, to
      `src/features/player_roles.py`.
    - Notebooks 01–03 stay in `notebooks/side_work/` as the working behind
      it; the professor doesn't need them.
  - **Kept simple (2026-11-05):** the baselines and models are written inline
    with plain pandas and scikit-learn (`src/models/` was removed). Each
    section has a "notes for the write-up" cell for the team to replace with
    their own text.
  - **Split on the player:** one transfer each, so 0 players on both sides.
    Destination-club overlap (32 of 111 clubs; 80% of test transfers) is
    reported as a caveat; the shared split is unchanged.
  - **Metric:** MSE, with the reason stated. An "overestimated by ≥ 0.25"
    count reflects that overestimating playing time is the costly mistake.
  - **Baselines in one table:**

    Numbers after D16 (267 transfers):

    | Baseline | Cross-validation MSE | Test MSE |
    |---|---|---|
    | Always predict the average (best) | 0.0756 ± 0.0096 | 0.0943 |
    | Average for his role | – | 0.0960 |
    | Linear regression | 0.0799 ± 0.0118 | 0.1041 |
    | "Plays as much as last year" (`prev_share_tm`) | – | 0.1446 |
  - **Leakage demo:** using the market value one year after the transfer
    "improves" test MSE to 0.081 (vs 0.094 for the average), showing why every
    feature must be dated before the transfer.
  - **Optimisation checks:**
    - 20-row check: about 90% fit (MSE 0.008 vs a variance of 0.083). Only
      19 independent parameters (verified rank), so an exact fit isn't
      possible.
    - SGD training curve: training MSE falls 0.183 → 0.058; validation MSE
      falls 0.214 → 0.080 but only reaches the average's level (0.079),
      never below it.
- **D14. Player roles: k and names** (2026-11-04):
  - **k per position:** defenders 4, midfielders 4, forwards 3. Each is the
    largest k that stays stable when the data is resampled (adjusted Rand
    index 0.89 / 0.79 / 0.88). Silhouette always prefers k = 2, which only
    separates central from wide players.
  - **Forwards at k = 4** would split strikers into "target striker" vs
    "finisher". That's football-meaningful, but unstable: ARI 0.62 when
    resampled, and 0.91 even with just a different random start on the same
    data, vs 1.00 for k = 3. 21 creative forwards switch sides, and two
    clusters have only ~80 players. If that distinction matters later, use
    a Gaussian mixture (soft probabilities) or a continuous feature, rather
    than a fourth hard cluster.
  - **Names and anchor players:** each role is named by the cluster
    containing its anchor (k-means numbers clusters arbitrarily).

    | Position | Roles (anchor) |
    |---|---|
    | DF | Attacking full-back (Bertrand), Defensive full-back (Zabaleta), Ball-playing centre-back (Bonucci), Defensive centre-back (Maguire) |
    | MD | Attacking midfielder (De Bruyne), Deep-lying midfielder (Busquets), Ball-winning midfielder (Saúl), Wide midfielder (Perišić) |
    | FW | Creative forward (Messi), Central striker (Kane), Wide support forward (Gerard Moreno) |
    | GK | Goalkeeper (one role, not clustered) |
  - **"Deep-lying midfielder", not "playmaker":** Kanté and Casemiro share
    that role with Busquets and Jorginho, because per-90 counts partly
    reflect team possession (see §9).

## 4. Rules for every agent and team member

### Evaluation protocol

- Milestone 1: `data/processed/split.csv` is the fixed split. Milestone 2
  onwards: the time-based split (D10) in
  `data/processed/split_multiseason.csv`, committed before any experiment
  and never regenerated unless a decision changes the rows.
- Every neural run is repeated over **5 seeds**; report validation MSE
  mean ± std. A change counts only if it beats its reference by more than
  that spread. Every run goes into `handin/milestone2/run_log.csv` (run id, the one
  change vs its reference, hyperparameters, seeds, validation MSE mean and
  std, date). **One change per run:** changing two things at once (e.g.
  learning rate and batch size) makes the result unattributable and costs
  marks.
- **All choices (features, architecture, hyperparameters, number of clusters
  when used as features) are made on training/validation data only.**
  Milestone 1 uses `RepeatedKFold(5 splits, 10 repeats, random_state=42)`, as
  in notebook 01. From milestone 2, choices use the validation season
  (2021/22, D10).
- **Preprocessing statistics** (scalers, imputation values, any encoding
  learned from data) are fitted on the training split only, then applied to
  validation and test.
- **Test transfers are used once, in the final evaluation.** Each extra look
  makes the test score less trustworthy. Never report a validation score as
  a test score.
- Metric: MSE, with RMSE also reported. The bar is the best baseline on the
  same split. On the milestone 1 split that's the constant mean
  (cross-validation MSE 0.0756 ± 0.0096; test MSE 0.0943); on the milestone
  2 split it's the recent-seasons mean (validation MSE 0.0750, bootstrap
  95% CI 0.0689 – 0.0813; D21). Compare models to it with a **paired**
  bootstrap of the difference on the same validation transfers. Quote the
  spread of the cross-validation or
  validation scores with every comparison: differences smaller than that are
  noise.
- **No-gain rule (from the brief):** a gain smaller than the seed spread
  (validation) or the bootstrap CI (test) counts as no gain, unless we say
  so explicitly. A negative result with a sound explanation is acceptable.

### Leakage

- Features use only information available **before** the transfer date.
  Write each feature's time window next to its code, and register every
  model input in `src/features/registry.py`; models take their inputs only
  from there.
- Season features describe the season before the transfer window, and only
  count games dated **before the transfer** (D20): seasons can run past
  15 May. Transfers made during a feature season are excluded, because their
  stats would mix matches from before and after the move.
- After adding or changing a feature, re-run
  `python -m src.pipelines.check_leakage`; it must report 0 failures.
- Post-transfer columns (e.g. `dest_mgr_change_in_window`) are **diagnostics
  only** and never model inputs.
- **Transfermarkt market value:** the latest valuation dated at least 7 days
  before the transfer (D19). A valuation from after the transfer is
  milestone 1's leakage demo: it "improved" test MSE from 0.094 to 0.081.
- **EA FC ratings:**
  - For each feature season, use each player's **latest EA update dated on
    or before the start of that season's transfer window (15 May)**,
    consistent with "season features describe the season that ended before
    the transfer window". In milestone 1 that's the latest update on or
    before 15 May 2018.
  - Never use an update from after the transfer: September updates (new
    game editions) often already show the player at his new club.

### Model size

- **Milestone 1 (N = 267):** small models, at most about 20 model inputs,
  regularisation, several random seeds.
- **Milestone 2 on (N = 2,865; 1,854 training rows, D13):** larger networks
  are allowed. Their size is justified by validation results and the
  data-size verdict (D17), not set in advance.

### Code and data

- Raw data is never modified. Download only through
  `src/data/download_data.py`, where every source is pinned.
- Reusable code goes in `src/`; notebooks are numbered (`01_`, `02_`, …) and
  call `src/`.
- Outputs go to `data/processed/` (model-ready) or `data/interim/` (matching
  tables and other intermediates). Only the two split files (`split.csv`,
  `split_multiseason.csv`) are committed. Never commit raw data (D8).
- **Secrets:** API keys and tokens (e.g. the Kaggle token) stay in
  `~/.kaggle/kaggle.json` or an environment variable, never in notebooks,
  outputs, reports or Git.
- **EA FC data:**
  - Downloaded only through `src/data/download_data.py`, pinned like the
    sources in D5 (Kaggle dataset version, currently 4, + MD5).
  - Needs a Kaggle API token. Document a manual download from the Kaggle
    page as the fallback.
  - Never commit or redistribute it.
  - `male_players.csv` has millions of rows: read it with `usecols` and
    explicit dtypes, and cache a filtered copy in `data/interim/`.
- Keep player, club, competition and season identifiers in every table.
- Set random seeds for clustering, training and sampling.

### Teaching

- Follow `AGENTS.md`: explain the approach and why before implementing, so the
  team can review and learn from it.

## 5. Player-role clustering (milestone 1)

**Goal:** group players into interpretable roles within each broad position,
for example "ball-winning midfielder" vs "deep playmaker".

1. **Players:** everyone with ≥ 450 Wyscout minutes in 2017/18 (the same
   threshold as the transfer dataset), not only the players who transferred, so
   the roles describe the whole league population.
2. **Positions:** cluster defenders, midfielders and forwards separately
   (Wyscout `role`). Goalkeepers are one role; their event stats don't
   separate playing styles.
3. **Features:** the per-90 stats from notebook 01, plus a few **location
   features** from the events, because counts alone mostly separate busy from
   quiet players:
   - average pitch position (x, y)
   - share of actions in the final third
   - crosses, dribbles and progressive passes per 90

   Standardise within each position. Keep it to about 10–15 features.

   **Built (2026-11-04):** `python -m src.pipelines.build_player_features`
   writes `data/processed/player_features.csv`. The code is in
   `src/features/player_features.py`, whose docstring has the exact
   definitions.
   - One row per player with 2017/18 league minutes (2,561; 1,947 with
     ≥ 450 minutes). Minutes are kept, so each user applies their own
     threshold.
   - The original per-90 columns match notebook 01 exactly for all 276
     transfers.
   - **Use `avg_width` (distance from the centre line), not `avg_y`, for
     roles:** a left-back and a right-back play the same role.
   - **Dribbles** are take-ons (Wyscout tags 503/504). **Progressive passes**
     are accurate passes ending ≥ 25% closer to goal, measured in metres.
   - **Data quirk handled:** goal kicks and goalkeeper save events have
     placeholder positions, (0, 0) or (100, 100), and are left out of the
     location averages.
   - **Known limitation:** goalkeepers' long launches count as progressive
     passes. Goalkeepers aren't clustered, so this doesn't affect roles.
   - **Sanity checks passed:** average x rises GK 12 → DF 41 → MD 53 → FW 64,
     and the leaders look right:
     - dribbles: Neymar, Januzaj, Messi
     - crosses: Candreva, Marcelo, Zappacosta
     - progressive passes: Fàbregas, Banega, Boateng
4. **Method:** k-means as the main method, testing k = 2–6 per position and
   choosing k by silhouette score **and** whether the clusters can be named.
   Optionally use a Gaussian mixture as well, to get soft role probabilities
   the model can use later.
5. **Checks:**
   - Name each cluster from its average profile.
   - Look at well-known players in each cluster (e.g. Busquets, Kanté,
     Salah).
   - Check stability: rerun with different seeds and on bootstrap samples, and
     compare with the adjusted Rand index.
   - **Outside check with EA FC (optional, D12):** compare each cluster's
     average EA attributes (e.g. defending vs passing vs attacking) and EA
     `player_positions` against its name. A "ball-winning midfielder"
     cluster should have high EA defending ratings. EA is used only to
     check the clusters, never as a clustering input, so the clusters don't
     depend on it.
6. **Output:** `data/processed/player_roles.csv`, keyed by `wy_id`, with
   broad position, role cluster, role probabilities (if a Gaussian mixture is
   used) and distance to the cluster centre.
7. **Link to the label (descriptive only):** mean playing-time share by role
   for the transfers. Whether roles help the model is decided later, by
   cross-validation.

**Built (2026-11-04):** `src/features/player_roles.py` and
`notebooks/side_work/03_player_roles.ipynb`; k and names in D14.
- **Features (12):** `passes_p90`, `pass_acc`, `progressive_passes_p90`,
  `key_passes_p90`, `crosses_p90`, `shots_p90`, `dribbles_p90`,
  `duels_p90`, `interceptions_p90`, `avg_x`, `avg_width`,
  `final_third_share`. Left out: goals and assists (outcome-driven), duels
  won (duplicates duels), fouls (discipline) and `avg_y` (side, not role).
- **Preprocessing:** `log1p` on per-90 counts, then z-scored within each
  position.
- **Method:** k-means, seed 42, 20 starts.
- **Stability:** 50 bootstrap refits per k, compared with the adjusted Rand
  index.
- **Famous-player check passed:**
  - Marcelo and Kimmich are attacking full-backs
  - Ramos and Hummels are ball-playing centre-backs
  - Modrić and De Bruyne are attacking midfielders
  - Messi, Neymar and Griezmann are creative forwards
  - Kane and Lewandowski are central strikers
- **Roles of the 276 transfers (descriptive, noisy; computed before D16):**
  all have a role.
  - Highest mean y: central strikers 0.56, goalkeepers 0.56, deep-lying
    midfielders 0.55.
  - Lowest: attacking midfielders 0.37, wide support forwards 0.40.
  - With 17–36 transfers per role and a spread of about 0.3, these
    differences aren't evidence yet.
- **Not done (optional):** a Gaussian mixture for soft role probabilities.

Leakage: 2017/18 data only, and every transfer is after May 2018, so the roles
are pre-transfer.

## 6. Multi-season dataset (milestone 2)

**Build order** (decided 2026-11-04; keeps D8 and D11, only orders the work):

- **First: Transfermarkt + EA FC.** EA matching is easier (it has dates of
  birth), and EA describes every position.
- **Next: Understat team profiles,** when building team style: team xG
  for/against and shot locations and situations, per club and season. They
  are our main *observed* multi-season source for team style and strength.
- **Last: Understat player features, and only if they improve validation
  scores.** They add observed quality measures (xG, xA, `xGChain`,
  `xGBuildup`), mainly for attackers, and serve as a check on EA's ratings.

1. **Transfers and labels:**
   - Generalise notebook 01's funnel and `time_share` label to every feature
     season the player sources cover: 2014/15 – 2020/21 for Understat,
     2015/16 – 2022/23 for EA FC (D11). **Built (M2.1):** 2014/15 –
     2022/23, big-5 selling clubs, N = 2,865. The 167 rows from 2014/15
     have no EA update, so in milestone 2 (without Understat) they have
     Transfermarkt features only.
   - Window per season: 15 May after the season – 15 Feb the following year.
   - Same filters as milestone 1: club-to-club moves, no loan returns, first
     move per player, no loan pass-throughs (D16), destination club with ≥ 10
     recorded league games, and the league-only label (D2).
   - Add `feature_season` and `covid_label` columns.
   - Move the logic into `src/` so both datasets share it. **Done for
     milestone 1 (2026-11-05):** `src/data/player_matching.py`,
     `src/features/labels.py` and `src/pipelines/build_transfers.py`, which
     reproduce notebook 01's link table and split byte-for-byte and its
     baselines to 17 decimals. The multi-season version extends these
     instead of copying them.
2. **Understat ↔ Transfermarkt player matching:**
   - Understat has no dates of birth, so match by name, constrained to the
     same club and season (Transfermarkt appearances give each player's club
     per season).
   - Report the match rate per league and season, and eyeball a sample, as
     in milestone 1.
   - Output: `data/interim/understat_tm_link.csv`.
3. **Player-season features**, all from the feature season:
   - **Transfermarkt:** minutes share, starts, goals and assists per 90,
     cards, age, market value, position.
   - **Understat:** xG, npxG, xA, shots, key passes, `xGChain` and
     `xGBuildup` per 90; position string.
   - **EA FC (D11):** see item 6.
4. **Team-season features:**
   - Elo (reuse `club_context.py`)
   - formation usage from Transfermarkt games
   - team xG for/against and shot profile from Understat shots
   - squad depth per position from Transfermarkt minutes
   - possibly EA FC team ratings and tactics settings (item 6)
5. **Coverage:**
   - Understat only covers the big 5, so the **player** features need a
     big-5 feature season; destinations can be anywhere Transfermarkt
     covers. EA FC covers more selling leagues, but D13 keeps the selling
     clubs big-5 (revisit only if the data-size verdict, D17, says we're
     short of data).
   - **The two player sources cover different seasons** (D8, D11):

     | Feature seasons | Player features available |
     |---|---|
     | 2014/15 | Understat and EA FC (FIFA 15, Sep 2014; corrected 2026-12-01, D26) |
     | 2015/16 – 2020/21 | Understat **and** EA FC |
     | 2021/22 – 2022/23 | EA FC only (the Understat copy stops at 2020/21) |

     Keep every row and add a "source available" flag per source, so the
     model learns from missing features instead of dropping seasons. The
     choice of test season interacts with this (D10).
   - Report the funnel per season and per source, as in milestone 1.
6. **EA FC player features** (D11, adopted for the multi-season dataset;
   the 2017/18 part is also milestone 1's light add-on, D12):
   - **EA ↔ Transfermarkt player matching:**
     - EA has dates of birth, so reuse milestone 1's date-of-birth +
       fuzzy-name matcher.
     - ~~Validate precision against the Reep register~~ (2026-12-01, D26):
       Reep's `key_sofifa` is not the SoFIFA player id, so it can't be
       used. Precision is evidenced by exact dates of birth, name scores,
       a club-agreement audit and eyeballing every second-pass link.
     - Report the match rate per league and season.
     - Output: `data/interim/eafc_tm_link.csv`.
   - **Features:**
     - **Column check** (2026-11-04, from the header of a public copy of
       `male_players.csv`):
       - 109 columns in total.
       - **29 detailed outfield attributes** in six groups: `attacking_*` 5,
         `skill_*` 5, `movement_*` 5, `power_*` 5, `mentality_*` 6,
         `defending_*` 3.
       - **6 `goalkeeping_*` attributes**, including `goalkeeping_speed`,
         which is empty for outfield players.
       - `skill_moves` shares the `skill_` prefix but is a separate 1–5 star
         rating (like `weak_foot`), not one of the 29.
       - The update date column there is `update_as_of`; the Kaggle
         description calls it `fifa_update_date`.
       - The copy is 96,156,653 bytes vs 96,336,675 for Kaggle version 4, so
         it is probably an earlier version. **Re-checked on version 4
         (2026-12-01): same 109 columns.**
     - Keep: the 29 detailed outfield attributes, plus the 6
       `goalkeeping_*` attributes for goalkeepers. Also keep
       `overall`, `potential`,
       `height_cm`, `weight_kg`, `weak_foot`, and `work_rate` split into
       attacking and defensive.
     - Drop:
       - `skill_moves` (decided 2026-11-04)
       - the per-position ratings (`ls` … `gk`, stored as text like "85+2")
       - image URLs, `real_face` and `body_type`
       - `value_eur`, `wage_eur` and `release_clause_eur` (market value
         stays Transfermarkt)
     - Standardise attributes within each `fifa_version`, because rating
       scales drift between editions.
   - **Coverage:**
     - **Corrected with Kaggle version 4 (2026-12-01, D26):** the file has
       **one update per edition**, at launch: FIFA 15 (18 Sep 2014) …
       FC 24 (22 Sep 2023); 180,021 rows, not millions. So feature season
       S uses the launch ratings of September S, and every feature season
       2014/15 – 2022/23 is covered. (The earlier note said EA updates
       start on 2015-09-10 and 2014/15 wasn't covered; that was wrong for
       this file.)
     - EA's licensed leagues change by edition. Report the funnel per
       season with and without EA.
   - **EA team table** (`male_teams.csv`: team ratings, tactics settings): a
     possible input to the team-season features (item 4). The tactics
     columns vary by game version and need a completeness check before use.

## 7. Data hand-offs between tasks

Each task produces **one table with a fixed key**, so a model dataset is a
simple join. All tables live in `data/processed/` unless noted.

| File | Key | Content | Time window | Milestone |
|---|---|---|---|---|
| `transfers_joined.csv` | `player_id, wy_id, transfer_date, to_club_id` | label `y`, baseline features (Wyscout 2017/18), built by `src/pipelines/build_transfers.py` | label: 365 days after the transfer; features: before it | 1 ✅ |
| `split.csv` | same as above | `train` / `test` | fixed | 1 ✅ |
| `player_features.csv` | `wy_id` | identity, role, minutes, per-90 event stats, pass accuracy, location features | 2017/18 season | 1 ✅ |
| `player_roles.csv` | `wy_id` | position, role cluster, role name, distance to the cluster centre | 2017/18 season | 1 ✅ |
| `transfers_multiseason.csv` | `player_id, transfer_date, to_club_id` | label `y`, `feature_season`, `covid_label`, `subs_flag`, baseline columns (`prev_share_tm`, age, position, `log_mv`, leagues) | label: 365 days after the transfer; features: the feature season | 2 ✅ |
| `split_multiseason.csv` | `player_id, transfer_date, to_club_id` | `train` / `val` / `test` by feature season (D10) | fixed, committed | 2 ✅ |
| `player_season_features.csv` | `player_id, feature_season` | Transfermarkt player-season features (part of F0), for every player with ≥ 450 big-5 league minutes; Understat columns only if they improve validation | feature season | 2 ✅ (M2.3) |
| `data/interim/understat_tm_link.csv` | `understat_id, season ↔ player_id` | match with score | — | later, optional |
| `data/interim/eafc_tm_link.csv` | `player_id ↔ ea_player_id` (SoFIFA id) | EA FC ↔ Transfermarkt player match, with score and method (`dob_name`, `birth_year_name_club`); club-agreement audit in `eafc_tm_link_club_agreement.csv` | — | 2 ✅ (M2.8) |
| `player_season_eafc.csv` | `player_id, feature_season` | 43 EA FC features (§6, item 6, standardised per edition) + `ea_available`, + audit `ea_update_date`, `ea_fifa_version`, `ea_player_id` | latest EA update on or before 15 May S+1 (the launch ratings of September S) | 2 ✅ (M2.8) |
| `transfer_club_features.csv` | `player_id, transfer_date, to_club_id` | Elo (both clubs), destination squad depth in his position, his value rank in that position, his value vs the squad median, + audit dates (M2.9; one row per transfer, since the fit features depend on the player) | Elo: on or before t − 1 day; squad: games of season S before t; values: on or before t − 7 days | 2 ✅ (M2.9) |
| `leakage_checks.csv`, `leakage_demo.csv` | — | M2.4 check table (PASS / FAIL / INFO / WARN) and the demo's validation MSEs, from `check_leakage` | — | 2 ✅ (M2.4) |
| `handin/milestone2/run_log.csv` | `run_id` | the one change vs its reference, hyperparameters, seeds, validation MSE mean ± std, date; written by the notebook | — | 2 ✅ (from M2.6: R0, C-shuffle) |
| `data/interim/team_link.csv` | `wy_team_id ↔ club_id` | Wyscout team ↔ Transfermarkt club, with match score | — | later |
| `team_style.csv` | `club_id, season` | team style vector and style cluster | that season | later |
| `team_weakness.csv` | `club_id, season, position` | where the squad was weak or thin | that season | later |
| `transfers_club_context.csv` | transfer key | Elo, manager tenure (+ diagnostics) | before the transfer | ✅ built (2018 window) |

**Coverage risk for Wyscout team features:** the rich team style only exists
for clubs in the 2017/18 Wyscout leagues. Before building it, count how many
of the milestone 1 destination clubs have Wyscout data, then either drop the
uncovered transfers or fill in the league average with a "missing" flag.
Record the choice under Decisions.

The model dataset builders (`src/pipelines/`) join these tables and are the
only input to the models.

## 8. Neural fit model (multi-season data: step 1 in milestone 2, steps 2–3 later)

Start simple and add only what validation supports:

1. **MLP:** concatenate baseline, player and destination team features
   (player features include Understat and EA FC attributes, D8 and D11).
   Learned embeddings for categorical inputs (position, league), and a
   sigmoid output because y is between 0 and 1. Trained with MSE. Width and
   depth are chosen by validation.
2. **Fit model:** a player encoder and a team encoder, each producing an
   embedding. The prediction combines a baseline term with the player–team
   interaction (dot product or a small MLP on both embeddings). This is the
   part that models "fit".
3. **Ranking:** score every candidate player for a destination team and sort.
   Explain the top candidates with their role and style clusters and with
   feature attributions. With EA FC, candidates can come from any league EA
   covers, not only those with event data.

Each version is accepted only if it beats the previous one in validation by
more than the spread of the validation scores. The milestone 1 version
(Wyscout, N = 267) stays small, per §4.

## 9. Known limitations (keep updated for the poster)

- Wyscout covers one season (2017/18) and the top five leagues only. The
  multi-season dataset has broader coverage but less detail on each player,
  especially defenders. EA FC attributes (D11) fill that gap, but as expert
  ratings rather than observed events.
- Milestone 1 has 267 examples: small-sample noise, so differences in MSE
  need cross-validation standard deviations alongside them.
- Player roles come from per-90 counts that partly reflect **team
  possession**, not only the player (D14): e.g. Kanté shares a role with
  Busquets. Midfielder roles are the least stable (ARI 0.79). Possession-
  adjusted stats are a possible improvement.
- **Goalkeepers:** only one plays, so "value vs the squad" and "value rank in
  his position" may mean something different for them than for outfield
  players. Not checked per position; stated on the poster and slide 7 (F8).
- The squad features use season S's squad. Removing the players who had
  left before the transfer gave no gain (D30), and new arrivals are never
  counted as competition.
- Injuries are not modelled, and manager changes after the transfer (56% of
  destination clubs within the label window) can't be predicted.
- Transfermarkt coverage is limited to tracked leagues; transfers to uncovered
  clubs are dropped rather than given a fake label.
- The label counts league games only (D2): cup and European minutes are
  ignored, and clubs in leagues Transfermarkt doesn't track get no label.
- The label always counts 12 months of the new club's games, so a player who
  leaves early scores 0 for the rest. 128 of the 276 pre-D16 players left
  within the 365 days, but mostly at the end of the season (median 9.7
  months); 26 left before 15 Feb 2019. Mean y: left early 0.41 vs stayed 0.55.
  Often a real signal (sold because he wasn't playing), not always.
- Removing loan pass-throughs (D16) uses the 60 days after the transfer to
  decide which moves count as signings. It's a selection rule, never a model
  feature.
- COVID affects the labels for two seasons (D9).
- **Label drift:** mean y falls from ≈ 0.50 (feature seasons 2014/15 –
  2017/18) to ≈ 0.43 (2021/22 – 2022/23), probably because of five
  substitutes. `subs_flag` (D18) captures it only as one step, learned from
  a single training season.
- 206 players appear in both train and test (in different seasons). This is
  acceptable for a time split, and reported (D10).
- `position` is each player's position in the 2026 Transfermarkt snapshot,
  not at the time of the transfer (per-game positions are in `game_lineups`,
  which we don't download, D19). The broad four-way position rarely changes,
  but a winger who became a full-back is mislabelled for his earlier
  seasons.
- Understat data is a third-party scrape with no licence, approved by the
  professor for this course project (D8).
- EA FC attributes are expert ratings, not observed events. They are shaped
  by reputation and less accurate for smaller leagues. Rating scales also
  drift between game editions, and EA's licensed leagues change by edition
  (D11).
