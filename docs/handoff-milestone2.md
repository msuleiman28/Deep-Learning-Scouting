# Handoff: finish milestone 2 (one more experiment, then the report)

Written 2026-12-02 for an agent picking up this project with no prior context. Read this file
first, then `AGENTS.md` and `Plan.md` (the plan is the source of truth; this file summarises it).

## 1. Your two tasks

1. **Experiment E7, "the squad at the transfer date"** (section 6 below): rebuild the destination
   squad features so that players who had already left the destination club before the transfer
   no longer count as competition. Run it as a one-change experiment against E3, judged on the
   validation season only, and add it to the hand-in notebook.
2. **Write the milestone 2 report** (section 7 below): 2 to 3 pages for the professor, following
   the course guide.

Do them in this order: the report has to include E7's result.

**How to work with the user (from `AGENTS.md`, mandatory):** this is a teaching project. Before
implementing anything, explain your approach and why, and wait for the user's go-ahead. Ask when a
decision is genuinely theirs (two are flagged below). Commit and push only when the user asks.

## 2. The project in one paragraph

A football scouting model: for a player transferring to a new club, predict his **playing-time
share in the 12 months after the transfer** (his league minutes ÷ 90 × the club's league games,
between 0 and 1). Data: 2,865 transfers after the big-5 seasons 2014/15 – 2022/23, from
Transfermarkt, plus ClubElo ratings and EA FC player ratings. Metric: MSE. The split is by time:
**train** = transfers after 2014/15 – 2020/21 (1,854), **validation** = after 2021/22 (486),
**test** = after 2022/23 (525). The milestone 1 result was that nothing beat "predict the average";
milestone 2 found out why (short of information, not of rows) and fixed it with player–team fit
features.

## 3. Repository and environment

- Repo: `/home/slage/Coding/Deep Learning/Project/Deep-Learning-Scouting` (WSL, Linux), branch
  **`milestone2-data`** (pushed to `origin`; last commit `c43f6c9`). `main` doesn't have milestone 2.
- Python: `.venv/bin/python` (PyTorch 2.15 CPU, scikit-learn 1.9, pandas, nbformat, jupyter).
- Leave alone: `handin/milestone1/milestone1.ipynb` (the user's uncommitted edits) and
  `handin/milestone1.zip`.
- Raw data is in `data/raw/` (git-ignored, never commit it). EA FC needs a Kaggle token, which is in
  `~/.kaggle/` — never print it, copy it into the repo, or put it in a notebook or output.

**Rebuild everything, in this order** (each step's outputs are git-ignored, ~5 minutes in total):

```bash
python src/data/download_data.py --eafc                    # raw data (skips what's present, checks MD5)
python -m src.pipelines.build_transfers_multiseason        # transfers + labels (never use --write-split)
python -m src.pipelines.build_player_season_features       # F0 player features
python -m src.pipelines.build_club_features                # club and fit features (E3)  <- task 1 changes this area
python -m src.pipelines.build_eafc_features                # EA FC features (E4)
python -m src.pipelines.build_eafc_roles --k-table         # role clustering (E6)
python -m src.pipelines.check_leakage                      # 32 checks, must say "0 failed"
python -m src.pipelines.export_milestone2                  # runs the checks again, writes handin/milestone2/data/
cd handin/milestone2 && ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace arab_favela_milestone2.ipynb
```

The notebook runs top to bottom in ~1.5 minutes. It imports nothing from `src/` and reads only the
small CSVs in `handin/milestone2/data/` (milestone 1's hand-in pattern, decision D15).

## 4. Rules that are easy to break

- **The test season has been used once (notebook section 8). Do not evaluate anything new on it.**
  New experiments (E6, and your E7) are validation-only, with a sentence saying so. Don't rerun
  section 8 with new models "because the notebook reruns anyway": the user decided this
  explicitly (D29), and the reasoning is in the notebook.
- **One change per experiment**, 5 seeds (42 – 46), compared with its reference by a **paired
  bootstrap** of the MSE difference on the same validation transfers (helper `compare` in the
  notebook). A gain counts only if it beats the seed spread **and** the interval excludes zero.
- **Every model input is registered** in `src/features/registry.py` with its source table and time
  window; the leakage script checks the registry. Audit columns (dates behind features) go in
  `NOT_FEATURES`.
- **Every new feature gets leakage checks** in `src/pipelines/check_leakage.py`, plus a quick
  **mutation test** (feed a deliberately wrong input, confirm the check fails). Existing checks are
  examples to copy.
- **Edit the notebook with small nbformat scripts, never by regenerating it.** Before editing, run
  `git diff --quiet handin/milestone2/arab_favela_milestone2.ipynb` to make sure nobody changed it. Insert or
  modify cells by searching for their content, execute the whole notebook, check there are no
  errors, then **read the outputs before writing any interpretation**.
- **"Notes for the write-up" cells** end each section: facts and numbers for the team to rewrite
  in their own words. Write them only from the cell outputs. Don't state football facts you can't
  check in the data (an earlier draft wrongly attributed a player's zero minutes to an injury).
- **Update `Plan.md` in the same commit as the work:** the task row's status, and a new decision
  entry (next number: **D30**) with the setup, the numbers and the reading.
- Raw data, processed CSVs and `handin/*/data/` are git-ignored; only the two split files are
  committed. Never commit secrets.

## 5. Where things stand

**Notebook `handin/milestone2/arab_favela_milestone2.ipynb`** (tables at the top map the course worksheet's
exercises E1 – E9 and the guide's six sections to it):

| Section | Content |
|---|---|
| Setup | imports, seeds, data path |
| 1 – 3 | data and label distribution per split; time-based split; leakage checks run live (3.1 asserts every feature's date is before the transfer) |
| 4 | baselines (bar = recent-seasons mean, 0.0750) |
| 5 | network R0 and sanity checks: 5.1 batch, 5.2 initial loss, 5.3 overfit, 5.4 seeds + smallest meaningful difference, 5.5 shuffled labels, 5.6 learning curves, 5.7 learning rate, 5.8 run log |
| 6 | data-size verdict: **short of information** |
| 7 | experiments: 7.1 E5, 7.2 E3, 7.3 E4, 7.4 E2, 7.5 role clustering + E6, **7.6 run table** (add E7 before it) |
| 8 | the one test evaluation, and 8.1 error analysis (validation and test side by side) |

**Results** (validation MSE; networks mean ± std over 5 seeds):

| Run | Change | Val MSE | Note |
|---|---|---|---|
| Constant mean | – | 0.0769 | milestone 1's best baseline |
| Recent-seasons mean | – | **0.0750** | the bar |
| M1 model | linear regression on F0 (player features) | 0.0767 | the guide's "R0" |
| R0 | network (2 × 32) on F0 | 0.0767 ± 0.0007 | |
| E1 | data-size curve | – | verdict: short of information (D23) |
| E5 = R1 | + `subs_flag` (after-2021 flag) | 0.0747 ± 0.0014 | within noise, kept by team decision (D24) |
| **E3** | **+ club and fit features** | **0.0678 ± 0.0010** | **best; beats the bar** (D25) |
| E4 | + 43 EA FC ratings | 0.0678 ± 0.0006 | no gain (D26) |
| E2a / E2b | Lasso / weight decay | 0.0678 / 0.0677 | no gain; diagnostics (D27) |
| E6 | + role-level competition | 0.0677 ± 0.0006 | no gain, validation only (D29) |
| Linear, E3's features | – | 0.0666 | equal to E3 within noise |

**Test season (used once, D28):** E3 0.0634 ± 0.0009, beats the bar by −0.0084 (paired 95% CI
−0.0134 to −0.0034); linear twin 0.0642; bar 0.0719; constant mean 0.0741.

**Decisions to know** (full text in `Plan.md`, "Decisions → Made"): D10 time split; D18 subs flag;
D19 market value dated ≥ 7 days before the transfer; D20 season features stop at the transfer date;
D21 baselines and the bar; D22 R0 and early stopping on a fixed 15% of training rows (never on
validation); D23 data-size verdict; D24 – D29 experiments; D28 test protocol.

**Open scope question:** the course guide (§8.1) limits the final submission (two weeks after
milestone 2) to finishing touches. `Plan.md`'s "Later milestones" go beyond that and are marked
**pending the professor's view**. The report's final-submission plan must stay in scope.

## 6. Task 1: E7, the squad at the transfer date

**Why.** E3's gain comes from the fit features, which compare the player with the destination's
squad: `dest_pos_fte` (full-time players in his position), `dest_pos_mv_rank` (his value rank
among the destination's regulars in his position) and `mv_vs_dest_squad` (his value minus the
squad's median). The squad is **last season's squad** (league games of season S before the
transfer date t), so players who had already left still count as competition. Measured on
2026-12-01: **9,111 of 51,117 counted incumbents (17.8%) left the destination before the transfer
(departure dated within 300 days before t), affecting 2,258 of the 2,865 transfers.** Fixing it
sharpens the strongest features. The error analysis (section 8.1) also suggests squad information
is where the remaining error is.

**Where.** `src/features/club_features.py`, function `squad_features` (the docstring documents the
time windows). Departures come from Transfermarkt `transfers.csv` (`player_id`, `transfer_date`,
`from_club_id`, `to_club_id`; loaded by `src.data.transfermarkt.load_tables`).

**Proposed design** (explain it to the user and get their go-ahead first):

1. An incumbent is **removed** if Transfermarkt records a transfer *from the destination club*
   dated **strictly before t** and after his last league game for that club in season S (or within
   a fixed window, e.g. 300 days before t; pick one rule and justify it). Departures dated on or
   after t aren't known at the transfer, so they must **not** be removed.
2. Watch for: loan returns (a loanee at the destination going back to his parent club is a real
   departure); players who left and came back before t; and players whose only record is a move
   between two other clubs.
3. Recompute the three squad features on the cleaned squad as **new columns** (e.g.
   `dest_pos_fte_at_t`, `dest_pos_mv_rank_at_t`, `mv_vs_dest_squad_at_t`), plus audit columns (number
   of incumbents removed; date of the latest departure used, which must be < t). Keep the
   existing E3 columns unchanged so earlier results stay reproducible.
4. **E7 = E3 with the three squad columns replaced by their `_at_t` versions** (one change: the
   squad definition). Reference: E3. Also run the linear twin as a side check, as for E3 – E6.

**Two decisions for the user** (ask before implementing):

- **Arrivals.** Players who joined the destination *before* t in the same window also compete,
  but have no minutes for that club in season S. Recommended: departures only in E7, and arrivals
  as a separate experiment E8 only if time allows (their value can enter the rank, but they have no
  minutes for the FTE).
- **Replace or add.** Recommended: replace (cleaner one-change experiment); adding both versions
  makes the change about "more columns" rather than "a better squad".

**Wiring** (copy the patterns used for the club, EA and role features):

- registry (`src/features/registry.py`): new feature group and audit columns
- leakage checks (`check_leakage.py`): every departure used is dated before t; one row per
  transfer; plus a mutation test; the script must still report 0 failures
- export (`export_milestone2.py`): merge the new columns and audit columns into `transfers.csv`
- notebook:
  - section 3.1: add the new audit date to the live `checks_club` asserts
  - new subsection **7.6 E7**: what changed, how many incumbents were removed, the `compare` row
    against E3, the linear twin, and a notes cell written from the outputs
  - renumber the run table to **7.7** and add an `L-squad` linear row in its `lin_row` list
  - add E7 to the experiment plan table at the top of section 7, and to section 8's note (not
    tested, like E6)
  - `log_run("E7", "E3", ...)` writes it to `run_log.csv`
- `Plan.md`: add task row **M2.14** after M2.13, an E7 row in the experiment table, and decision
  **D30**.

**Definition of done:**

- all pipelines rebuilt
- `check_leakage`: 0 failed, including the new checks, each shown to catch a deliberate error
- notebook runs top to bottom with no errors
- E7 reported honestly, gain or no gain (a sound negative result is fine for the grade)
- Plan updated

## 7. Task 2: the milestone 2 report

**What the guide asks** (course student guide, §8; the user has the PDF):

- **Files:** an executed notebook and a 2 – 3 page report, named `teamXX_milestone2.ipynb` and
  `teamXX_milestone2.pdf`, plus the GitHub link. Ask the user for the team number.
- **The report must contain:**
  1. what changed since milestone 1, and why
  2. the main results table, and what did not work
  3. a plan for the final submission: 5 – 8 finishing touches, **within scope**
  4. a contribution statement (who did what)
- **Grading** (15 points over five criteria; a point counts only if it is visible in the report):
  data at full scale and clean splits; pipeline verification; experiments; evaluation and error
  analysis; reproducibility and communication.

**Suggested structure and sources:**

- **Changes since milestone 1:**
  - 267 → 2,865 transfers
  - time-based split
  - the professor's request: data size first (D17)
  - leakage fixes: D19, D20, and the destination league from the right season
  - new features: club and fit, EA FC, roles
- **Pipeline verification:** the four sanity checks with their numbers (D22, notebook 5.2 – 5.6).
- **Data-size verdict** and how it steered the experiments (D23).
- **Experiments table:** section 5 above, plus E7. Then what did not work, and why: E4, E2, E6;
  E5 within noise.
- **Test table and error analysis** (D28, notebook 8.1):
  - the model shrinks predictions towards the middle
  - veterans with low market value are underestimated
  - backup goalkeepers are overestimated
  - missing squad features (mostly promoted clubs) hurt
  - moves out of the big 5 leagues gain nothing
- **Final-submission plan, in scope:**
  - average the 5 seeds' predictions for the final model
  - add ranking metrics (Spearman), since the goal is to rank candidates
  - error analysis by role, and feature importance
  - choose and justify the final model (network vs its linear twin)
  - clean notebook and labelled figures; conclusions and limitations
  - address the milestone 2 feedback
- **Future work** (beyond the final submission, pending the professor): value relative to age,
  goalkeeper competition features, fallback features for promoted clubs, the player–team fit model.
  Mention the use-case question: the transfer fee is a legitimate input only when predicting for an
  agreed signing, not when ranking candidates.
- **How the model works as a scouting tool** (a short section, e.g. after the results; the user
  asked for it, 2026-12-02):
  - **The question it answers:** "if we sign this player, how much will he play for us?"
  - **Main use, shortlist ranking:** for a club and a need (e.g. a centre-back), take every
    candidate and compute his features *against that club*: value rank in the club's squad, Elo
    step, position depth, recent playing time. Predict his playing-time share there, sort, and show
    why ("worth more than all your current centre-backs", "big step up, likely rotation").
  - **Other uses:**
    - comparing destinations for one player: the fit features change with the club
    - spotting squad gaps with the EA roles (e.g. no ball-winning midfielder with regular minutes)
  - **What exists:** features for every candidate, not only past transfers
    (`player_season_features.csv`, 17,651 big-5 regular player-seasons; roles for 34,627
    player-seasons), computable for any player–club pair at any date with pre-transfer information
    only (the leakage checks guarantee that).
  - **What's missing:** the ranking step itself (Plan §8, step 3): score all candidates for a chosen
    club and sort. It is small, but it is new functionality, so for the final submission it falls
    under the open scope question; a single worked example ("top 10 centre-backs for club X,
    summer 2023, with explanations") would make a good case study if allowed.
  - **Limits a scout must know:**
    1. a weak signal: about 9% of the variance explained, so screen and question a shortlist, don't
       decide with it
    2. it shrinks towards the middle: trust the order more than the number
    3. it predicts playing time, not success: minutes at a weak club aren't a good signing by
       themselves
    4. selection bias: it learned only from transfers clubs chose to make
    5. known blind spots: veterans with low market value, backup goalkeepers, moves outside the big
       5, promoted clubs (missing squad data); injuries and manager changes can't be foreseen
    6. market value is an input, so it inherits Transfermarkt's opinions, including its age bias
  - **One-sentence version:** a screening tool that ranks candidates for a specific club by how
    likely they are to get minutes there, explains each ranking with fit features a scout
    understands, and is one input next to video, scouting reports and medicals, not a replacement.
- **Contribution statement and AI-use note:** leave clearly marked placeholders. Only the team can
  write these. Milestone 1's notebook opened with a note on their use of Claude; ask the user for
  the wording.

**Format:** write the draft as Markdown first (`handin/milestone2/report.md`) and show it to the
user. `pandoc` is installed but no LaTeX engine, so a direct `pandoc → PDF` will fail. Ask the user
how they want the PDF: install a TeX engine, convert via HTML or `.docx` and print to PDF, or paste
into Google Docs. Keep it to 3 pages: tables over prose, numbers from `Plan.md` and the notebook
outputs only. Audience: the professor, who knows deep learning but not this codebase.

## 8. Before you hand back

- [ ] `python -m src.pipelines.check_leakage` → 0 failed
- [ ] `python -m src.pipelines.export_milestone2`, then restart-and-run-all → no errors
- [ ] every number in the notebook notes and the report matches an output
- [ ] `Plan.md` updated (M2.14, E7 row, D30; M2.12 status)
- [ ] nothing from `data/` or `~/.kaggle/` staged; commit and push only when the user asks
