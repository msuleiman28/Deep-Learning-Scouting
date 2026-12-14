# Handoff: the A3 poster and the 8 slides

Written 2026-12-09 for an agent picking up this project with no prior context. The code part of the
final submission is **done and frozen**: your job is the poster and the slides, built only from the
final notebook's outputs. Read this file, then `AGENTS.md` (how to work with the team) and, in
`Plan.md`, the "Final submission" task table and decisions D32 – D35. `docs/handoff-final.md` is
history (the previous handoff, now done).

## 1. What is left, and what to ask first

1. **An A3 poster** (297 × 420 mm) and **8 slides**, part of the final submission (due two weeks
   after the milestone 2 deadline).
2. **The user (Yuri) said they will give you the guidelines.** Ask for them before building
   anything: the deadline, the file format (PowerPoint, Google Slides or PDF), whether the poster is
   printed, portrait or landscape, the presentation length, and any course template or rubric. Don't
   guess these.
3. The milestone 2 feedback had not arrived when this was written. If the user shares it, add it to
   `Plan.md` (task F8) and check whether it changes what the poster and slides should stress.

## 2. How to work with the team (from `AGENTS.md`, mandatory)

- Teaching project: explain your approach (outline, layout, which figures and why) and wait for the
  go-ahead before producing the files.
- Ask when a decision is genuinely the team's (e.g. the layout options, what to cut); don't ask about
  things with a sensible default.
- **Every number on the poster and the slides must come from a cell output of the final notebook.**
  Section 5 of this file lists them with their source. If you need a number that isn't printed,
  say so; don't compute it on the side and don't round it differently from the notebook.
- **Don't state football facts you can't check in the data** (an earlier draft blamed a player's
  zero minutes on an injury; we have no injury data).
- Commit and push only when the user asks. Work on a branch (`final-submission` or a new one),
  never on `main`.
- Never commit raw data, `data/processed/`, `handin/*/data/` or zips, and never print or copy the
  Kaggle token in `~/.kaggle/`.

## 3. The message: what the model is for (decision D35, the most important framing)

**The question: "if a club signs this player, how much will he play?"** The model predicts a
player's playing-time share in the 12 months after a transfer (his league minutes ÷ (90 × the
club's league games), between 0 and 1), for a given player and club. It is **not a recommender of
the best players to sign**: it knows nothing about price, availability or how well a player would
play. When a club compares several possible signings, it says which of them would play more.

Say it this way everywhere. Don't call it "a scouting recommender" or "finds the best signings".
"Trust the order, not the number" is the practical advice (predictions are compressed towards the
middle).

**The story in five lines** (this is the arc for both the poster and the slides):
1. Milestone 1 (267 transfers, player features only): nothing beat "predict the average".
2. Milestone 2: 10× the data (2,865 transfers, nine seasons) didn't help either; the data-size
   curve said we were **short of information, not of rows**.
3. The missing information was the **destination club**: its strength (ClubElo) and how the player
   compares with the squad he joins (his value rank in his position, his value against the squad).
4. With those features the network beats the score to beat on validation and on the unseen test
   season, and orders a season's transfers better than player-only models.
5. The network **ties its linear twin**: the gain comes from the features, not from the network.
   Say this openly; it's an honest, defensible result in a deep-learning course.

**Audience:** the professor and classmates (deep learning, not football analytics). Lead with the
question and its use, not with the pipeline.

## 4. Where things are

- **Final notebook:** `handin/final/arab_favela_final.ipynb` (116 cells, executed, outputs saved).
  Sections: 1 Setup, 2 Data, 3 Verification, 4 Experiments (4.1 – 4.10 milestone 2's; 4.11 the
  final model; 4.12 ranking metric; 4.13 permutation importance), 5 Results (the one final test
  evaluation), 6 Error analysis, 7 Worked example at Chelsea, 8 Conclusions and limitations.
- **Don't edit or re-run the hand-in notebook** unless the user asks: it is the submitted version.
  Its runs are deterministic (same numbers every time), so re-running is harmless, but there's no
  need.
- To rerun it anyway (from the repo root, ~1.5 min): `python -m src.pipelines.export_final`, then
  `cd handin/final && ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace arab_favela_final.ipynb`.
  `data/raw/` must be present (it is, on this machine; `python src/data/download_data.py --eafc`
  otherwise).
- **Team:** Mohammed Suleiman, Kareem Elshamy, Hussein Serageldin, Yuri Santos Lage. Team name in
  the files: "Arab Favela". Milestone 2 split of the work: dataset/split/leakage (Mohammed),
  features (Kareem), baselines/verification/experiments (Hussein), evaluation/error
  analysis/report (Yuri). Ask the user whether the poster should show a contribution line.
- **Tools on this machine (WSL):** Python in `.venv/bin/python` (matplotlib, pandas, nbformat).
  Microsoft Office is installed on the Windows side and can be driven from WSL with
  `powershell.exe` (it was used to export the milestone 2 report to PDF). No LaTeX, no poppler.

### Getting the figures

The notebook's figures are embedded PNGs at about 100 dpi: fine for slides, **too low for an A3
poster**. Two ways:

1. **Quick (slides):** extract the embedded PNGs:
   ```python
   import base64, nbformat
   nb = nbformat.read("handin/final/arab_favela_final.ipynb", 4)
   for i, c in enumerate(nb.cells):
       for k, o in enumerate(c.get("outputs", [])):
           if "image/png" in o.get("data", {}):
               open(f"fig_cell{i}_{k}.png", "wb").write(base64.b64decode(o["data"]["image/png"]))
   ```
2. **Print quality (poster):** execute a **copy** of the notebook (never the hand-in file) with a
   first cell that raises the resolution, e.g. `import matplotlib; matplotlib.rcParams["figure.dpi"] = 300`,
   then extract as above. Same code, same numbers, sharper images. Keep the copy out of
   `handin/final/` (e.g. a scratch folder with a symlink or copy of `handin/final/data/`).

If a figure needs restyling for the poster (bigger fonts, fewer labels), re-plot it from the same
variables in that copy; don't change what it shows.

## 5. The numbers to use (all printed in the notebook)

### Data (section 2)
- 2,865 transfers out of big-5 clubs after nine seasons (2014/15 – 2022/23), 1,755 players.
- Time-based split: **train** 1,854 (transfers after 2014/15 – 2020/21), **validation** 486 (after
  2021/22), **test** 525 (after 2022/23). Every season is in exactly one set.
- Label: mean playing-time share falls from about 0.50 (first training seasons) to 0.43 (validation
  and test): label drift, probably five substitutes.
- All leakage checks pass (48 in `data/leakage_checks.csv`, including 11 for the worked example).

### Verification (section 3)
- Initial loss 0.0775 = Var(y) 0.0775 (output bias set to the training mean).
- Overfitting one batch: loss on 32 rows 0.098 → 0.00001 by step 1,000.
- Shuffled labels: validation MSE 0.0775 ± 0.0004, no better than the constant mean (0.0769).
- **Score to beat:** the recent-seasons mean, validation MSE 0.0750.

### Experiments (section 4)
- **Data-size verdict: short of information.** From 50% to 100% of the training rows, validation MSE
  falls by only 0.0012 (linear) and 0.0018 (R0), less than twice the spread between draws; change
  per doubling of the rows −0.0005 (linear) and −0.0001 (R0).
- Validation MSE (networks mean ± std over 5 seeds): R0 (player features) 0.0767 ± 0.0007;
  `N-flag` 0.0747 ± 0.0014; **`N-club` (+ club and fit features) 0.0678 ± 0.0010**; `L-club`
  0.0666; `N-EA` 0.0678 ± 0.0006 (no gain); `N-roles` 0.0677 ± 0.0006 (no gain).
- `N-club` vs the score to beat on validation: −0.0072 (95% interval −0.0132 to −0.0015).
- Lasso keeps 16 of 115 inputs; largest weights: `prev_share_tm` +0.054, `mv_vs_dest_squad`
  +0.036, `elo_step` −0.034, `dest_pos_mv_rank` +0.018.
- **Final model (4.11), `N-club-avg`:** validation 0.0671 (single seeds 0.0678 ± 0.0010). The
  averaging gain (−0.0007, interval −0.0008 to −0.0006) is smaller than the seed spread, so by our
  rule it is **no gain** in accuracy; it removes the seed lottery. Checkpoint:
  `handin/final/checkpoints/n_club_final.pt` (5 networks, 2,049 weights each, 29 inputs).
- **Ranking (4.12), Spearman on validation, whole season:** final 0.329, `L-club` 0.339, R0 0.184,
  M1 model 0.167, "plays as much as last year" 0.117. By window: summer 0.308 (n = 385), winter
  0.412 (n = 101). The top fifth of predictions played 0.56 (summer) / 0.50 (winter) on average,
  the bottom fifth 0.34 / 0.20.
- **Permutation importance (4.13):** shuffling all club/fit inputs raises the MSE by 0.0177 ±
  0.0032, all player inputs by 0.0103 ± 0.0021. Top single inputs: `prev_share_tm` +0.0021,
  `dest_pos_mv_rank` +0.0016, `elo_step` and `mv_vs_dest_squad` +0.0013 each. Agreement with
  `L-club`'s importances: Spearman 0.67.

### The one final test evaluation (section 5) — lead with these

| Model | Test MSE | 95% CI | vs score to beat (95% CI) |
|---|---|---|---|
| Constant mean | 0.0741 | 0.0679 – 0.0804 | +0.0022 |
| Recent-seasons mean (score to beat) | 0.0719 | 0.0661 – 0.0778 | – |
| M1 model (linear, player features) | 0.0696 | 0.0633 – 0.0761 | −0.0022 (−0.0056 – +0.0011) |
| R0 (network, player features) | 0.0701 ± 0.0012 | 0.0638 – 0.0766 | −0.0018 (−0.0058 – +0.0021) |
| `N-club` (per seed) | 0.0634 ± 0.0009 | 0.0574 – 0.0698 | −0.0084 (−0.0134 – −0.0034) |
| `L-club` (linear twin) | 0.0642 | 0.0576 – 0.0710 | −0.0077 (−0.0128 – −0.0025) |
| **`N-club-avg` (final)** | **0.0628** | 0.0567 – 0.0691 | **−0.0091 (−0.0141 – −0.0041)** |

- Final model test RMSE 0.251; −12.7% against the score to beat; explains **12.0%** of the variance
  of the share on test (10.1% on validation). Be honest that this is a weak signal.
- **Spearman on test, whole season:** final **0.361** (0.281 – 0.436), `L-club` 0.350, R0 0.268, M1
  model 0.254, "as last year" 0.218. Summer window 0.384 (n = 429); winter window 0.200 (n = 96,
  interval reaches zero: not reliable).
- Costly mistakes (overestimated by ≥ 0.25): final 19.0%, score to beat 26.1%, constant mean 28.2%.
- The section 8 "key numbers" cell has validation and test side by side.

### Error analysis (section 6; validation / test)
- Predictions shrink towards the middle: sd 0.116 vs 0.267 for the real shares (test); range 0.13 –
  0.75. Players who barely played are overestimated by 0.36 / 0.35, regular starters
  underestimated by 0.30 / 0.29.
- Goalkeepers hardest (MSE 0.131 / 0.104); clubs without squad data (mostly promoted) worse than
  the score to beat (0.086 / 0.088); moves out of the big 5 gain nothing (test 0.092 vs 0.081);
  experienced players with a low market value are underestimated (names in the notebook).
- No player role is a stable weak spot: the final model beats the score to beat in 13 of 17 role
  groups on validation, 11 of 17 on test.

### The worked example at Chelsea (section 7)
- Question: "if Chelsea signed this centre-back on 1 July 2022, how much would he play?", for 327
  candidate centre-backs (≥ 450 big-5 minutes in 2021/22, centre-back EA role). Validation-season
  window; the model has never seen it.
- **Top 10** (predicted share 0.60 – 0.69): van Dijk, Škriniar, Marquinhos, Militão, Alaba, Diego
  Carlos, Rúben Dias, Laporte, Pau Torres, Ben White. Each played 70 – 92% of his club's minutes and
  is worth more than 83 – 100% of Chelsea's defenders. Only Diego Carlos moved that window (Aston
  Villa, share 0.06): the model doesn't know who is for sale. **This is the D35 point in one
  picture.**
- **Chelsea's real signings among the candidates:** Koulibaly rank 52 of 327 (top 16%), predicted
  0.42, played 0.53; Badiashile rank 70 (top 21%, signed in January), 0.34 vs 0.36; Fofana rank 80
  (top 24%), 0.32 vs 0.37. Caution to keep next to it: a high rank for a real signing is weak
  evidence (Chelsea buys valuable players, the model ranks valuable players high); the
  playing-time match is the more informative part, and three players are an anecdote.
- Chelsea's nine real signings in the validation season (all positions): mean absolute error 0.08,
  Spearman 0.87 (nine transfers: an anecdote).
- **How the example was chosen (say it if asked; it's in the notebook):** a random club draw gave
  Gladbach, whose top strikers were stars it couldn't afford; the team chose Chelsea. Strikers gave
  no real signing to compare with, so the team switched to centre-backs because Chelsea signed two
  in that window, before any centre-back was scored (D34).

### Limitations (section 8; pick the ones that fit)
Weak signal (12% of variance); injuries and manager changes not modelled; position from today's
data; the squad is last season's (leavers still counted, new arrivals never counted); learned only
from transfers clubs chose to make; league games only, 12-month window; label drift (five subs)
learned from one season; no transfer fees, so nothing about price.

## 6. The figures (cell numbers in the final notebook)

| Cell | Section | Figure | Good for |
|---|---|---|---|
| 12 | 2.2 | label distribution per split + mean share per season (drift) | data slide |
| 40 | 3.6 | overfitting one batch (log loss) | verification slide |
| 54 | 4.2 | **data-size curve** (MSE vs training rows, two panels) | the "short of information" slide; poster |
| 70 | 4.7 | Lasso weights, coloured by feature group | "what worked" |
| 77 | 4.9 | learning curves of `N-club` vs R0 | verification / training |
| 87 | 4.12 | **actual share by fifth of the predictions, per window** | "trust the order"; poster |
| 91 | 4.13 | **permutation importance**, coloured by group | "what worked"; poster |
| 103 | 6 | calibration on test + predicted vs actual histograms | error analysis / limitations |
| 110 | 7 | **327 Chelsea candidates**: predicted share vs value rank, top 10 and the 3 real signings marked | worked example; poster |

The test results are a table (cell after "THE ONE FINAL EVALUATION"), not a figure: a simple bar
chart of test MSE (with CIs) for the seven rows, or of Spearman, made from the numbers in section 5
above, is fine for the poster, as long as the values match the table.

## 7. Suggested structure

**8 slides** (adapt to the guidelines):
1. **The question:** "If we sign this player, how much will he play?" Why a club cares; the label
   in one line. What it is *not* (D35).
2. **Data:** 2,865 transfers, nine seasons, time-based split (train / validation / test); the label
   drift.
3. **Milestones 1 → 2:** nothing beat the average; the data-size curve: short of information, not
   of rows (cell 54).
4. **Verification in one picture:** initial loss, overfit one batch, shuffled labels, learning
   curves (numbers from section 3, cells 40 / 77).
5. **What worked:** the club and fit features; permutation importance (cell 91) agreeing with Lasso.
6. **Final results:** the test table and Spearman; the network ties the linear twin; trust the
   order (cell 87).
7. **Worked example at Chelsea:** the top 10 and the three real signings (cell 110); "minutes if
   signed, not whom to sign".
8. **Limitations and how to use it.**

**A3 poster** (portrait unless told otherwise): title + one-sentence result; the question (and
what the model is not); data and split; the method in one diagram (player features + club/fit
features → network (5 seeds averaged) → playing-time share → order of possible signings); the
data-size curve; results (test table or bar chart + Spearman); permutation importance; the Chelsea
example; error analysis and limitations; team names. Large figures, little text.

## 8. Easy mistakes

- Saying the network beats linear regression: it doesn't (tied on every measure).
- Calling seed averaging a gain: it is consistent but below the seed spread (no gain by our rule).
- Mixing validation and test numbers without saying which; the headline numbers are **test**.
- Presenting the Chelsea top 10 as recommendations, or the real signings' ranks as proof.
- "Strikers" or "Gladbach" in the example: the final example is **centre-backs at Chelsea**.
- Rounding differently from the notebook (e.g. 0.0628, not 0.063, where the notebook prints 4
  decimals; percentages as printed).
- Any new test evaluation: the test season has had its one final evaluation (D33).

## 9. Before you hand back

- [ ] Guidelines from the user received and followed (format, size, length, template).
- [ ] Every number traced to a notebook output (section 5 above lists the sources).
- [ ] D35 framing on both the poster and the slides.
- [ ] Figures sharp enough for A3 (re-rendered at 300 dpi from a copy of the notebook).
- [ ] Team names on both.
- [ ] `Plan.md` task F9 updated; commit and push only when the user asks.
