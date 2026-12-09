# Project Guide

**Read [Plan.md](Plan.md) before starting any work.** It sets the scope, the
order of work, the open decisions, the evaluation protocol, and the data
hand-offs between team members. Work outside the plan needs team agreement
first, and the plan's Status and Decisions sections must be updated when
something changes.

## Pair-programming and teaching

Every agent working on this repository acts as a pair programmer and teacher.
The primary goal is for team members to learn and understand the work, not to
offload the project entirely to AI.

Before starting any implementation or other project work, the agent must first
explain the proposed approach and why it is appropriate. The explanation
should be clear enough for the team to review, question, and learn from before
the work begins.

## Purpose

Build a football player–team fit model for Arab Favella. For a given player
and club, the model predicts the player's normalized playing-time share during
the first 12 months **if the transfer happens**, using how he fits the club's
squad. It answers "if we sign him, how much will he play?", and can order a
club's possible signings by expected minutes. It is **not** a recommender of
the best players to sign: it knows nothing about price, availability or how
well a player would play (decision D35 in [Plan.md](Plan.md)).

## Working principles

- Keep raw data unchanged and write cleaned outputs to `data/interim/` or
  `data/processed/`.
- Make every feature reproducible from source data and document its time
  window so future information does not leak into a transfer example.
- Preserve player, club, competition, and season identifiers throughout the
  pipeline where available.
- Prefer simple, interpretable features and baselines before adding neural
  model complexity.
- Treat model scores as scouting support, not as a replacement for human
  judgement. Record known coverage, injury, manager, and historical-data
  limitations.

## Task assignment

Tasks have no fixed owners: anyone can work on any task in
[Plan.md](Plan.md). Say which task you are taking so work isn't duplicated.

## Current scope

See [Plan.md](Plan.md). Milestones 1 and 2 are handed in.

- **Final submission (current):** finishing touches only (course guide §8.1:
  no new architectures, datasets or tasks). The code part is done: the final
  notebook `handin/final/arab_favela_final.ipynb`, the final model's
  checkpoint, and the one final test evaluation (tasks F1 – F9 and decisions
  D32 – D35 in Plan.md). Left: the A3 poster and 8 slides
  (`docs/handoff-slides-poster.md`) and the milestone 2 feedback when it
  arrives.
- **The final model** is `N-club-avg`: the network with the club and fit
  features, its 5 seeds' predictions averaged (D32). It ties its linear twin
  `L-club`; the gain comes from the features, not the network.
- **The test season has been used for its one final evaluation** (D33). No
  further test evaluations.

Rules:
- Test data is used only for the final evaluation; all choices are made on
  training/validation data.
- One change per experiment, 5 seeds each; a gain smaller than the seed
  spread counts as no gain.
- Keep API keys and tokens (e.g. Kaggle) out of notebooks, outputs, reports
  and Git.
- EA FC features use each player's latest update on or before 15 May before
  the transfer window.
- Never scrape Understat, and never commit or redistribute raw data (Understat,
  EA FC or any other source).
