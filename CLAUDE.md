# CLAUDE.md — mltdm

Instructions for Claude Code **and** claude.ai/code (cloud) sessions working in this repo.
Both read this file. Edit it in dev-hub (`repos/mltdm/CLAUDE.md`), not
here: this copy is replaced from the master at the start of each task.

## What this is
The MLTDM model: a random-forest machine-learning model for predicting atmospheric
neutral (thermospheric) density during geomagnetic storms. Authors: Kyle Murphy,
Chris Bard.

## Environment & install
- Python **>= 3.10, < 4.0**.
- Install: `pip install -e .`
- First-run setup downloads the model + feature data:
  ```python
  import mltdm.den_fx as den_fx
  den_fx.setup()
  ```
- Configure the data directory in `mltdm/mltdm.yaml` — set `data_dir` to a local folder
  using an **absolute** path.

## Commands
- Tests: none yet — task **MLTDM-4** (mock the downloads; smoke-test setup/predict).
- CI: none yet — task **MLTDM-4**.

## Layout (`mltdm/`)
- `den_fx/` — feature building & prediction (`fx_feat.py`, setup/predict entry points)
- `io.py` — data loading (has TODOs to split into a submodule — task **MLTDM-2**)
- `config.py`, `subsol.py`, `mltdm.yaml`

## Conventions & gotchas
- There are 7 in-code `TODO`s (in `io.py` and `den_fx/fx_feat.py`) — mostly input-column
  validation and a suggested `io` refactor. Tasks **MLTDM-1/2/3** track these.
- Validate date ranges (`sdate`/`edate`) against available files before loading.

## Learnings

Durable facts from past tasks, promoted from `log/<ID>.md` by `mark-done` (max ~15).

_None yet._

## Task protocol (dev-hub tasks)

Tasks come from **dev-hub** (`kylermurphy/dev-hub`). Its `CLAUDE.md` → **Task protocol** is the
full, authoritative version; this is the summary. Each task is self-contained: start from its
board row alone.

- **Branch** `task/<ID>-<slug>` off the default branch; never commit to `main`.
- **First commit:** sync this file from its dev-hub master
  (`repos/mltdm/CLAUDE.md`). Edit instructions in the master, never here.
- **Plan** saved to dev-hub `log/<ID>.md` before heavy work, naming who does each step (main
  model or a subagent). `plan-task <ID>` discusses it and **waits for Kyle's go**;
  `run-task <ID>` plans and runs without waiting, stopping only under dev-hub `CLAUDE.md` →
  When to stop and ask. A `plan <ID>` dry run saves nothing. **Draft PR** following dev-hub's `templates/PULL_REQUEST_TEMPLATE.md`
  (not copied here): ID, what, why, how tested, DoD check.
- **Bookkeeping** (`log/<ID>.md`, `TASK_LOG.md` row, board Status → `WIP`) goes straight to
  dev-hub `main`. In a branch-restricted session it goes to the designated branch with an
  open PR instead (say so in chat; never merge it yourself). Only `mark-done <ID>` sets `Done`.
- **Stop states:** `Blocked` (fill `## Blocked / open questions`) or `Usage-stopped`; keep
  `Next step` current and resume with `pickup-task <ID>`.
- **Batches** (`multi-task`, or `plan-task` with several IDs): one branch
  `task/<ID>+<ID>+…-<slug>` and one PR for up to 5 simple tasks; each keeps its own log, and
  commits are prefixed with their ID. A `Blocked` task is dropped from the batch; the rest
  ship. Rules: dev-hub `CLAUDE.md` → Batches.
- **Features** (dev-hub `FEATURE_BOARD.md`): larger work on one long-lived branch
  `feature/<ID>-<slug>` (IDs like `<PREFIX>FA`). Its subtasks (`<PREFIX>FA1`, …) are committed
  straight onto it, each commit prefixed with the subtask ID, after merging the default branch
  in; one draft PR into `main` carries the whole feature. Rules: dev-hub `CLAUDE.md` → Features.
- **Learnings:** mark lasting findings as `Learning:` lines in the log; `mark-done` promotes
  them into `## Learnings` above (via the master).
- **Subagents:** delegate only broad/mechanical work to cheaper models, per dev-hub
  `CLAUDE.md` → Subagents; the main session does all commits and pushes.
- No test suite yet; smoke-test the setup/predict path until MLTDM-4 lands.
- Definition of done = the task's row on dev-hub `TASK_BOARD.md`.

## Task board
This repo's backlog IDs use the **`MLTDM-`** prefix.
