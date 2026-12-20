# AIC cable insertion: working notes for Claude

Team prototype for the AI for Industry Challenge (Intrinsic): a UR5e in
Gazebo inserts SFP modules and SC fiber connectors into randomized task
boards, using only the three wrist cameras, joint states and the wrist
force sensor. Our code is `aic_utils/aic_perception` on `main`; everything
else in the repo is the organisers' toolkit.

## Ramp-up, in this order

1. This file: status, rules, how to run things, open problems.
2. [aic_utils/aic_perception/README.md](../aic_utils/aic_perception/README.md):
   the models, the policy, the data pipeline, every script and config.
3. [history.md](history.md): the dated record of every benchmark,
   experiment and decision. Read the last three sections closely; skim
   the rest when a topic comes up.
4. `aic_utils/aic_perception/runs/README.md` (on this machine, gitignored):
   map of checkpoints, benchmark tooling, reports, videos and decks.

## Status (2026-12-20, `main` at f8ccdb5)

- Policy `PerceptionInsert`: scene estimator → SC target vote from above
  the SC rail → high transit (SC) → coarse hover and re-estimate →
  pre-contact → closed-loop servo on the close-range refiner → stiff-lateral
  guarded descent → spiral search → compliant press with lip-aware
  lift-and-retry. Returns home first if a trial starts away from home.
- 40-trial benchmark (26 SFP, 14 SC, unseen boards): mean **3292** over 7
  runs (previous version 2876 ± 141 over 20). Full insertions SFP 87.4%,
  SC 79.6% (were 71.0% and 47.1%). Report:
  `runs/analysis/stack/report.md` and `subsystems.md`.
- One run swings about ±150 points: compare versions on averages of
  several full runs, or with an interleaved A/B on the trials that matter.

## Open problems (biggest first)

1. **Simulator reset fault** (~1 batch in 20, also hit the old policy): after
   a successful insertion the reset sometimes leaves stale physics
   entities (`Physics.cc:3188 ... does not exist` floods `engine.log`); the
   arm is not homed and the cable spawns with a different grasp. The policy
   now returns home; the grasp change (7–15 mm, 12–22°) still fails those
   trials. Next step: estimate the plug pose in the hand per trial from
   the wrist cameras (the refiner's `update_grasp` covers ≤ 6 mm, no
   rotation).
2. **SC entry**: 17% of SC contacts still stall or slide although the plug
   arrives 0.23 mm off axis (median).
3. **Counting**: seated plugs the scorer does not count (its touch sensor
   needs 1 s of exclusive contact) cost ~70 points a run. A 2.5 s seat hold
   was score-neutral and was removed.
4. **bench_02_sc** (SC port at the rail end) still fails: contact ~5 mm
   above the port face; suspected plug body against the slot end.
5. SFP grasp calibration has a constant ~1.6 mm offset.

## How we work (team rules)

- Questions get answers and proposals only. Edit code or configs only on an
  explicit instruction ("implement", "fix", "do it").
- Fix root causes, not symptoms: no hacks or tuning around a bug. Diagnose
  from the logs and the simulator or scorer source first.
- Prototype lab: work is sequential. Retraining and recollecting are fine
  when they are the right fix.
- Bare-minimum MVP, config-driven scripts (no CLI args), single `pixi run`
  commands. No leading-underscore names. Helpers go in `utils`, and use
  standard libraries (e.g. transforms3d) instead of handwritten math.
  Vectorized GPU code. These rules apply to the whole codebase.
- READMEs hold the big picture only.
- Competition honesty: the policy may use only what the competition
  provides. Ground truth (`/scoring/tf`) is for logging, never control.
- Never touch system or NVIDIA drivers. Everything runs in the existing pixi
  env and the `aic_eval:phase1` image; install nothing.
- Long jobs (collection, training): give terminal commands unless the user
  delegates the run.
- Sim trials: run them only when the user asks. One sim instance at a time
  (parallel instances distort results). Leave no stale containers or
  processes: kill by PID found with a bracketed grep
  (`ps -eo pid,cmd | grep -E "lib/aic_mode[l]|run_infer[e]nce"`), never
  `pkill -f` with a pattern that appears in the same command (it kills
  your own shell), and re-list to prove nothing remains.
- Git: only `origin` (ensembl-ai/aic) and only the current working branch
  (`main`). Never push, PR, or merge against `parent` (intrinsic-dev/aic);
  touch other branches only when the user asks.
  Commit a policy change only when it beats the current best benchmark.
- Before every commit run the system `black --check .` from the repo root
  (CI uses the Ubuntu `black` package, default line length 88) and the
  tests (`pixi run --locked python -m pytest -q` in
  `aic_utils/aic_perception`, 50 tests).
- Keep the dev environment clean: nothing outside the repo (no saved
  patches, backups or scratch runners). Run logs and tooling go in the
  gitignored `aic_utils/aic_perception/runs/`. Revert dropped experiments
  with git.
- After every benchmark, training run or design decision, append a dated
  entry to [history.md](history.md); put new standing rules here.
- Keep answers short; give the immediate next step, not everything at once.
  Presentations and posts: plain, professional, no hype.

## Running things (from the repo root)

The machine: Windows + WSL2, Core Ultra 9 285K (24 cores), 31 GB RAM,
RTX 5090 (32 GB). The sim image `aic_eval:phase1` is built from this repo
(phase-1 board, `sc_port_1` on rail 0); the old ghcr image has a different
SC layout and must not be used. Checkpoints: `runs/scene_estimator_v5`
and `runs/refiner_v1` (selected in `configs/infer.json`). Datasets:
`aic_utils/aic_perception/data/aic_v3` and `aic_v4_close`.

All `runs/...` paths below are under `aic_utils/aic_perception/`.

| Goal | Command | Time |
|---|---|---|
| Any engine config, one instance, cleaned up | `bash runs/benchmark/run_trials.sh <trials.yaml> <log_dir>` | ~1 min/trial |
| One benchmark batch with full logging | `bash runs/benchmark/reliability_v1/run_batch.sh 0 runs/benchmark/batch_<B>.yaml <out_dir>` | ~8.5 min |
| Full 40-trial benchmark, N runs | `bash runs/benchmark/run_full.sh <out_dir> <N>` | ~35 min per run |
| Interleaved A/B of config overrides | `bash runs/experiments/ab.sh <exp_dir> <N>` (dir holds `trials.yaml`, `A.json`, `B.json`), then `pixi run --locked python runs/experiments/ab_report.py <exp_dir>` | per trial set |
| Per-subsystem scorecard and outcome report | see `runs/analysis/stack_study.py` (assembles runs in the study layout, then `benchmark/reliability_v1/analyze.py` and `analysis/subsystems.py`) | minutes |

`run_batch.sh` writes `engine.log`, `policy.log`, `inference.log`,
`trials.jsonl` and light per-trial recordings. Scores:
`grep -E "Trial '|Total Score" engine.log`. The policy log has
`[ground truth]` lines (port error, plug offset and rotation at each
phase); `trials.jsonl` has one record per trial with every phase.

To run the trials by hand, with `S` a log directory (see the package README
for the GUI variant):

```bash
docker run -d --rm --name aic_eval_run --network host \
  -v $PWD/aic_utils/aic_perception/configs/engine_trials.yaml:/engine_trials.yaml:ro \
  --device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl:ro \
  -e LD_LIBRARY_PATH=/usr/lib/wsl/lib -e GALLIUM_DRIVER=d3d12 -e MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA \
  aic_eval:phase1 ground_truth:=true start_aic_engine:=true gazebo_gui:=false launch_rviz:=false \
  aic_engine_config_file:=/engine_trials.yaml model_discovery_timeout_seconds:=300
pixi run --locked python aic_utils/aic_perception/scripts/run_inference.py > $S/inference.log 2>&1 &
PYTHONPATH=$PWD/aic_utils/aic_perception pixi run --locked ros2 run aic_model aic_model \
  --ros-args -p use_sim_time:=true -p policy:=aic_perception.policies.PerceptionInsert > $S/policy.log 2>&1 &
```

## Pitfalls already paid for

- TF keeps frames of deleted entities: a "cable still in the port" after a
  reset is a stale frame, not physics.
- A collapsed batch (every trial failing from some point) is the simulator
  reset fault: `grep -c "physics entity ptr" engine.log` > 0.
- The scorer counts an insertion only after 1 s of exclusive tip contact;
  a plug at full depth can still score partial.
- The SC port has a 0.25 mm lip 10.5 mm deep (port model
  `cube_collider_box.001`); plugs > 1.5 mm or > 1° off at contact jam on it.
- Ground-truth frames for analysis are the schema frames
  (`task_board/.../*_entrance`); the recorders already log them.
- Config validation is strict: floats must be positive, unknown keys fail.
