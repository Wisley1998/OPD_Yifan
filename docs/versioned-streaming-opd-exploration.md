# Versioned Streaming OPD Exploration

Date: 2026-07-03

This document summarizes the OPD execution-model exploration, implementation changes, and end-to-end results for the Qwen3-4B student / Qwen3-30B-A3B teacher setup.

## Motivation

The starting hypothesis was that existing OPD systems over-synchronize execution. A typical synchronous OPD implementation runs:

```text
rollout full logical batch
teacher score full logical batch
train full logical batch
sync weights
```

But online OPD does not fundamentally require a stage barrier between rollout, teacher scoring, and learner work. It requires a policy-version boundary:

```text
version k student generates rollout
teacher scores those samples
learner trains on those scores
all logical-batch optimizer work completes
weights sync
version k+1 can start
```

The systems insight is:

```text
OPD needs policy-version synchronization, not stage synchronization.
```

## Implemented Runtime

The implementation extends the existing `StepOffAsyncCoordinator` / `StepOffAsyncScheduler` path.

Relevant files:

```text
opd/coordinator/step_off_async.py
opd/coordinator/opd_mode.py
opd/utils/config.py
tests/test_cpu_stub_pipeline.py
tests/cpu_stub_backends.py
```

Configuration path:

```yaml
pipeline:
  scheduling_mode: n_step_off
  n_step_off:
    step_off: 0
    implementation: streaming
    streaming:
      rollout_backend: async_sample
      ordering: strict   # or arrival
      dispatch_unit: logical_batch
      teacher_emit_unit: scoring_batch
      teacher_transport: coordinator
```

### Versioned Streaming Flow

Within one policy version:

```text
rollout sample finishes
  -> enqueue teacher scoring
    -> teacher score returns
      -> if enough scored samples are ready, dispatch learner mini-batch
```

Only after all samples in the logical batch have been trained does the runtime:

```text
merge mini train results
log one OPD step
sync rollout weights once
advance policy version
```

All measured streaming runs kept:

```text
staleness_mean = 0
n_optim_steps = 8 per logical batch
```

## Scheduling Modes

### Strict Mode

`ordering: strict` preserves fixed logical mini-batch groups:

```text
[0,32), [32,64), ..., [224,256)
```

The learner can dispatch group `i` only after all samples in that fixed group are scored.

This is the cleanest coordinator-only exact mode, but it is vulnerable to early-group response-length tails.

### Arrival Mode

`ordering: arrival` forms learner mini-batches from teacher-score arrival order:

```text
as soon as any 32 scored samples are ready -> train one learner mini
```

This is the fastest current implementation. It preserves zero rollout staleness and the version-level weight-sync boundary, but it changes mini-batch grouping relative to the synchronous baseline.

## 5-Step End-to-End Matrix

Common setup:

```text
student: Qwen/Qwen3-4B-Base
teacher: Qwen/Qwen3-30B-A3B-Instruct-2507
teacher GPUs: 0,1
rollout GPUs: 2,3,4,5
trainer GPUs: 6,7
batch_size: 256
mini_batch_size: 32
micro_batch_size: 2
total_steps: 5
```

Artifacts from the run are not committed to the repository, but the exact run directories used during validation were:

```text
/home/aiscuser/opd/runs/opd_qwen3_4b_30b_a3b_sync_8gpu_5step
/home/aiscuser/opd/runs/opd_qwen3_4b_30b_a3b_versioned_streaming_strict_8gpu_5step
/home/aiscuser/opd/runs/opd_qwen3_4b_30b_a3b_versioned_streaming_arrival_8gpu_5step
```

### Summary

| mode | mean iter s | max iter s | mean rollout/gen s | mean teacher s | mean train s | mean first train s | stale | optim steps | mean avg resp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sync | 684.5 | 731.6 | 395.0 | 39.7 | 249.7 | n/a | 0 | 8 | 2547.5 |
| strict | 655.7 | 699.6 | 407.0 | 413.4 span | 255.0 | 397.9 | 0 | 8 | 2560.8 |
| arrival | 551.3 | 554.6 | 411.5 | 419.6 span | 221.0 | 7.0 | 0 | 8 | 2759.4 |

Speedup vs sync:

```text
strict:  1.04x
arrival: 1.24x
```

Approximate available-overlap lower bound from the sync run:

```text
sync mean iter:        684.5s
max-stage lower bound: 395.0s
```

Gap recovered:

```text
strict:   9.9%
arrival: 46.0%
```

## Conclusions

1. Versioned streaming is a real opportunity. The arrival-order runtime completed 5 real end-to-end steps with zero rollout staleness and a 1.24x speedup over the same 5-step synchronous baseline.

2. Strict fixed-group mode is semantically cleaner but weak. It started learner work only after roughly 398 seconds on average, close to the rollout span. Fixed group 0 is often blocked by response-length tails, so strict mode largely degenerates toward a stage barrier.

3. Arrival-order mode is the best current implementation. It starts learner work in about 7 seconds on average and is the fastest verified 5-step path.

4. The next exact system needs trainer-side support. The current FSDP and Megatron trainer loops perform `zero_grad -> backward -> optimizer.step` inside each train command. A stronger exact runtime needs a new protocol:

```text
begin logical version
backward scored chunk
commit deterministic optimizer step
finish logical version
sync rollout weights
```

That would aim to combine arrival-mode overlap with strict-mode semantics.

## Reproducing The 5-Step Runs

Configs:

```text
configs/baselines/opd_qwen3_4b_30b_a3b_sync_8gpu_5step.yaml
configs/baselines/opd_qwen3_4b_30b_a3b_versioned_streaming_strict_8gpu_5step.yaml
configs/baselines/opd_qwen3_4b_30b_a3b_versioned_streaming_arrival_8gpu_5step.yaml
```

Example:

```bash
RUN_DIR=/path/to/run-dir \
CONFIG=configs/baselines/opd_qwen3_4b_30b_a3b_versioned_streaming_arrival_8gpu_5step.yaml \
bash /home/aiscuser/opd/scripts/run_qwen3_4b_30b_a3b_with_restore.sh
```

## Validation

The implementation was checked with:

```bash
python -m py_compile opd/coordinator/step_off_async.py opd/coordinator/opd_mode.py opd/utils/config.py
PYTEST_ADDOPTS= /home/aiscuser/.conda/envs/asyncopd/bin/python -m pytest -q tests/test_cpu_stub_pipeline.py
```

Result:

```text
10 passed
```

