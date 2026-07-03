# Versioned Streaming OPD: 5-Step End-to-End Matrix

Date: 2026-07-02

This report summarizes the completed 5-step end-to-end experiments for the Qwen3-4B student / Qwen3-30B-A3B teacher setup.

## Setup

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

Run artifacts:

```text
/home/aiscuser/opd/runs/opd_qwen3_4b_30b_a3b_sync_8gpu_5step
/home/aiscuser/opd/runs/opd_qwen3_4b_30b_a3b_versioned_streaming_strict_8gpu_5step
/home/aiscuser/opd/runs/opd_qwen3_4b_30b_a3b_versioned_streaming_arrival_8gpu_5step
```

Configs:

```text
/home/aiscuser/opd/configs/baselines/opd_qwen3_4b_30b_a3b_sync_8gpu_5step.yaml
/home/aiscuser/opd/configs/baselines/opd_qwen3_4b_30b_a3b_versioned_streaming_strict_8gpu_5step.yaml
/home/aiscuser/opd/configs/baselines/opd_qwen3_4b_30b_a3b_versioned_streaming_arrival_8gpu_5step.yaml
```

## Modes

### Sync Baseline

Classic stage-barrier OPD:

```text
rollout full batch -> teacher score full batch -> train full batch -> sync
```

### Strict Versioned Streaming

Exact fixed mini-batch grouping:

```text
group 0 = [0,32)
group 1 = [32,64)
...
group 7 = [224,256)
```

The learner can train group `i` only after that fixed group is fully scored. Weight sync still happens once per policy version.

### Arrival Versioned Streaming

Aggressive streaming:

```text
as soon as any 32 scored samples are ready -> train one learner mini
```

This preserves zero rollout staleness and the version-level weight-sync boundary, but it changes mini-batch grouping relative to the sync baseline.

## Results

Summary:

| mode | mean iter s | max iter s | mean wall delta s | mean rollout/gen s | mean teacher s | mean train s | mean first train s | stale | optim steps | mean avg resp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sync | 684.5 | 731.6 | 702.8 | 395.0 | 39.7 | 249.7 | n/a | 0 | 8 | 2547.5 |
| strict | 655.7 | 699.6 | 673.1 | 407.0 | 413.4 span | 255.0 | 397.9 | 0 | 8 | 2560.8 |
| arrival | 551.3 | 554.6 | 569.7 | 411.5 | 419.6 span | 221.0 | 7.0 | 0 | 8 | 2759.4 |

Speedup vs sync mean iter:

```text
strict:  1.04x
arrival: 1.24x
```

Approximate overlap gap recovery:

```text
sync mean iter:          684.5s
max-stage lower bound:   395.0s
strict gap recovered:    9.9%
arrival gap recovered:   46.0%
```

Per-step data:

| mode | step | iter s | rollout/gen s | teacher s | train s | first train s | stale | avg resp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sync | 1 | 704.3 | 391.7 | 42.4 | 270.2 | n/a | 0 | 2613.1 |
| sync | 2 | 662.9 | 393.3 | 36.0 | 233.7 | n/a | 0 | 2319.4 |
| sync | 3 | 647.4 | 394.6 | 35.6 | 217.2 | n/a | 0 | 2327.5 |
| sync | 4 | 676.0 | 396.2 | 38.3 | 241.5 | n/a | 0 | 2413.3 |
| sync | 5 | 731.6 | 399.4 | 46.3 | 285.9 | n/a | 0 | 3064.3 |
| strict | 1 | 699.6 | 405.2 | 413.0 span | 287.7 | 409.6 | 0 | 2689.1 |
| strict | 2 | 632.9 | 407.4 | 414.2 span | 226.3 | 404.8 | 0 | 2312.1 |
| strict | 3 | 627.8 | 407.2 | 410.6 span | 263.2 | 358.7 | 0 | 2680.7 |
| strict | 4 | 661.8 | 407.3 | 415.3 span | 252.3 | 407.9 | 0 | 2622.9 |
| strict | 5 | 656.2 | 408.1 | 414.0 span | 245.7 | 408.7 | 0 | 2499.3 |
| arrival | 1 | 554.3 | 411.1 | 420.4 span | 211.5 | 2.6 | 0 | 2546.9 |
| arrival | 2 | 552.4 | 410.3 | 419.0 span | 222.8 | 2.1 | 0 | 2829.9 |
| arrival | 3 | 552.2 | 411.9 | 419.4 span | 224.9 | 9.0 | 0 | 2855.7 |
| arrival | 4 | 543.2 | 412.2 | 418.4 span | 211.2 | 10.7 | 0 | 2574.0 |
| arrival | 5 | 554.6 | 412.3 | 420.8 span | 234.5 | 10.7 | 0 | 2990.3 |

In streaming modes, `teacher s` is a span, not an additive stage duration. It overlaps rollout and learner work.

## Main Conclusions

### 1. Versioned streaming is stable for 5 real steps

Both strict and arrival streaming completed 5/5 steps with:

```text
staleness_mean = 0 for all steps
n_optim_steps = 8 for all steps
no OOM
no queue deadlock
```

This moves the result beyond a 2-step profiling trick.

### 2. Strict fixed-group exact mode is semantically clean but weak

Strict mode starts learner work very late:

```text
mean time_to_first_train = 397.9s
mean rollout/gen span    = 407.0s
```

So fixed group 0 is often blocked by response-length tail samples. In practice, strict fixed grouping largely degenerates toward a stage barrier. It only improves mean iter time from `684.5s` to `655.7s`.

### 3. Arrival-order streaming is the best current implementation

Arrival mode starts learner work almost immediately:

```text
mean time_to_first_train = 7.0s
```

It reduces mean iter time to `551.3s`, a `1.24x` speedup over the 5-step sync baseline, while keeping rollout staleness at zero.

This is the best current code path for the requested 5-step end-to-end setup.

### 4. The deeper exact solution needs trainer-side support

The current FSDP and Megatron trainer loops execute optimizer steps inside each train command:

```text
optimizer.zero_grad()
backward()
optimizer.step()
```

The coordinator cannot implement "early arbitrary chunk backward, deterministic delayed optimizer commit" without a new trainer API that separates:

```text
begin logical version
backward scored chunk
commit optimizer step for deterministic mini group
finish logical version
```

That is the next real system design step. It is larger than a scheduler-only patch.

## Final Selected Path

For the current 5-step end-to-end validation, the optimal implemented path is:

```text
pipeline.n_step_off.implementation = streaming
pipeline.n_step_off.streaming.ordering = arrival
```

It is the fastest verified implementation under the planned setup:

```text
arrival mean iter: 551.3s
sync mean iter:    684.5s
strict mean iter:  655.7s
```

## Follow-Up Design

To turn this into a stronger OSDI-level exact system, the next implementation should add a trainer-side versioned accumulation protocol. The design target is:

```text
stream scored chunks early
perform learner backward early
preserve deterministic optimizer-step semantics
sync rollout weights only after version completion
```

That would aim to combine arrival-mode overlap with strict-mode semantics.

