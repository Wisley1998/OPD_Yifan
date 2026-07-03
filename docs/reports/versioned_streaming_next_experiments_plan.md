# Versioned Streaming OPD: Next Experiments Plan

Date: 2026-07-02

The current result is a proof-of-opportunity: arrival-order versioned streaming ran for 2 real steps and improved mean step time from `741.5s` to `543.7s`, while keeping rollout staleness at zero. It is not yet enough for an OSDI-level claim.

This plan lists the experiments needed to turn the prototype into a defensible system result.

## Phase 0: Sanity And Semantics

Goal: prove the exact-mode scheduler works on the real 8GPU setup.

### Experiment 0.1: strict exact 2-step sanity

Config:

```text
Qwen3-4B student
Qwen3-30B-A3B teacher
8 GPUs
batch_size=256
mini_batch_size=32
total_steps=2
pipeline.n_step_off.streaming.ordering=strict
```

Expected behavior:

```text
fixed mini groups: [0,32), [32,64), ...
8 learner mini-batches per logical batch
1 rollout weight sync per logical batch
staleness_mean = 0
```

Pass criteria:

```text
run completes
n_optim_steps = 8 per step
staleness_mean = 0
time_to_first_train_seconds is much smaller than full rollout time
no teacher/trainer queue deadlock
```

Output:

```text
runs/opd_qwen3_4b_30b_a3b_versioned_streaming_strict_8gpu_2step
```

## Phase 1: Short Comparative Matrix

Goal: compare the three execution modes with identical 2-step setup.

Modes:

```text
synchronous baseline
strict exact versioned streaming
arrival-order aggressive versioned streaming
```

Metrics:

```text
iter_seconds
wall_delta_seconds
generate_seconds / teacher span / train_seconds
time_to_first_scored_seconds
time_to_first_train_seconds
staleness_mean
n_optim_steps
avg_response_length
GPU utilization trace
```

Pass criteria:

```text
strict exact mode preserves clean semantics
arrival mode remains the upper-bound opportunity point
both streaming modes keep staleness_mean = 0
```

## Phase 2: Medium-Length Stability Runs

Goal: determine whether the runtime is stable beyond a profiling trick.

Initial length:

```text
50 steps if queue/memory behavior is uncertain
100-200 steps once stable
```

Modes:

```text
synchronous baseline
strict exact versioned streaming
arrival-order aggressive versioned streaming
AsyncOPD / fully_async baseline if available
```

Metrics:

```text
mean / p50 / p95 step time
learning curve
KL statistics
response length distribution
teacher queue depth
scored buffer depth
trainer idle time
GPU memory over time
GPU utilization breakdown
failure/retry/deadlock count
```

Pass criteria:

```text
strict exact mode produces comparable learning curve to sync
streaming runtime has no queue buildup or memory growth
step-time speedup persists beyond the first few steps
```

## Phase 3: Resource And Length Sensitivity

Goal: show this is a runtime design result, not one lucky setup.

Vary:

```text
teacher/student ratio
teacher scoring batch size
response length cap or dataset slice
mini_batch_size
rollout GPU count if resources permit
```

Questions:

```text
When does strict exact lose overlap because early fixed groups hit long tails?
How much extra speed does arrival-order grouping buy?
When does teacher become the bottleneck and need queue-aware scheduling?
How close can the runtime get to max(rollout, teacher, train)?
```

## Phase 4: Paper Evidence

The final paper-quality evidence should show:

1. Stage-barrier OPD leaves GPUs idle even though the algorithm only needs policy-version synchronization.
2. Strict versioned streaming preserves zero-staleness synchronous OPD semantics.
3. The runtime improves end-to-end throughput and utilization without hurting learning curves.
4. Arrival-order mode provides a useful aggressive variant, but the main semantic claim rests on strict mode.
5. AsyncOPD can be faster in some settings, but pays with stale samples or changed semantics; versioned streaming occupies the exact synchronous point in the design space.

