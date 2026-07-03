# Versioned Streaming OPD Implementation Notes

Date: 2026-07-02

This note explains how the quick versioned streaming OPD prototype was implemented in `/tmp/async-opd`.

## Core Idea

The original synchronous OPD execution is effectively:

```text
rollout full logical batch
teacher score full logical batch
train full logical batch
sync weights
```

The prototype changes the execution model to:

```text
rollout sample finishes
  -> teacher score that sample/microbatch
    -> once enough scored samples are ready, train one learner mini-batch
repeat inside the same policy version
sync weights only after the whole logical batch is trained
```

The key rule is that the optimizer/weight-sync boundary remains the policy-version boundary. Rollout for version `k+1` is not submitted until all samples for version `k` have been scored and trained, and the trained weights have been synced. This is why the measured rollout staleness remains zero.

There are now two learner streaming modes:

```text
ordering: strict   -> exact fixed mini-batch groups, paper-quality semantics
ordering: arrival  -> aggressive arrival-order mini-batches, faster opportunity prototype
```

## Where It Hooks Into The System

The implementation uses the existing async step-off path:

```yaml
pipeline:
  scheduling_mode: n_step_off
  n_step_off:
    step_off: 0
    implementation: streaming
```

That selects `StepOffAsyncCoordinator` and `StepOffAsyncScheduler` in:

```text
/tmp/async-opd/opd/coordinator/step_off_async.py
```

Before this change, that path already allowed rollout samples to stream into teacher scoring. The missing part was that learner training still waited until all 256 samples in the logical batch were scored. I extended it so learner mini-batches can be dispatched as soon as enough scored samples are available.

## Logical Batch State

The `_LogicalBatch` record now tracks both data readiness and training progress:

```text
samples              rollout outputs by sample index
scored               teacher-scored samples by sample index
scored_order         arrival order of scored samples
trained_indices      samples already sent to learner
train_results        per-mini train results
first_scored_at      timestamp for latency-to-first-score
train_first_dispatch_at
first_teacher_start_at / last_teacher_end_at
```

This lets the coordinator answer two questions independently:

1. Is the full version complete enough to sync?
2. Is there already enough scored data to train the next mini-batch?

The old scheduler only used the first question.

## Teacher Timing

`_TeacherMicrobatcher._score_batch()` now annotates each scored sample with:

```text
teacher_mono_start
teacher_mono_end
```

These timestamps let the final log report teacher span instead of treating teacher work as a separate additive stage. In streaming mode, teacher time overlaps rollout and learner work, so summing `rollout + teacher + train` would be misleading.

## Learner Streaming Dispatch

The main change is in `_maybe_dispatch_train()`.

For `step_off=0`, non-direct teacher transport, and `mini_batch_size < batch_size`, the scheduler enters stream-train mode.

### Strict Exact Mode

With:

```yaml
pipeline:
  n_step_off:
    streaming:
      ordering: strict
```

the coordinator preserves fixed logical mini-batch grouping:

```text
group 0 = samples [0, 32)
group 1 = samples [32, 64)
...
group 7 = samples [224, 256)
```

The next group is dispatched only when all samples in that fixed group have teacher scores:

```python
group_start = rec.next_train_start
group_end = min(group_start + mini_batch_size, rec.expected)
selected = list(range(group_start, group_end))
if any(idx not in rec.scored for idx in selected):
    return False
```

This mode is the cleaner synchronous OPD semantics: no stale rollout, no arrival-order regrouping, and one weight sync after the whole policy version completes.

### Arrival Aggressive Mode

With:

```yaml
pipeline:
  n_step_off:
    streaming:
      ordering: arrival
```

the scheduler uses teacher-score arrival order:

```python
ready_indices = [
    idx for idx in rec.scored_order
    if idx not in rec.trained_indices
]
```

Once at least `mini_batch_size` scored samples are ready, it selects the next 32 arrival-order samples and builds a normal trainer payload:

```text
split_gen_teacher(samples, pad_teacher_fn=pad_teacher)
mode.async_train(gen_out, teacher_out)
```

The trainer is still invoked through the existing async train interface. The coordinator waits for that mini result in a single-thread train pool, records it, then dispatches the next ready mini.

This avoids introducing a new trainer backend for the quick validation. It can expose more overlap under response-length tails, but it changes mini-batch grouping relative to the synchronous baseline.

## Version Boundary

The important part is in `_complete_train_and_sync()`.

For non-final streamed mini-batches:

```text
record train result
mark those sample indices as trained
clear pending_train
do not sync weights
do not advance policy version
return to scheduler loop
```

Only when the final mini-batch completes:

```text
merge all mini train metrics
log one OPD train step
sync weights once
advance weight version
remove the logical batch
submit the next version
```

So the externally visible policy-version behavior remains:

```text
version k rollout -> version k scoring -> version k learner work -> one sync -> version k+1
```

The overlap is internal to version `k`.

## Metric Merging

Because the trainer returns one result per streamed mini-batch, I added `_merge_stream_train_results()` to construct one logical step result:

```text
n_tokens: sum
n_optim_steps: sum
train_seconds: sum
kl_loss: token-weighted average
grad_norm: max
timing.mono_start: first mini start
timing.mono_end: last mini end
```

`OPDMode.log_train_step()` also accepts an explicit `timing["iter_seconds"]`, because streaming stages overlap and should not be logged as a sum of stage durations.

## CPU Test

I added a CPU stub test that uses:

```text
logical batch size = 4
mini batch size = 2
step_off = 0
implementation = streaming
```

It verifies that:

```text
two learner train commands are dispatched
only one weight sync happens
```

This catches the main scheduling contract of the prototype.

## What This Prototype Proves

The real 8GPU run showed:

```text
sync baseline mean iter:        741.5s
versioned streaming mean iter:  543.7s
speedup:                       1.36x
staleness_mean:                0
```

The most important evidence is `time_to_first_train_seconds`:

```text
step 1: 2.32s
step 2: 3.97s
```

That means learner work starts almost immediately after the first scored mini-batch, instead of waiting for the full 256-sample rollout and teacher barrier.

## Current Status

The initial real 8GPU measurement used the aggressive arrival-order behavior even though the config field was named `strict`. That result should be interpreted as proof-of-opportunity, not as a final exact synchronous OPD result.

After the critique, the implementation was tightened:

```text
ordering: strict  -> fixed mini-batch groups, exact mode
ordering: arrival -> arrival-order grouping, aggressive mode
```

The CPU stub test now validates the key scheduler contract for strict streaming: multiple learner train commands inside one policy version, but a single rollout weight sync.

## Remaining Work For OSDI-Quality Evidence

The two-step run is not enough for a paper claim. It only proves that the execution model runs in the real 8GPU setup and has overlap opportunity.

The next experiments should be:

1. run medium-length OPD jobs, at least hundreds of steps, for synchronous, strict versioned streaming, aggressive versioned streaming, and AsyncOPD;
2. compare learning curves and final metrics, not only step time;
3. report queue depths, teacher backlog, GPU utilization, memory, and long-tail response behavior;
4. evaluate different response length distributions and teacher/student resource ratios;
5. quantify how much of the theoretical overlap gap each mode closes.

The stronger system claim should be:

```text
Strict online OPD needs policy-version synchronization, not stage synchronization.
Versioned streaming exposes that minimal synchronization contract to the runtime,
overlaps rollout, teacher scoring, and learner work inside one version, and preserves
zero-staleness synchronous semantics.
```
