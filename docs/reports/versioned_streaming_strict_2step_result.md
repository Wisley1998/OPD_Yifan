# Strict Exact Versioned Streaming: 2-Step Result

Date: 2026-07-02

This is Experiment 0.1 from `versioned_streaming_next_experiments_plan.md`.

## Setup

Same 8GPU Qwen setup as the corrected synchronous baseline:

```text
student: Qwen/Qwen3-4B-Base
teacher: Qwen/Qwen3-30B-A3B-Instruct-2507
teacher GPUs: 0,1
rollout GPUs: 2,3,4,5
trainer GPUs: 6,7
batch_size: 256
mini_batch_size: 32
total_steps: 2
ordering: strict
```

Artifacts:

```text
/home/aiscuser/opd/runs/opd_qwen3_4b_30b_a3b_versioned_streaming_strict_8gpu_2step
```

## Result

| mode | mean iter s | mean wall delta s | speedup vs sync iter | staleness | notes |
|---|---:|---:|---:|---:|---|
| sync baseline | 741.5 | n/a | 1.00x | 0 | stage barrier |
| strict exact streaming | 698.0 | 743.5 | 1.06x | 0 | fixed mini groups |
| arrival aggressive streaming | 536.0 | 577.4 | 1.38x | 0 | explicit `ordering: arrival` replay |

Strict exact per-step numbers:

| step | iter s | wall delta s | rollout span s | teacher span s | train sum s | first train s | stale | optim steps | avg resp |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 729.2 | 819.6 | 408.2 | 418.2 | 313.8 | 412.9 | 0 | 8 | 3081.1 |
| 2 | 666.9 | 667.3 | 409.1 | 414.3 | 250.6 | 412.7 | 0 | 8 | 2481.8 |
| mean | 698.0 | 743.5 | 408.7 | 416.3 | 282.2 | 412.8 | 0 | 8 | 2781.5 |

## Semantic Check

The trace confirms fixed mini-batch groups:

```text
lbid=0: [0,32), [32,64), [64,96), [96,128), [128,160), [160,192), [192,224), [224,256)
lbid=1: [0,32), [32,64), [64,96), [96,128), [128,160), [160,192), [192,224), [224,256)
```

Each logical batch had:

```text
8 learner mini-batches
1 rollout weight sync
staleness_mean = 0
```

CPU stub regression test:

```text
10 passed in 30.10s
```

## Interpretation

Strict exact mode is semantically clean, but in this workload it recovers little overlap. The key metric is:

```text
time_to_first_train_seconds ≈ 413s
rollout span ≈ 409s
```

This means fixed group 0 was blocked by a long-tail sample and learner training did not start until essentially the whole rollout/scoring phase was done. The result is close to the synchronous baseline:

```text
sync mean iter:   741.5s
strict mean iter: 698.0s
speedup:          1.06x
```

The explicit arrival-order replay started learner work in 2-6 seconds and reached 1.38x speedup, but it changes mini-batch grouping. This creates a useful design tension:

```text
strict fixed grouping: clean semantics, weak overlap under early-group tails
arrival grouping: strong overlap, relaxed mini-batch equivalence
```

Explicit arrival replay:

| step | iter s | wall delta s | rollout span s | teacher span s | train sum s | first train s | stale | optim steps | avg resp |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 552.9 | 635.3 | 408.3 | 419.4 | 210.5 | 2.25 | 0 | 8 | 2601.3 |
| 2 | 519.1 | 519.6 | 408.6 | 412.2 | 163.4 | 6.17 | 0 | 8 | 1791.0 |
| mean | 536.0 | 577.4 | 408.4 | 415.8 | 187.0 | 4.21 | 0 | 8 | 2196.2 |

Artifacts:

```text
/home/aiscuser/opd/runs/opd_qwen3_4b_30b_a3b_versioned_streaming_arrival_explicit_8gpu_2step
```

## Next Step

The next useful experiment is not just a longer strict run. First, we should add a third mode that keeps deterministic semantics better than arrival order while avoiding early-group tail lock:

```text
deterministic ready-group scheduling
```

Possible design:

```text
predefine groups deterministically
dispatch any ready group, but apply optimizer steps in deterministic group order if the trainer supports delayed stepping
```

If the current trainer API cannot separate backward from optimizer step, then the immediate next experiment should be a medium-length comparison of:

```text
sync baseline
strict exact streaming
arrival aggressive streaming
```

This will quantify the semantic/performance tradeoff before adding a deeper trainer-side accumulation API.
