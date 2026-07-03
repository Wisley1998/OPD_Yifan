# Versioned Streaming OPD: Real 8GPU Quick Validation

Date: 2026-07-02

This validates the zero-staleness versioned streaming OPD idea on the same real Qwen setup used by the corrected synchronous baseline.

## Setup

- Student: `Qwen/Qwen3-4B-Base`
- Teacher: `Qwen/Qwen3-30B-A3B-Instruct-2507`
- GPUs:
  - teacher: 0,1
  - rollout: 2,3,4,5
  - trainer: 6,7
- Trainer batch: `batch_size=256`, `mini_batch_size=32`, `micro_batch_size=2`
- Steps: 2
- Config:
  - `/tmp/async-opd/configs/baselines/opd_qwen3_4b_30b_a3b_versioned_streaming_8gpu_2step.yaml`
  - `/home/aiscuser/opd/configs/baselines/opd_qwen3_4b_30b_a3b_versioned_streaming_8gpu_2step.yaml`
- Artifacts:
  - `/home/aiscuser/opd/runs/opd_qwen3_4b_30b_a3b_versioned_streaming_learner_8gpu_2step`

## Implementation

The existing `StepOffAsyncCoordinator` path was extended from rollout-to-teacher streaming into versioned learner streaming for `step_off=0`.

Inside one policy version:

1. rollout samples are emitted as they finish;
2. teacher scoring starts immediately per scoring microbatch;
3. once `mini_batch_size=32` scored samples are available, learner train is dispatched immediately;
4. the coordinator accumulates the 8 learner mini results;
5. rollout weight sync happens once, only after all 256 samples in the logical batch have been trained.

The run keeps `staleness_mean=0`: no rollout for version `k+1` starts before version `k` completes training and sync.

## Results

Corrected synchronous baseline:

| step | rollout s | teacher s | train s | iter s | avg resp |
|---:|---:|---:|---:|---:|---:|
| 1 | 401.2 | 47.4 | 297.1 | 745.6 | 2961.7 |
| 2 | 400.4 | 44.5 | 292.5 | 737.3 | 2875.5 |
| mean | 400.8 | 46.0 | 294.8 | 741.5 | 2918.6 |

Versioned streaming run:

| step | iter s | wall delta s | rollout span s | teacher span s | train sum s | first train s | stale | optim steps | avg resp |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 546.1 | 633.0 | 408.8 | 415.0 | 220.3 | 2.32 | 0 | 8 | 2746.3 |
| 2 | 541.2 | 541.7 | 408.7 | 414.1 | 201.4 | 3.97 | 0 | 8 | 2409.3 |
| mean | 543.7 | 587.3 | 408.7 | 414.6 | 210.9 | 3.15 | 0 | 8 | 2577.8 |

The `teacher span` is not additive stage time. It spans the interval from first teacher scoring to last teacher scoring and overlaps rollout and learner work.

Against the corrected synchronous baseline mean iter time:

- baseline mean: `741.5s`
- versioned streaming mean `iter_seconds`: `543.7s`
- speedup: `1.36x`
- reduction: `26.7%`

Using wall deltas including first-step startup effects:

- versioned streaming mean wall delta: `587.3s`
- speedup vs baseline mean iter: `1.26x`
- reduction: `20.8%`

## Interpretation

This supports the paper hypothesis: the important synchronization boundary is the policy-version boundary, not the full `rollout -> teacher -> train` stage barrier. The learner starts within 2-4 seconds after version submission rather than waiting for all 256 rollouts and all teacher scores.

The first negative attempt only streamed rollout into teacher and still waited for all 256 scored samples before learner training. That reduced some teacher barrier cost but did not expose the main overlap. The final implementation streams into learner mini-batches and gives the clear speedup above.

## Caveat

For this quick validation, learner mini-batches were formed in teacher-score arrival order once 32 scored samples were ready. This preserves zero rollout staleness and one policy-version sync boundary, but it is not byte-for-byte equivalent to the synchronous baseline's original fixed mini-batch grouping/order.

After this run, the implementation was tightened to support two explicit modes:

- `ordering: strict`: fixed logical mini-batch groups, dispatched in group order; this is the exact-mode path.
- `ordering: arrival`: teacher-score arrival-order grouping; this is the aggressive opportunity path used by the 1.36x quick validation.

The 1.36x result should therefore be read as proof-of-opportunity. The next real run should compare synchronous baseline, strict exact versioned streaming, and arrival-order aggressive streaming over a longer horizon.

## Verification

Commands completed:

```bash
cd /tmp/async-opd
python -m py_compile opd/coordinator/step_off_async.py opd/coordinator/opd_mode.py
PYTEST_ADDOPTS= /home/aiscuser/.conda/envs/asyncopd/bin/python -m pytest -q tests/test_cpu_stub_pipeline.py
```

Result:

```text
10 passed in 30.42s
```
