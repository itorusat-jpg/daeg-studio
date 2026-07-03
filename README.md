# DAEG Studio

Training telemetry, instability alerts, offline HTML dashboards and a
continual-learning benchmark suite. Companion product to the
[daeg](../daeg) optimizer package — the telemetry layer also works with
any plain torch optimizer (with fewer signals).

Copyright (c) 2026 Pavlov Kirill Leonidovich <itorusat@gmail.com>
All rights reserved. Proprietary.

## Status

v0.1.0 — working prototype. 30/30 tests passing. No billing/licensing
integration yet: tiers are enforced in code (`tier=` argument or
`DAEG_STUDIO_TIER` env var), the license backend plugs into
`daeg_studio/tiers.py:resolve_tier` later.

## Tiers (by usage complexity)

| Tier | What you get |
|---|---|
| `free` | Nothing from Studio — use the daeg optimizer directly. |
| `pro` | `TelemetryRecorder` (per-step loss/lr + DAEG cognitive state, g_daeg, confidence, meta-tuner params), instability alerts (loss spikes, lr jumps, state thrash), standalone offline HTML dashboard. |
| `enterprise` | Everything in `pro` + continual-learning benchmark suite (catastrophic-forgetting measurement, multi-optimizer comparison). |

## Quickstart

```python
from daeg import AdamWithDAEGModulation
from daeg_studio import TelemetryRecorder, write_dashboard

opt = AdamWithDAEGModulation(model.parameters(), lr=1e-3)
rec = TelemetryRecorder(opt, tier="pro")

for step in range(n_steps):
    ...
    loss.backward()
    opt.step()
    rec.record(loss.item())

write_dashboard(rec.rows, "run.html", tier="pro")   # opens offline in a browser
```

Full demo: `python examples/demo_quickstart.py` — trains a model,
writes `examples/dashboard_demo.html`, runs the enterprise comparison.

## Continual-learning suite (enterprise)

```python
from daeg_studio import compare
results = compare(n_tasks=3, steps_per_task=200, seed=0, tier="enterprise")
```

Measures catastrophic forgetting on synthetic linear-teacher tasks
(CPU, seconds, no downloads). Honest scope: this is a *mechanism*
benchmark, not a SOTA claim.

Measured result (5 seeds, 3 tasks x 200 steps,
`benchmarks/continual_multiseed.py`):

| Optimizer | Forgetting | Final accuracy |
|---|---|---|
| Adam | +0.601 ± 0.028 | 0.475 ± 0.014 |
| DAEG_HYBRID | **+0.293 ± 0.032** | 0.480 ± 0.017 |

DAEG_HYBRID forgets ~2x less than Adam at equal final accuracy,
consistently across all 5 seeds. Synthetic tasks only — real-dataset
validation (split-CIFAR) is the next step before any external claim.

### Ablation

An ablation study (`benchmarks/continual_ablation.py`, same 5 seeds)
identified which internal mechanism drives the forgetting reduction.
Details are internal: see `benchmarks/INTERNAL_ABLATION.md` (do not copy
into public materials — public wording is "an internal damping mechanism
identified via ablation").

## Requirements

- Python >= 3.11, numpy >= 1.26, torch >= 2.0
- The `daeg` package for rich telemetry and the default enterprise
  comparison (sibling repo; without it Studio degrades to loss/lr
  telemetry and skips the DAEG comparison).

## Tests

```
python -m pytest -q     # 30 tests
```
