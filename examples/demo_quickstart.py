"""
DAEG Studio quickstart: train a small model with the DAEG optimizer,
record telemetry, write a standalone HTML dashboard, and (enterprise)
run the continual-learning comparison.

Run from the daeg-studio folder:
    python examples/demo_quickstart.py
Outputs:
    examples/dashboard_demo.html
    console summary of the continual-learning comparison
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "daeg")))

import torch
import torch.nn as nn

from daeg import AdamWithDAEGModulation
from daeg_studio import TelemetryRecorder, write_dashboard, compare

TIER = "enterprise"   # demo shows everything; change to "pro" / "free" to see gating


def main():
    # ── Pro tier: telemetry + dashboard ─────────────────────────────────────
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 8))
    opt = AdamWithDAEGModulation(model.parameters(), lr=2e-3)
    rec = TelemetryRecorder(opt, tier=TIER)
    criterion = nn.CrossEntropyLoss()

    for _ in range(200):
        x = torch.randn(16, 32)
        y = torch.randint(0, 8, (16,))
        opt.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        opt.step()
        rec.record(loss.item())

    out = os.path.join(os.path.dirname(__file__), "dashboard_demo.html")
    write_dashboard(rec.rows, out, title="DAEG Studio — demo run", tier=TIER)
    print(f"dashboard: {out}")
    print(f"steps: {len(rec.rows)}, "
          f"daeg telemetry: {rec.has_daeg_telemetry}, "
          f"state transitions: {len(rec.state_transitions())}")

    # ── Enterprise tier: continual-learning comparison ───────────────────────
    print("\ncontinual-learning comparison (synthetic tasks, CPU):")
    results = compare(n_tasks=3, steps_per_task=200, seed=0, tier=TIER)
    for name, r in results.items():
        if isinstance(r, str):
            print(f"  {name}: {r}")
            continue
        print(f"  {name:12s} mean_final_acc={r['mean_final_acc']:.4f} "
              f"forgetting={r['forgetting']:+.4f}")


if __name__ == "__main__":
    main()
