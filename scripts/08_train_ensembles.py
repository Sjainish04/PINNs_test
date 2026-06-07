"""Train 5-seed ensembles of U-Net and GINO sequentially.

Sequential (not parallel) — earlier we saw parallel CPU contention nearly
doubled wall-clock per run. With early-stopping cutting most runs to ~30-50
epochs, total budget is:
    U-Net:  5 × ~6 min  = ~30 min
    GINO:   5 × ~15 min = ~75 min
    Total:  ~105 min

Per-seed outputs land in:
    checkpoints/unet_seed_{0..4}/best.pt
    checkpoints/gino_seed_{0..4}/best.pt
    outputs/unet_seed_{0..4}_training_report.json
    outputs/gino_seed_{0..4}_training_report.json

After training completes, run scripts/09_ensemble_eval.py for the comparison.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

V0 = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2, 3, 4)


def run(cmd: list[str]) -> None:
    t0 = time.time()
    print(f"\n>>> {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=V0)
    dt = time.time() - t0
    print(f">>> Exit {proc.returncode}  ({dt/60:.1f} min)")
    if proc.returncode != 0:
        sys.exit(proc.returncode)


def main() -> None:
    py = sys.executable

    print("=" * 70)
    print(f"Training U-Net × {len(SEEDS)} seeds")
    print("=" * 70)
    for seed in SEEDS:
        run([py, "scripts/06_train_unet.py", "--seed", str(seed), "--suffix", f"seed_{seed}"])

    print()
    print("=" * 70)
    print(f"Training GINO × {len(SEEDS)} seeds")
    print("=" * 70)
    for seed in SEEDS:
        run([py, "scripts/07_train_gino.py", "--seed", str(seed), "--suffix", f"seed_{seed}"])

    print()
    print("All seeds trained. Next: PYTHONPATH=src uv run python scripts/09_ensemble_eval.py")


if __name__ == "__main__":
    main()
