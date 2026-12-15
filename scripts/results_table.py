"""Print a markdown results table from run outputs, so README numbers are copied, not typed.

    uv run python scripts/results_table.py runs/siamese_unet
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    rows = []
    for run in map(Path, sys.argv[1:]):
        cfg = json.loads((run / "config.json").read_text())
        thr = json.loads((run / "threshold.json").read_text())
        test = json.loads((run / "eval_test.json").read_text())
        epochs = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]
        train_h = sum(e["train_seconds"] for e in epochs) / 3600
        rows.append(
            f"| {test['model']} | {test['params'] / 1e6:.2f}M | {test['checkpoint_epoch']}/{cfg['epochs']} "
            f"| {thr['threshold']:.2f} | {thr['val_at_selected']['f1']:.4f} "
            f"| **{test['f1']:.4f}** | {test['iou']:.4f} | {test['precision']:.4f} | {test['recall']:.4f} "
            f"| {train_h:.2f} h |"
        )
    print(
        "| Model | Params | Best epoch | Threshold (val) | Val F1 | Test F1 | Test IoU | Test precision | Test recall "
        "| Train time |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    print("\n".join(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
