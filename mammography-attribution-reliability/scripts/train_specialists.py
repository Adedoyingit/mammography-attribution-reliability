"""Train the finding-type specialists: four CNN backbones x two finding types x three seeds.

Example
-------
    python scripts/train_specialists.py --data data/cbis --out runs/specialists
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing the package

import argparse  # noqa: E402
import json  # noqa: E402

from mammo_attribution.config import BACKBONES, FINDING_TYPES, TrainConfig  # noqa: E402
from mammo_attribution.data import load_splits  # noqa: E402
from mammo_attribution.models import SingleBackbone  # noqa: E402
from mammo_attribution.reproducibility import environment  # noqa: E402
from mammo_attribution.training import run_jobs  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="folder with train/val/test_df.csv and cbis_rois/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    args = ap.parse_args()

    cfg = TrainConfig()
    train_df, val_df, test_df = load_splits(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "environment.json").write_text(json.dumps(environment(), indent=2))
    jobs = []
    for f in FINDING_TYPES:
        tr, va = (d[d.category == f].reset_index(drop=True) for d in (train_df, val_df))
        jobs += [dict(key=f"S_{f}_{b}", backbone=b, seed=s, train_df=tr, val_df=va)
                 for b in BACKBONES for s in (args.seeds or cfg.seeds)]
    run_jobs(jobs, lambda job: SingleBackbone(job["backbone"]), val_df, test_df, args.out, cfg)


if __name__ == "__main__":
    main()
