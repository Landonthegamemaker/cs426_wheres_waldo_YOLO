#!/usr/bin/env python3
"""
Shared training code for the Where's Waldo YOLO11 experiments (CS 426).

Runs (all use yolo11n, identical hyperparameters; only initialization / freezing differs):
  A  scratch      yolo11n.yaml, random init, everything trainable
  B  fine-tune    yolo11n.pt (COCO pretrained), everything trainable
  C  frozen       yolo11n.pt (COCO pretrained), first 10 layers (backbone) frozen

Usage (one run):
  python train_waldo.py --run A --seed 0 --data-root /path/to/waldo_data

Aggregate finished runs:
  python train_waldo.py --aggregate --out-dir runs/waldo

The test split is NOT evaluated unless --eval-test is passed. Use it once, at the very end.
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

# ----------------------------------------------------------------------------------------
# Experiment definition. Edit here (and only here) so every group member runs the same thing.
# ----------------------------------------------------------------------------------------
RUNS = {
    "A": dict(desc="scratch", weights="yolo11n.yaml", pretrained=False, freeze=None),
    "B": dict(desc="finetune", weights="yolo11n.pt", pretrained=True, freeze=None),
    "C": dict(desc="frozen_backbone", weights="yolo11n.pt", pretrained=True, freeze=10),
}

SHARED = dict(
    imgsz=640,
    epochs=200,
    patience=40,        # early stopping on val fitness
    batch=16,
    optimizer="AdamW",  # pinned so it cannot differ between runs
    lr0=0.001,
    deterministic=True,
    amp=True,
    cache=True,         # dataset is tiny, keep it in RAM
    plots=True,
    # light augmentation, same for every run
    fliplr=0.5,
    hsv_h=0.015,
    degrees=5.0,
)

SEEDS = [0, 1, 2]


def write_data_yaml(data_root: Path, out_path: Path) -> Path:
    """Create a data.yaml with absolute paths for this machine."""
    data_root = data_root.resolve()
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            p = data_root / kind / split
            if not p.is_dir():
                raise FileNotFoundError(f"Expected folder not found: {p}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        f"path: {data_root}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: waldo\n"
    )
    return out_path


def resolve_weights(weights: str, weights_dir: Path) -> str:
    """Use a local .pt if present (compute nodes often have no internet)."""
    if weights.endswith(".pt"):
        local = weights_dir / weights
        if local.exists():
            return str(local)
        print(f"[warn] {local} not found; Ultralytics will try to download {weights} "
              "(fails on nodes without internet).")
    return weights


def read_results_csv(path: Path):
    """Return (epochs_run, best_epoch) from Ultralytics' results.csv."""
    if not path.exists():
        return None, None
    with open(path, newline="") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    if not rows:
        return None, None
    key = "metrics/mAP50-95(B)"
    best = max(range(len(rows)), key=lambda i: float(rows[i].get(key, 0) or 0))
    return len(rows), int(rows[best].get("epoch", best + 1))


def train_one(run, seed, data_root, out_dir="runs/waldo", weights_dir="weights",
              workers=8, device=0, eval_test=False, exist_ok=False, overrides=None):
    from ultralytics import YOLO  # imported here so --aggregate works without ultralytics

    cfg = RUNS[run]
    params = {**SHARED, **(overrides or {})}
    out_dir = Path(out_dir)
    name = f"{run}_{cfg['desc']}_seed{seed}"
    run_dir = out_dir / name

    data_yaml = write_data_yaml(Path(data_root), out_dir / "data.yaml")
    model = YOLO(resolve_weights(cfg["weights"], Path(weights_dir)))

    train_kwargs = dict(
        data=str(data_yaml),
        seed=seed,
        workers=workers,
        device=device,
        project=str(out_dir.resolve()),
        name=name,
        exist_ok=exist_ok,
        pretrained=cfg["pretrained"],
        **params,
    )
    if cfg["freeze"] is not None:
        train_kwargs["freeze"] = cfg["freeze"]

    t0 = time.time()
    model.train(**train_kwargs)
    train_minutes = (time.time() - t0) / 60

    best = run_dir / "weights" / "best.pt"
    best_model = YOLO(str(best))
    eval_kwargs = dict(data=str(data_yaml), imgsz=params["imgsz"], batch=params["batch"],
                       workers=workers, device=device, plots=False)

    summary = dict(run=run, desc=cfg["desc"], seed=seed, weights=cfg["weights"],
                   freeze=cfg["freeze"], train_minutes=round(train_minutes, 2),
                   **{f"hp_{k}": v for k, v in params.items()})
    epochs_run, best_epoch = read_results_csv(run_dir / "results.csv")
    summary.update(epochs_run=epochs_run, best_epoch=best_epoch)

    splits = ["val"] + (["test"] if eval_test else [])
    for split in splits:
        m = best_model.val(split=split, **eval_kwargs).box
        summary.update({
            f"{split}_precision": float(m.mp),
            f"{split}_recall": float(m.mr),
            f"{split}_map50": float(m.map50),
            f"{split}_map50_95": float(m.map),
        })

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def aggregate(out_dir="runs/waldo"):
    """Mean and std over seeds for each run (reads every summary.json)."""
    import statistics as st

    rows = [json.loads(p.read_text()) for p in sorted(Path(out_dir).glob("*/summary.json"))]
    if not rows:
        print(f"No summary.json files found under {out_dir}")
        return []
    metrics = [k for k in rows[0] if k.endswith(("_map50", "_map50_95", "_precision", "_recall"))]
    table = []
    for run in sorted({r["run"] for r in rows}):
        rs = [r for r in rows if r["run"] == run]
        row = dict(run=run, desc=rs[0]["desc"], n_seeds=len(rs))
        for k in metrics:
            vals = [r[k] for r in rs if k in r]
            row[k] = f"{st.mean(vals):.3f} +/- {st.stdev(vals) if len(vals) > 1 else 0:.3f}"
        table.append(row)
    cols = list(table[0].keys())
    print(" | ".join(cols))
    for row in table:
        print(" | ".join(str(row[c]) for c in cols))
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", choices=sorted(RUNS))
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT"),
                    help="folder containing images/{train,val,test} and labels/{train,val,test}")
    ap.add_argument("--out-dir", default=os.environ.get("OUT_DIR", "runs/waldo"))
    ap.add_argument("--weights-dir", default=os.environ.get("WEIGHTS_DIR", "weights"))
    ap.add_argument("--workers", type=int,
                    default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--device", default="0")
    ap.add_argument("--eval-test", action="store_true", help="also evaluate on test (final run only)")
    ap.add_argument("--exist-ok", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()

    if args.aggregate:
        aggregate(args.out_dir)
        return
    if args.run is None or args.seed is None or args.data_root is None:
        ap.error("--run, --seed and --data-root are required (or set DATA_ROOT)")

    device = int(args.device) if args.device.isdigit() else args.device
    train_one(args.run, args.seed, args.data_root, args.out_dir, args.weights_dir,
              args.workers, device, args.eval_test, args.exist_ok)


if __name__ == "__main__":
    main()
