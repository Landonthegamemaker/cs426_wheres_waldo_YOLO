#!/bin/bash
# =============================================================================
# Slurm launcher for the Where's Waldo YOLO11 experiments (Runs A, B, C x seeds 0, 1, 2)
#
# Submit all 9 jobs as an array (one GPU + 24 CPUs each):
#     mkdir -p logs && sbatch run_waldo.sh
# Submit a subset, e.g. only Run B (indices 3-5):
#     mkdir -p logs && sbatch --array=3-5 run_waldo.sh
# Run one job by hand (inside an interactive allocation):
#     ./run_waldo.sh A 0
#
# Array index -> run/seed:  0:A/0  1:A/1  2:A/2  3:B/0  4:B/1  5:B/2  6:C/0  7:C/1  8:C/2
#
# TODO (cluster specific, fill in once): partition, account, module/conda lines.
# =============================================================================
#SBATCH --job-name=waldo_yolo
#SBATCH --array=0-8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=04:00:00
##SBATCH --partition=<PARTITION>
##SBATCH --account=<ACCOUNT>
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail

# ---- paths (override with environment variables if needed) -------------------
REPO_DIR="${REPO_DIR:-$HOME/waldo-yolo}"                 # the shared GitHub repo
export DATA_ROOT="${DATA_ROOT:-$HOME/data/waldo}"        # contains images/ and labels/
export OUT_DIR="${OUT_DIR:-$REPO_DIR/runs/waldo}"
export WEIGHTS_DIR="${WEIGHTS_DIR:-$REPO_DIR/weights}"   # holds yolo11n.pt (see README note)

# ---- environment (edit for BOSE) ---------------------------------------------
# module load cuda
# module load anaconda
# source activate waldo           # env with: pip install ultralytics
export OMP_NUM_THREADS=4
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-$REPO_DIR/.ultralytics}"

# ---- map array index (or CLI args) to run + seed -----------------------------
RUNS=(A B C)
SEEDS=(0 1 2)
if [[ $# -ge 2 ]]; then
    RUN="$1"; SEED="$2"
elif [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    IDX="$SLURM_ARRAY_TASK_ID"
    RUN="${RUNS[$((IDX / 3))]}"
    SEED="${SEEDS[$((IDX % 3))]}"
else
    echo "Usage: sbatch run_waldo.sh   or   ./run_waldo.sh <A|B|C> <0|1|2>" >&2
    exit 1
fi

echo "Host: $(hostname)  Date: $(date)  Run: $RUN  Seed: $SEED"
echo "DATA_ROOT=$DATA_ROOT  OUT_DIR=$OUT_DIR  WEIGHTS_DIR=$WEIGHTS_DIR"
nvidia-smi || echo "nvidia-smi not available"

cd "$REPO_DIR"
mkdir -p logs "$OUT_DIR"

python train_waldo.py \
    --run "$RUN" \
    --seed "$SEED" \
    --data-root "$DATA_ROOT" \
    --out-dir "$OUT_DIR" \
    --weights-dir "$WEIGHTS_DIR" \
    --workers "${SLURM_CPUS_PER_TASK:-24}" \
    --device 0

echo "Finished run $RUN seed $SEED at $(date)"
