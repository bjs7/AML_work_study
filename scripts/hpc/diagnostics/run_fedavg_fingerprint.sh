#!/bin/bash
# =============================================================================
# FedAvg (F1) fingerprint on the full system data: March code (784585b) vs current code.
# Two short GPU jobs (setup ~20 min + checks), no training, nothing saved to the results.
# Each writes $VSC_DATA/AML_work_study/diagnostics/fingerprint_{march,current}.json with:
#   parties + per-party data hashes, initial weights, RNG states, the bank sample of the
#   first 100 rounds, the first batch, and a GPU determinism test (one bank trained twice
#   from an identical state and seed; and again in torch deterministic mode).
#
# Compare afterwards (on the HPC or locally after copying the two JSON files):
#   python scripts/hpc/diagnostics/compare_fingerprints.py \
#       $VSC_DATA/AML_work_study/diagnostics/fingerprint_march.json \
#       $VSC_DATA/AML_work_study/diagnostics/fingerprint_current.json
#
# Usage (from anywhere):  bash scripts/hpc/diagnostics/run_fedavg_fingerprint.sh
# =============================================================================

COMMIT="784585b"
CLUSTER="wice"; ACCOUNT="lp_aml_work_study"
PARTITION=gpu_a100; CPUS=18; MEM=122G; TIME=03:00:00

REPO="$VSC_DATA/AML_work_study/AML_work_study"
WT="$VSC_DATA/AML_work_study/AML_work_study_march_${COMMIT}"
OUT_DIR="$VSC_DATA/AML_work_study/diagnostics"
SCRIPT="$REPO/scripts/hpc/diagnostics/fedavg_fingerprint.py"
F1_DIR="$VSC_DATA/AML_work_study/experiments/small_HI/split_0.6_0.2/system/FedAvg/proportional_C0.1_E5/GINe__emlps/batching__ibm_hp"

# Same flags as F1 (run_extra_seeds_system.sh)
FLAGS="--fl_algo FedAvg --model GINe --size small --ir HI --testing_seeds 1 --ibm_hp --emlps --max_workers 1 --eval_mode system --batching --num_local_epochs 5 --client_fraction 0.1"

if [[ ! -d "$WT" ]]; then
    echo "Creating worktree of $COMMIT at $WT"
    git -C "$REPO" worktree add --detach "$WT" "$COMMIT" || { echo "worktree failed"; exit 1; }
fi
mkdir -p "$OUT_DIR/logs"

CONDA_SETUP="export PATH=\$PATH:/data/leuven/362/vsc36278/miniconda3/bin
source /data/leuven/362/vsc36278/miniconda3/etc/profile.d/conda.sh
conda activate multignn_hpc
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUBLAS_WORKSPACE_CONFIG=:4096:8"   # needed for torch deterministic mode on CUDA

submit() {   # $1 = label, $2 = repo, $3 = extra flags, $4 = cleanup command
    local label=$1 repo=$2 extra=$3 cleanup=$4
    sbatch -M "$CLUSTER" --account="$ACCOUNT" --job-name="aml_F1_fingerprint_${label}" \
        --output="$OUT_DIR/logs/fingerprint_${label}_%j.log" --error="$OUT_DIR/logs/fingerprint_${label}_%j.err" \
        --partition="$PARTITION" --nodes=1 --ntasks=1 --time="$TIME" --mem="$MEM" \
        --cpus-per-task="$CPUS" --gpus-per-node=1 \
        --wrap "$CONDA_SETUP
echo 'F1 fingerprint ($label) — code:' \$(git -C $repo rev-parse --short HEAD) '($repo)'
cd $OUT_DIR
DIAG_REPO=$repo DIAG_OUT=$OUT_DIR/fingerprint_${label}.json python $SCRIPT $FLAGS $extra
$cleanup
echo Finished"
}

# March code: saves nothing before training, so no cleanup needed.
submit march "$WT" "" ""
# Current code: creates its run folder when training starts -> fixed non-timestamp name, removed if empty.
submit current "$REPO" "--run_id diag_fingerprint" "rmdir $F1_DIR/diag_fingerprint 2>/dev/null"

echo ""
echo "Submitted 2 fingerprint jobs. Output: $OUT_DIR/fingerprint_{march,current}.json  (logs in $OUT_DIR/logs)"
