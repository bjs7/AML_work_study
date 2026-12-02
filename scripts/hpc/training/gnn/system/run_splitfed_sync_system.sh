#!/bin/bash
# =============================================================================
# SplitFed with periodic weight synchronisation (system, lazy_link_neighbor):
# each bank trains its own GNN copy with its own Adam state, and the manager
# FedAvg-syncs the copies every k batches and at each epoch end (--sync_every k).
# k = 1 is this mode's baseline (synced every batch, but per-bank Adam).
#
# Same flags as V1 (run_vertical_simple_system.sh) apart from --sync_every.
# One job per seed into a shared run directory; results under
#   system/SplitFed/sync<k>/GINe__emlps/batching__ibm_hp/<RUN_ID>/
#
# Per-bank GNN passes replace the single batched call during training, so a seed
# takes longer than two-view SplitFed (~7 h); check the first epochs' timestamps.
# Per-bank copies + Adam state for ~30,500 banks use ~24 GB of GPU memory.
# =============================================================================
# Usage:
#   bash scripts/hpc/training/gnn/system/run_splitfed_sync_system.sh <k>
#       → new run, seeds 1-4
#   bash scripts/hpc/training/gnn/system/run_splitfed_sync_system.sh <k> <RUN_ID> <FIRST_SEED> <LAST_SEED>
#       → add seeds to an existing run
# =============================================================================

K="$1"
if ! [[ "$K" =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: $0 <k> [<RUN_ID> <FIRST_SEED> <LAST_SEED>]"
    exit 1
fi
if [[ $# -eq 4 ]]; then
    RUN_ID="$2"; FIRST_SEED="$3"; LAST_SEED="$4"
elif [[ $# -eq 1 ]]; then
    RUN_ID=$(date +%Y%m%d_%H%M%S); FIRST_SEED=1; LAST_SEED=4
else
    echo "Usage: $0 <k> [<RUN_ID> <FIRST_SEED> <LAST_SEED>]"
    exit 1
fi

CLUSTER="wice"
ACCOUNT="lp_aml_work_study"
PARTITION="gpu_h100"
CPUS="16"
MEM="182G"
GPUS="1"
TIME="36:00:00"

PYTHON_CMD="python $VSC_DATA/AML_work_study/AML_work_study/main.py"

CONDA_SETUP="export PATH=\$PATH:/data/leuven/362/vsc36278/miniconda3/bin
source /data/leuven/362/vsc36278/miniconda3/etc/profile.d/conda.sh
conda activate multignn_hpc
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"

BASE_FLAGS="--fl_algo SplitFed --model GINe --size small --ir HI \
--batching --ibm_hp --emlps --eval_mode system \
--max_workers $CPUS --testing_seeds 1 --batching_mode lazy_link_neighbor --num_rounds 20 \
--sync_every $K"

mkdir -p logs

for SEED in $(seq "$FIRST_SEED" "$LAST_SEED"); do
    JOB_NAME="aml_sf_sync${K}_sys_s${SEED}"
    echo "Submitting: $JOB_NAME (seed $SEED, run_id=$RUN_ID)"
    sbatch \
        -M "$CLUSTER" \
        --account="$ACCOUNT" \
        --job-name="$JOB_NAME" \
        --output="logs/${JOB_NAME}_%j.log" \
        --error="logs/${JOB_NAME}_%j.err" \
        --partition="$PARTITION" \
        --nodes=1 --ntasks=1 \
        --time="$TIME" --mem="$MEM" \
        --cpus-per-task="$CPUS" --gpus-per-node="$GPUS" \
        --mail-type=END,FAIL \
        --mail-user=bjoern.strandgaard@kuleuven.be \
        --wrap "$CONDA_SETUP
echo '======================================================================'
echo 'SplitFed sync_every=$K system — seed $SEED (run_id=$RUN_ID)'
echo '======================================================================'
$PYTHON_CMD $BASE_FLAGS --first_seed $SEED --run_id $RUN_ID
echo '======================================================================'
echo 'Finished'
echo '======================================================================'
"
    sleep 1
done

echo ""
echo "Submitted sync_every=$K seeds $FIRST_SEED-$LAST_SEED (run_id=$RUN_ID)."
echo "Results: $VSC_DATA/AML_work_study/experiments/small_HI/split_0.6_0.2/system/SplitFed/sync$K/GINe__emlps/batching__ibm_hp/$RUN_ID/"
echo "To add seeds later: bash $0 $K $RUN_ID <FIRST_SEED> <LAST_SEED>"
