#!/bin/bash
# =============================================================================
# Submit RestrictedMerge (comparable, lazy_link_neighbor) — single seed.
#
# RestrictedMerge experiment: same per-party restricted subgraphs as SplitFed.
# For each bank pair, their union is one graph: one node per account and one copy
# per transaction (the sending bank's copy). A single GNN runs on it with a standard
# mlp head (not mlp_vert concatenation). Results go to RestrictedMerge/union/...
#
# Goal: isolate whether the SplitFed vs full_info performance gap is due to
# restricted information or the two-view concatenation architecture.
#
# Comparable with SplitFed run (run_vertical_simple_comparable.sh):
#   --fl_algo SplitFed, lazy_link_neighbor, 50 rounds, wice gpu_a100
#
# This run uses the same cluster/flags — results are directly comparable.
# =============================================================================
# Usage:
#   bash scripts/hpc/training/gnn/comparable/run_restricted_merge_comparable.sh
# =============================================================================

CLUSTER="wice"
ACCOUNT="lp_aml_work_study"
PARTITION="gpu_a100"
CPUS="16"
MEM="88G"
GPUS="1"
# Capped for an overnight timing probe: read epoch durations from the
# timestamps on the per-epoch "Vali F1" lines in the log, then decide on a full run.
TIME="12:00:00"

PYTHON_CMD="python $VSC_DATA/AML_work_study/AML_work_study/main.py"

CONDA_SETUP="export PATH=\$PATH:/data/leuven/362/vsc36278/miniconda3/bin
source /data/leuven/362/vsc36278/miniconda3/etc/profile.d/conda.sh
conda activate multignn_hpc
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"

BASE_FLAGS="--fl_algo RestrictedMerge --model GINe --size small --ir HI \
--batching --ibm_hp --emlps --eval_mode comparable \
--max_workers $CPUS --testing_seeds 1 --batching_mode lazy_link_neighbor --num_rounds 50"

RUN_ID=$(date +%Y%m%d_%H%M%S)

mkdir -p logs

JOB_NAME="aml_restrmerge_lazy_s1"
echo "Submitting: $JOB_NAME (seed 1, run_id=$RUN_ID)"
sbatch \
    -M "$CLUSTER" \
    --account="$ACCOUNT" \
    --job-name="$JOB_NAME" \
    --output="logs/${JOB_NAME}_%j.log" \
    --error="logs/${JOB_NAME}_%j.err" \
    --partition="$PARTITION" \
    --nodes=1 \
    --ntasks=1 \
    --time="$TIME" \
    --mem="$MEM" \
    --cpus-per-task="$CPUS" \
    --gpus-per-node="$GPUS" \
    --mail-type=END,FAIL \
    --mail-user=bjoern.strandgaard@kuleuven.be \
    --wrap "$CONDA_SETUP
echo '======================================================================'
echo 'Job started at: \$(date)'
echo 'Job ID: \$SLURM_JOB_ID  Node: \$SLURM_NODELIST'
echo 'RestrictedMerge comparable — seed 1 (run_id=$RUN_ID)'
echo '======================================================================'
$PYTHON_CMD $BASE_FLAGS --first_seed 1 --run_id $RUN_ID
echo '======================================================================'
echo 'Job finished at: \$(date)'
echo '======================================================================'
"

echo ""
echo "Submitted $JOB_NAME (run_id=$RUN_ID)."
echo "This run should be compared with SplitFed comparable results."
