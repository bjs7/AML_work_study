#!/bin/bash
# =============================================================================
# Reproducibility check for the FedAvg baseline (F1), system evaluation.
#
# F1 seeds 1-4 (run 2026-03-07) reach F1 18-30 %, seeds 5-8 (run 2026-12-03/04 on the
# current code) only 2-7 %. This reruns seeds 1 and 2 with the current code and the
# exact F1 flags (same as run_extra_seeds_system.sh). If they land near the March
# values (seed 1: 29.80, seed 2: 28.21), the code is not the cause; if they land near
# 2-7 %, something in the FedAvg path changed since March.
#
# Output goes to a separate run folder next to the original run:
#   .../system/FedAvg/proportional_C0.1_E5/GINe__emlps/batching__ibm_hp/repro_check_current_code/
# The name is deliberately not a timestamp, so load_experiment (which picks the latest
# YYYYMMDD_HHMMSS folder) and the results tables keep using 20260307_050838.
#
# Usage:
#   bash scripts/hpc/training/gnn/system/run_fedavg_repro_check.sh          # seeds 1 and 2
#   bash scripts/hpc/training/gnn/system/run_fedavg_repro_check.sh 1 4      # seeds 1-4
# =============================================================================

FIRST_SEED="${1:-1}"
LAST_SEED="${2:-2}"

CLUSTER="wice"
ACCOUNT="lp_aml_work_study"
RUN_ID="repro_check_current_code"

# Same as F1 in run_extra_seeds_system.sh
FLAGS="--model GINe --size small --ir HI --testing_seeds 1 --ibm_hp --emlps --max_workers 1 --eval_mode system --batching --num_local_epochs 5 --client_fraction 0.1"
PARTITION=gpu_a100; CPUS=18; MEM=122G; TIME=20:00:00

PYTHON_CMD="python $VSC_DATA/AML_work_study/AML_work_study/main.py"
CONDA_SETUP="export PATH=\$PATH:/data/leuven/362/vsc36278/miniconda3/bin
source /data/leuven/362/vsc36278/miniconda3/etc/profile.d/conda.sh
conda activate multignn_hpc
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"

mkdir -p logs

for SEED in $(seq "$FIRST_SEED" "$LAST_SEED"); do
    JOB_NAME="aml_F1_repro_s${SEED}"
    echo "Submitting: $JOB_NAME (FedAvg, seed $SEED, run_id=$RUN_ID)"
    sbatch \
        -M "$CLUSTER" \
        --account="$ACCOUNT" \
        --job-name="$JOB_NAME" \
        --output="logs/${JOB_NAME}_%j.log" \
        --error="logs/${JOB_NAME}_%j.err" \
        --partition="$PARTITION" \
        --nodes=1 --ntasks=1 \
        --time="$TIME" --mem="$MEM" \
        --cpus-per-task="$CPUS" --gpus-per-node=1 \
        --mail-type=END,FAIL \
        --mail-user=bjoern.strandgaard@kuleuven.be \
        --wrap "$CONDA_SETUP
echo '======================================================================'
echo 'F1 (FedAvg) system reproducibility check — seed $SEED (run_id=$RUN_ID)'
echo 'git commit:' \$(git -C $VSC_DATA/AML_work_study/AML_work_study rev-parse --short HEAD)
echo '======================================================================'
$PYTHON_CMD --fl_algo FedAvg $FLAGS --first_seed $SEED --run_id $RUN_ID
echo '======================================================================'
echo 'Finished'
echo '======================================================================'
"
    sleep 1
done

echo ""
echo "Submitted FedAvg reproducibility check, seeds $FIRST_SEED-$LAST_SEED (run_id=$RUN_ID)"
