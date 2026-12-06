#!/bin/bash
# =============================================================================
# FedAvg (F1) system run on the MARCH code (commit 784585b, last commit before the
# original F1 run of 2026-03-06/07), to compare with the original F1 seeds and with
# run_fedavg_repro_check.sh (same flags, current code).
#
# The March code is checked out as a git worktree next to the main repo:
#   $VSC_DATA/AML_work_study/AML_work_study_march_784585b
# and run with the same conda env (multignn_hpc) and the same data/bank-list files.
#
# The March code has no --run_id / --first_seed:
#   - seeds are seed_index + 1, so --testing_seeds N runs seeds 1..N one after another
#   - results are saved in a new timestamp folder (YYYYMMDD_HHMMSS) in the F1 experiment
#     folder. load_experiment would pick that up as the "latest" F1 run, so after the run
#     the job renames it to repro_check_march_code (ignored by the loader).
#
# Usage (from the main repo on the HPC):
#   bash scripts/hpc/training/gnn/system/run_fedavg_march_code_check.sh      # seed 1  (~5-6 h)
#   bash scripts/hpc/training/gnn/system/run_fedavg_march_code_check.sh 2    # seeds 1-2 (~11 h)
# =============================================================================

N_SEEDS="${1:-1}"
COMMIT="784585b"

CLUSTER="wice"
ACCOUNT="lp_aml_work_study"
PARTITION=gpu_a100; CPUS=18; MEM=122G; TIME=20:00:00

REPO="$VSC_DATA/AML_work_study/AML_work_study"
WT="$VSC_DATA/AML_work_study/AML_work_study_march_${COMMIT}"
EXP_ROOT="$VSC_DATA/AML_work_study/experiments"
NEW_NAME="repro_check_march_code"

# Same flags as F1 in run_extra_seeds_system.sh (minus --first_seed/--run_id)
FLAGS="--fl_algo FedAvg --model GINe --size small --ir HI --testing_seeds $N_SEEDS --ibm_hp --emlps --max_workers 1 --eval_mode system --batching --num_local_epochs 5 --client_fraction 0.1"

# --- March worktree (created once, on the login node) ---
if [[ ! -d "$WT" ]]; then
    echo "Creating worktree of $COMMIT at $WT"
    git -C "$REPO" worktree add --detach "$WT" "$COMMIT" || { echo "worktree failed"; exit 1; }
fi
echo "Worktree at: $(git -C "$WT" rev-parse --short HEAD)  ($WT)"

CONDA_SETUP="export PATH=\$PATH:/data/leuven/362/vsc36278/miniconda3/bin
source /data/leuven/362/vsc36278/miniconda3/etc/profile.d/conda.sh
conda activate multignn_hpc
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"

mkdir -p logs
JOB_NAME="aml_F1_march_code_n${N_SEEDS}"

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
echo 'F1 (FedAvg) system on MARCH code — commit' \$(git -C $WT rev-parse --short HEAD) '— seeds 1..$N_SEEDS'
echo '======================================================================'
START=\$(date +%Y%m%d_%H%M%S)
cd $WT && python $WT/main.py $FLAGS
# Move the timestamp folder(s) this run created out of the loader's way: only run folders
# whose name (= save time) is later than this job's start, so existing runs are never touched.
find $EXP_ROOT -type d -path '*FedAvg/proportional_C0.1_E5/*' \
     -regextype posix-extended -regex '.*/[0-9]{8}_[0-9]{6}' | while read d; do
    [[ \$(basename \$d) > \$START ]] || continue
    dest=\$(dirname \$d)/$NEW_NAME
    [[ -e \$dest ]] && dest=\${dest}_\$(basename \$d)
    echo \"Renaming \$d -> \$dest\"
    mv \$d \$dest
done
echo '======================================================================'
echo 'Finished'
echo '======================================================================'
"

echo ""
echo "Submitted $JOB_NAME (March code $COMMIT, seeds 1..$N_SEEDS)"
echo "Results: .../FedAvg/proportional_C0.1_E5/GINe__emlps/batching__ibm_hp/$NEW_NAME/"
echo "Remove the worktree afterwards with: git -C $REPO worktree remove $WT"
