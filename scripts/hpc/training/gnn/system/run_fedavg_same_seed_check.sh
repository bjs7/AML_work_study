#!/bin/bash
# =============================================================================
# FedAvg (F1) same-seed check: seed 1, run twice on the current code and twice on the March
# code (784585b), with identical flags. If two runs of the same code + seed differ, the
# variation is run-to-run (GPU) nondeterminism, not the code.
#
# Existing seed-1 results to compare with:
#   original March run 29.80 | March code rerun 20.32 | current code 15.26
#
# Output folders (next to the original F1 run; non-timestamp names, ignored by the loader):
#   .../FedAvg/proportional_C0.1_E5/GINe__emlps/batching__ibm_hp/same_seed_current_{a,b}/
#   .../FedAvg/proportional_C0.1_E5/GINe__emlps/batching__ibm_hp/same_seed_march_{a,b}/
# The March code can only save to a timestamp folder; each March job renames the folder it
# reports in its own log ("Results saved successfully to: ..."), so parallel jobs never mix.
#
# Usage:  bash scripts/hpc/training/gnn/system/run_fedavg_same_seed_check.sh [SEED]   (default 1)
#         4 jobs, ~5-6 h each on A100.
# =============================================================================

SEED="${1:-1}"
COMMIT="784585b"
CLUSTER="wice"; ACCOUNT="lp_aml_work_study"
PARTITION=gpu_a100; CPUS=18; MEM=122G; TIME=20:00:00

REPO="$VSC_DATA/AML_work_study/AML_work_study"
WT="$VSC_DATA/AML_work_study/AML_work_study_march_${COMMIT}"
F1_DIR="$VSC_DATA/AML_work_study/experiments/small_HI/split_0.6_0.2/system/FedAvg/proportional_C0.1_E5/GINe__emlps/batching__ibm_hp"

BASE="--fl_algo FedAvg --model GINe --size small --ir HI --ibm_hp --emlps --max_workers 1 --eval_mode system --batching --num_local_epochs 5 --client_fraction 0.1"

if [[ ! -d "$WT" ]]; then
    echo "Creating worktree of $COMMIT at $WT"
    git -C "$REPO" worktree add --detach "$WT" "$COMMIT" || { echo "worktree failed"; exit 1; }
fi
if [[ "$SEED" != "1" ]]; then
    echo "Note: the March code always starts at seed 1 (no --first_seed); March jobs run seeds 1..$SEED and keep all."
fi

CONDA_SETUP="export PATH=\$PATH:/data/leuven/362/vsc36278/miniconda3/bin
source /data/leuven/362/vsc36278/miniconda3/etc/profile.d/conda.sh
conda activate multignn_hpc
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"

mkdir -p logs

job() {   # $1 = job name, $2 = commands
    sbatch -M "$CLUSTER" --account="$ACCOUNT" --job-name="$1" \
        --output="logs/${1}_%j.log" --error="logs/${1}_%j.err" \
        --partition="$PARTITION" --nodes=1 --ntasks=1 --time="$TIME" --mem="$MEM" \
        --cpus-per-task="$CPUS" --gpus-per-node=1 \
        --mail-type=END,FAIL --mail-user=bjoern.strandgaard@kuleuven.be \
        --wrap "$CONDA_SETUP
$2
echo Finished"
    sleep 1
}

for RUN in a b; do
    # Current code: --first_seed + a fixed run_id
    job "aml_F1_same_seed_current_${RUN}" "
echo 'F1 same-seed check — CURRENT code' \$(git -C $REPO rev-parse --short HEAD) '— seed $SEED, run $RUN'
python $REPO/main.py $BASE --testing_seeds 1 --first_seed $SEED --run_id same_seed_current_${RUN}"

    # March code: seeds 1..SEED, then rename its own timestamp folder
    job "aml_F1_same_seed_march_${RUN}" "
echo 'F1 same-seed check — MARCH code' \$(git -C $WT rev-parse --short HEAD) '— seed(s) 1..$SEED, run $RUN'
TMP=\$(mktemp)
cd $WT && python $WT/main.py $BASE --testing_seeds $SEED | tee \$TMP
SAVED=\$(grep -o 'Results saved successfully to: .*' \$TMP | tail -1 | sed 's/.*to: //')
if [[ -n \"\$SAVED\" && -d \"\$SAVED\" ]]; then
    echo \"Renaming \$SAVED -> $F1_DIR/same_seed_march_${RUN}\"
    mv \"\$SAVED\" $F1_DIR/same_seed_march_${RUN}
else
    echo 'WARNING: save folder not found in the log — check $F1_DIR for a new timestamp folder and rename it by hand'
fi
rm -f \$TMP"
done

echo ""
echo "Submitted 4 jobs (current a/b, March a/b), seed $SEED. Results: $F1_DIR/same_seed_{current,march}_{a,b}/"
