#!/bin/bash
# =============================================================================
# Download the recent system-evaluation runs from the HPC into the local
# experiments folder (same layout as on the HPC):
#
#   S2  full_info GNN          full_info/GINe__emlps/batching__ibm_hp/20260306_171841
#   S3  individual, batching   individual/GINe__emlps/batching__ibm_hp/20260306_204247
#   S4  individual, full batch individual/GINe__emlps/ibm_hp/20260306_185326
#   F1  FedAvg                 FedAvg/proportional_C0.1_E5/GINe__emlps/batching__ibm_hp/20260307_050838
#   F1 reproducibility check   FedAvg/.../batching__ibm_hp/repro_check_current_code (run_fedavg_repro_check.sh)
#                              FedAvg/.../batching__ibm_hp/repro_check_march_code   (run_fedavg_march_code_check.sh)
#                              FedAvg/.../batching__ibm_hp/same_seed_{current,march}_{a,b} (run_fedavg_same_seed_check.sh)
#   P2  FedProx mu=0.1        FedProx/proportional_C0.1_E5_mu0.1/GINe__emlps/batching__ibm_hp/20260308_045847
#   V1 SplitFed               FedGraphSimple/GINe__emlps/batching__ibm_hp/20260712_195549
#       (seeds 1-8, plus evaluation/ = view ablation and evaluation_old_coupled_norm/)
#   SplitFed single view       SplitFed/view_sender_only/, SplitFed/view_receiver_only/
#   RestrictedMerge            RestrictedMerge/  (all system runs)
#
# By default everything is copied, including model files (*.pth and the individual
# runs' models_hyperparameters.pkl), so the local copy is complete before anything
# is deleted on the HPC. Existing local files are only updated, never removed.
#
# Usage:
#   bash scripts/download_results/download_recent_system_runs.sh              # full copy
#   bash scripts/download_results/download_recent_system_runs.sh --no-models  # skip model files
#   bash scripts/download_results/download_recent_system_runs.sh --dry-run    # list what would be copied
# =============================================================================

set -euo pipefail

HOST="vsc36278@login.hpc.kuleuven.be"
# Full path ($VSC_DATA): rsync >= 3.2.4 no longer lets the remote shell expand $VSC_DATA.
HPC_BASE="/data/leuven/362/vsc36278/AML_work_study/experiments/small_HI/split_0.6_0.2/system"
LOCAL_BASE="$HOME/projects/AML_work_study/experiments/small_HI/split_0.6_0.2/system"

RSYNC_OPTS=(-avz --progress)
for arg in "$@"; do
    case "$arg" in
        --no-models) RSYNC_OPTS+=(--exclude='*.pth' --exclude='models_hyperparameters.pkl') ;;
        --dry-run)   RSYNC_OPTS+=(--dry-run) ;;
        *) echo "Unknown option: $arg (use --no-models and/or --dry-run)" >&2; exit 1 ;;
    esac
done

RUNS=(
    "full_info/GINe__emlps/batching__ibm_hp/20260306_171841"
    "individual/GINe__emlps/batching__ibm_hp/20260306_204247"
    "individual/GINe__emlps/ibm_hp/20260306_185326"
    "FedAvg/proportional_C0.1_E5/GINe__emlps/batching__ibm_hp/20260307_050838"
    "FedAvg/proportional_C0.1_E5/GINe__emlps/batching__ibm_hp/repro_check_current_code"
    "FedAvg/proportional_C0.1_E5/GINe__emlps/batching__ibm_hp/repro_check_march_code"
    "FedAvg/proportional_C0.1_E5/GINe__emlps/batching__ibm_hp/same_seed_current_a"
    "FedAvg/proportional_C0.1_E5/GINe__emlps/batching__ibm_hp/same_seed_current_b"
    "FedAvg/proportional_C0.1_E5/GINe__emlps/batching__ibm_hp/same_seed_march_a"
    "FedAvg/proportional_C0.1_E5/GINe__emlps/batching__ibm_hp/same_seed_march_b"
    "FedProx/proportional_C0.1_E5_mu0.1/GINe__emlps/batching__ibm_hp/20260308_045847"
    "FedGraphSimple/GINe__emlps/batching__ibm_hp/20260712_195549"
    "SplitFed/view_sender_only"
    "SplitFed/view_receiver_only"
    "RestrictedMerge"
)

for run in "${RUNS[@]}"; do
    echo "======================================================================"
    echo "$run"
    echo "======================================================================"
    mkdir -p "$LOCAL_BASE/$run"
    # Trailing slashes: copy the folder's contents into the matching local folder.
    if ! rsync "${RSYNC_OPTS[@]}" "${HOST}:${HPC_BASE}/${run}/" "$LOCAL_BASE/$run/"; then
        echo "  ⚠ Failed or not found on the HPC: $run"
    fi
    echo ""
done

echo "Done. Local copies under: $LOCAL_BASE"
