# %%

import sys
sys.path.append('/home/nam_07/projects/AML_work_study/AML_work_study/analysis/lib')

from analysis_functions import (
    assert_paths_exist,
    build_scenario_summary_table,
    write_regime_table,
    collect_seed_pr_curves,
    plot_seed_pr_curves,
    build_pattern_recall_comparison,
    pattern_recall_delta_vs_baseline,
)
from scenarios import build_scenario_map

EVAL_MODE    = 'system'
LOCAL_TABLES = '/home/nam_07/projects/AML_work_study/AML_work_study/analysis/tables'
WRITING_DIR  = '/home/nam_07/projects/AML_work_study/writing/Experimental-Protocol'
TABLES_BASELINES     = f'{WRITING_DIR}/tables/baselines'
TABLES_SENSITIVITY   = f'{WRITING_DIR}/tables/sensitivity'
TABLES_HETEROGENEITY = f'{WRITING_DIR}/tables/heterogeneity'
CSV_BASELINES        = f'{LOCAL_TABLES}/baselines'
CSV_SENSITIVITY      = f'{LOCAL_TABLES}/sensitivity'
CSV_HETEROGENEITY    = f'{LOCAL_TABLES}/heterogeneity'

# %% ========== Scenario maps ==========
# V1 (FedGraphSimple/SplitFed) has system-eval results here (unlike some of the
# older pattern-analysis scripts). B4 (SecureBoost) does not — excluded below.

scenario_map_gnn = build_scenario_map(["S1", "S2", "S3", "S4", "F1", "P2", "V1"], eval_mode=EVAL_MODE)

# Simple tabular baseline (XGBoost), loaded explicitly (include_boost=True; boosters are
# off by default, see INCLUDE_BOOST_DEFAULT in scenarios.py). Pooled and bank-level, each
# with raw features only and with the snapML graph features. B1 (IBM FE) and B4
# (SecureBoost, no system-eval data) are left out.
scenario_map_boosters = build_scenario_map(["B5", "B2", "B6", "B3"], eval_mode=EVAL_MODE, include_boost=True)

scenario_map_all = {**scenario_map_gnn, **scenario_map_boosters}

scenario_map_fedavg_sens = build_scenario_map(
    ["F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10"], eval_mode=EVAL_MODE)
scenario_map_fedprox_mu = build_scenario_map(["P1", "P2", "P3"], eval_mode=EVAL_MODE)
scenario_map_heterogeneity = build_scenario_map(
    ["H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8"], eval_mode=EVAL_MODE)

# %% ========== Orderings ==========

# Layout C — Non-GNN | GNN limits | Federated GNN
order_C = {
    "non_gnn":    ["B2", "B3"],         # XGBoost with graph features: centralized, bank-level
    "gnn_limits": ["S2", "S3", "S4"],   # S1 dropped (Tarik: S2, S3, best horizontal, V1)
    "fed_gnn":    ["F1", "P2", "V1"],
}
order_C_flat = [s for group in order_C.values() for s in group]

# Appendix: XGBoost with vs. without the graph features (raw-only B5/B6 left out of Table 5)
order_boost = {
    "centralized": ["B2", "B5"],
    "bank_level":  ["B3", "B6"],
}
order_boost_flat = [s for group in order_boost.values() for s in group]

fedavg_order  = ["F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10"]
fedprox_order = ["P1", "P2", "P3"]
hetero_order  = ["H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8"]

# %% ========== Check paths ==========

assert_paths_exist(scenario_map_all)
assert_paths_exist(scenario_map_boosters)

# %%
assert_paths_exist(scenario_map_fedavg_sens)
assert_paths_exist(scenario_map_fedprox_mu)
assert_paths_exist(scenario_map_heterogeneity)

# %% ========== Baseline summary table — Layout C (paradigm grouped) ==========

baselines_df, _ = build_scenario_summary_table(
    scenario_map_all,
    out_dir=TABLES_BASELINES, order=order_C_flat, groups=order_C,
    out_name="baselines_grouped_system",
    csv_dir=CSV_BASELINES,
)

# Rows grouped by regime (overwrites the plain .tex above; the CSV keeps the ID/Scenario layout).
# XGBoost rows: raw + snapML graph features (stated in the caption).
# Column headers for the paper. False negatives dropped: Detected + missed is the same
# for every row (all illicit test transactions), so the column only repeats Detected.
headers_C = {"True Pos.": "Detected", "False Pos.": "False alerts", "False Neg.": None}

# Appendix (full): all nine rows.
regimes_C_full = {
    "Centralized": {"B2": "XGBoost", "S2": "GNN"},
    "Bank-level":  {"B3": "XGBoost", "S3": "GNN (batching)", "S4": "GNN (no batching)"},
    "Federated":   {"F1": "Horizontal FL (FedAvg)", "P2": r"Horizontal FL (FedProx, $\mu=0.1$)", "V1": "SplitFed"},
}
write_regime_table(baselines_df, regimes_C_full, f"{TABLES_BASELINES}/baselines_grouped_system_full.tex",
                   show_ids=False, rename=headers_C)

# Main text (Table 5): without bank-level GNN (no batching, S4) and FedAvg (F1).
regimes_C = {
    "Centralized": {"B2": "XGBoost", "S2": "GNN"},
    "Bank-level":  {"B3": "XGBoost", "S3": "GNN"},
    "Federated":   {"P2": r"Horizontal FL (FedProx, $\mu=0.1$)", "V1": "SplitFed"},
}
write_regime_table(baselines_df, regimes_C, f"{TABLES_BASELINES}/baselines_grouped_system.tex",
                   show_ids=False, rename=headers_C)

# %% ========== PR curves: centralized GNN (S2) vs SplitFed (V1) ==========
# Same section as Table 5. Mean curve = per-seed interpolated precision averaged on a
# recall grid; red dot = operating point of the saved threshold (mean over seeds).
FIGS_BASELINES = f"{WRITING_DIR}/figs/baselines"
pr_styles = {
    "S2": {"label": "Centralized GNN", "color": "#257de0", "ls": "-", "marker": "o"},
    "V1": {"label": "SplitFed",        "color": "#f47230", "ls": "-", "marker": "o"},
}
pr_S2_V1 = collect_seed_pr_curves(scenario_map_gnn, list(pr_styles))
PR_OP = dict(op_color="#c62828", op_errorbars=False)   # operating points: plain red dots
plot_seed_pr_curves(pr_S2_V1, pr_styles, layout="overlay", **PR_OP,
                    out_path=f"{FIGS_BASELINES}/pr_curve_S2_V1_overlay_system.pdf")
plot_seed_pr_curves(pr_S2_V1, pr_styles, layout="side", **PR_OP,
                    out_path=f"{FIGS_BASELINES}/pr_curve_S2_V1_side_system.pdf")

# %% ========== Appendix: XGBoost with / without graph features ==========

boosters_df, _ = build_scenario_summary_table(
    scenario_map_boosters,
    out_dir=TABLES_BASELINES, order=order_boost_flat, groups=order_boost,
    out_name="boosters_gfp_system",
    csv_dir=CSV_BASELINES,
)

# %% ========== Sensitivity tables ==========

fedavg_df, _ = build_scenario_summary_table(
    scenario_map_fedavg_sens,
    out_dir=TABLES_SENSITIVITY, order=fedavg_order,
    out_name="fedavg_sensitivity_system",
    csv_dir=CSV_SENSITIVITY,
)

fedprox_df, _ = build_scenario_summary_table(
    {"F1": scenario_map_gnn["F1"], **scenario_map_fedprox_mu},
    out_dir=TABLES_SENSITIVITY, order=["F1"] + fedprox_order,
    out_name="fedprox_system",
    csv_dir=CSV_SENSITIVITY,
)

# %% ========== Heterogeneity table ==========

hetero_df, _ = build_scenario_summary_table(
    {"F1": scenario_map_gnn["F1"], **scenario_map_heterogeneity},
    out_dir=TABLES_HETEROGENEITY, order=["F1"] + hetero_order,
    out_name="heterogeneity_system",
    csv_dir=CSV_HETEROGENEITY,
)

# %%
