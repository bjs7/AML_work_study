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

baselines_df, baselines_per_seed = build_scenario_summary_table(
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

# %% ========== Appendix: significance tests, centralized GNN (S2) vs SplitFed (V1) ==========
# Per-seed values from the Table 5 run above (baselines_per_seed). Welch's t-test (unequal
# variances, sample SD) and a two-sided Mann-Whitney U test as a check that does not assume
# normality. Detected / False alerts are the per-seed TP / FP counts from the labels.
import numpy as np
import pandas as pd
from scipy import stats

SIG_PAIR = ("S2", "V1")
sig_metrics = [  # (column in per-seed df, row label, scale, is_count)
    ("f1",        r"F1 (\%)",        100, False),
    ("pr_auc",    r"PR-AUC (\%)",    100, False),
    ("precision", r"Precision (\%)", 100, False),
    ("recall",    r"Recall (\%)",    100, False),
    ("tp",        "Detected",        1,   True),
    ("fp",        "False alerts",    1,   True),
]

def _fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"

def _fmt_val(x, is_count):
    return f"{x:,.1f}" if is_count else f"{x:.2f}"

seed_a, seed_b = (baselines_per_seed[s] for s in SIG_PAIR)
sig_rows = []
for col, label, scale, is_count in sig_metrics:
    a = seed_a[col].astype(float).to_numpy() * scale
    b = seed_b[col].astype(float).to_numpy() * scale
    t, p_welch = stats.ttest_ind(b, a, equal_var=False)   # b - a, same sign as Difference
    _, p_mwu = stats.mannwhitneyu(a, b, alternative="two-sided")
    sig_rows.append({
        "Metric": label, "n_a": len(a), "n_b": len(b),
        "mean_a": a.mean(), "mean_b": b.mean(), "diff": b.mean() - a.mean(),
        "t": t, "p_welch": p_welch, "p_mwu": p_mwu, "is_count": is_count,
    })
sig_df = pd.DataFrame(sig_rows)
sig_df.drop(columns="is_count").to_csv(f"{CSV_BASELINES}/significance_S2_V1_system.csv", index=False)
print(sig_df.drop(columns="is_count").to_string(index=False))

n_a, n_b = int(sig_df["n_a"].iloc[0]), int(sig_df["n_b"].iloc[0])
lines = [
    "% Auto-generated by results_analysis_system.py (significance tests S2 vs V1) — do not edit by hand.",
    f"% Seeds: centralized GNN n={n_a}, SplitFed n={n_b}. Welch: scipy.stats.ttest_ind(equal_var=False);",
    "% Mann-Whitney: scipy.stats.mannwhitneyu(alternative='two-sided'). Difference = SplitFed - centralized.",
    r"\begin{tabular}{lrrrrrr}",
    r"\toprule",
    r"Metric & Centralized GNN & SplitFed & Difference & Welch's $t$ & $p$ (Welch) & $p$ (Mann--Whitney) \\",
    r"\midrule",
]
for r in sig_rows:
    c = r["is_count"]
    diff_str = ("+" if r["diff"] >= 0 else "$-$") + _fmt_val(abs(r["diff"]), c)
    t_str = ("" if r["t"] >= 0 else "$-$") + f"{abs(r['t']):.2f}"
    lines.append(
        f"{r['Metric']} & {_fmt_val(r['mean_a'], c)} & {_fmt_val(r['mean_b'], c)} & "
        f"{diff_str} & {t_str} & {_fmt_p(r['p_welch'])} & {_fmt_p(r['p_mwu'])} \\\\"
    )
lines += [r"\bottomrule", r"\end{tabular}", ""]
with open(f"{TABLES_BASELINES}/significance_S2_V1_system.tex", "w") as f:
    f.write("\n".join(lines))

# Welch p-values as LaTeX macros, \input in the preamble of mmain_doc.tex (use inside math: $p=\pWelchFone$).
sig_macro_names = {"f1": "Fone", "pr_auc": "PRAUC", "precision": "Prec", "recall": "Rec", "fp": "FA"}
macro_lines = ["% Auto-generated by results_analysis_system.py (significance tests S2 vs V1) — do not edit by hand.",
               "% Welch's t-test p-values, centralized GNN vs SplitFed (Detected has the same p as Recall)."]
for (col, *_), r in zip(sig_metrics, sig_rows):
    if col in sig_macro_names:
        p = r["p_welch"]
        val = "<0.001" if p < 0.001 else f"{p:.3f}"
        macro_lines.append(rf"\newcommand{{\pWelch{sig_macro_names[col]}}}{{{val}}}")
with open(f"{TABLES_BASELINES}/significance_S2_V1_macros.tex", "w") as f:
    f.write("\n".join(macro_lines) + "\n")

# %% ========== Section 5.2: mechanism ablations (S2, S5, V1, V2, V3) ==========
# Information vs processing: S2 (full graph, one GNN) -> S5 (only what the sender's and
# receiver's banks see, joined at the transaction's two accounts, one GNN) -> V1 (the same two
# views, embedded separately and concatenated) -> V2 / V3 (SplitFed trained on one bank's view only).
# S5/V2/V3 are not in scenarios.py yet, so their run folders are given directly.
TABLES_ABLATIONS = f"{WRITING_DIR}/tables/ablations"
CSV_ABLATIONS    = f"{LOCAL_TABLES}/ablations"
EXP_SYSTEM = "/home/nam_07/projects/AML_work_study/experiments/small_HI/split_0.6_0.2/system"
scenario_map_ablation = {
    "S2": scenario_map_gnn["S2"],
    "S5": {"name": "Restricted centralized model",
           "path": f"{EXP_SYSTEM}/RestrictedMerge/GINe__emlps/batching__ibm_hp/20261122_224325"},
    "V1": scenario_map_gnn["V1"],
    "V2": {"name": "Sender-only SplitFed",
           "path": f"{EXP_SYSTEM}/SplitFed/view_sender_only/GINe__emlps/batching__ibm_hp/20261125_230109"},
    "V3": {"name": "Receiver-only SplitFed",
           "path": f"{EXP_SYSTEM}/SplitFed/view_receiver_only/GINe__emlps/batching__ibm_hp/20261125_230123"},
}
ablation_order = ["S2", "S5", "V1", "V2", "V3"]
assert_paths_exist(scenario_map_ablation)
ablation_df, ablation_per_seed = build_scenario_summary_table(
    scenario_map_ablation, out_dir=TABLES_ABLATIONS, order=ablation_order,
    out_name="ablation_mechanism_system", csv_dir=CSV_ABLATIONS,
)

# Paper layout (overwrites the plain .tex above): model | information | processing | metrics.
ablation_rows = {   # id: (model, information the model receives, how it is processed)
    "S2": ("Centralized GNN",            "Full graph",              "One GNN"),
    "S5": ("Restricted centralized model", "Sender and receiver views", "One GNN, joined views"),
    "V1": ("SplitFed",                     "Sender and receiver views", "Separate, concatenated"),
    "V2": ("Sender-only SplitFed",         "Sender view only",          "Single view"),
    "V3": ("Receiver-only SplitFed",       "Receiver view only",        "Single view"),
}
abl_metrics = [r"F1 (\%)", r"Precision (\%)", r"Recall (\%)", "True Pos.", "False Pos."]
abl_by_id = ablation_df.set_index("ID")
abl_lines = [
    "% Auto-generated by results_analysis_system.py (section 'mechanism ablations') — do not edit by hand.",
    r"\begin{tabular}{lll" + "l" * len(abl_metrics) + "}",
    r"\toprule",
    r"Model & Information & Processing & F1 (\%) & Precision (\%) & Recall (\%) & Detected & False alerts \\",
    r"\midrule",
]
for i, sid in enumerate(ablation_order):
    if i in (1, 3):   # full information | two views | one view
        abl_lines.append(r"\midrule")
    model, info, proc = ablation_rows[sid]
    vals = [str(abl_by_id.loc[sid, c]) for c in abl_metrics]
    abl_lines.append(" & ".join([model, info, proc, *vals]) + r" \\")
abl_lines += [r"\bottomrule", r"\end{tabular}"]
with open(f"{TABLES_ABLATIONS}/ablation_mechanism_system.tex", "w") as f:
    f.write("\n".join(abl_lines) + "\n")

# Text macros for Section 5.2, \input in the preamble of mmain_doc.tex. Parsed from the same
# formatted cells as the table above, so text and table always agree. Use rates inside math
# ($\FoneRestricted\%$); counts are rounded half up (as \fpeval round in the preamble) and wrapped in \num.
def _mean_sd(cell):
    m, s = str(cell).replace(",", "").split("±")
    return float(m), float(s)

abl_macro_names = {"S5": "Restricted", "V2": "SenderOnly", "V3": "ReceiverOnly"}
abl_macro_lines = [
    "% Auto-generated by results_analysis_system.py (section 'mechanism ablations') — do not edit by hand.",
    "% Rates: mean \\pm SD across seeds (use inside math). Counts: rounded means. Drops/cuts are relative to S2.",
]
s2_f1, _ = _mean_sd(abl_by_id.loc["S2", r"F1 (\%)"])
s2_tp, _ = _mean_sd(abl_by_id.loc["S2", "True Pos."])
for sid, name in abl_macro_names.items():
    row = abl_by_id.loc[sid]
    for col, key in [(r"F1 (\%)", "Fone"), (r"Precision (\%)", "Prec"), (r"Recall (\%)", "Rec")]:
        m, s = _mean_sd(row[col])
        abl_macro_lines.append(rf"\newcommand{{\{key}{name}}}{{{m:.2f}\pm{s:.2f}}}")
    tp, _ = _mean_sd(row["True Pos."])
    fp, _ = _mean_sd(row["False Pos."])
    f1, _ = _mean_sd(row[r"F1 (\%)"])
    abl_macro_lines += [
        rf"\newcommand{{\TP{name}}}{{\num{{{int(tp + 0.5)}}}}}",
        rf"\newcommand{{\FA{name}}}{{\num{{{int(fp + 0.5)}}}}}",
        rf"\newcommand{{\Fonedrop{name}}}{{{s2_f1 - f1:.1f}}}           % F1 points below S2",
        rf"\newcommand{{\TPcut{name}}}{{{int(100 * (1 - tp / s2_tp) + 0.5)}}}  % % fewer detections than S2",
    ]

# Single-view runs compared with SplitFed (V1) rather than S2: detection cut in %, and the false-alert
# ratio, written as a word when it is 2-10 ("six times as many"), otherwise as a number.
_num_words = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
v1_tp, _ = _mean_sd(abl_by_id.loc["V1", "True Pos."])
v1_fp, _ = _mean_sd(abl_by_id.loc["V1", "False Pos."])
for sid in ["V2", "V3"]:
    name = abl_macro_names[sid]
    tp, _ = _mean_sd(abl_by_id.loc[sid, "True Pos."])
    fp, _ = _mean_sd(abl_by_id.loc[sid, "False Pos."])
    ratio = int(fp / v1_fp + 0.5)
    ratio_txt = _num_words.get(ratio, "\\num{" + str(ratio) + "}")
    abl_macro_lines += [
        rf"\newcommand{{\TPcutVsSplit{name}}}{{{int(100 * (1 - tp / v1_tp) + 0.5)}}}  % % fewer detections than SplitFed",
        rf"\newcommand{{\FAratioVsSplit{name}}}{{{ratio_txt}}}  % false alerts / SplitFed's ({fp / v1_fp:.2f})",
    ]
with open(f"{TABLES_ABLATIONS}/ablation_mechanism_macros.tex", "w") as f:
    f.write("\n".join(abl_macro_lines) + "\n")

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
