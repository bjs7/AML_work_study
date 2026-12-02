# %%
"""
Communication cost analysis — horizontal (FedAvg/FedProx) vs. SplitFed FL.

Computes theoretical bytes exchanged during training for each scenario × eval-mode
combination, based on:
  - Model architecture: W (parameters) derived from hyper_parameters.json of actual runs
  - relevant_banks JSON: K (party pool sizes for system vs. comparable)
  - Batch scripts: T (rounds/epochs), client_fraction, batch_size
  - Architecture: embed_dim for V1 embedding exchange

FedAvg/FedProx (F1, P2):
  Each round, K selected parties send model weights to manager + receive aggregated
  weights back. send_local_weights() uses gnn.named_parameters(), which also includes
  mlp_vert, the SplitFed head. FedAvg never uses it (no gradient, never changes), so a
  real deployment would not send it and W_FEDAVG excludes it: backbone + mlp.
    per_exchange = W_FEDAVG × 4 bytes
    n_exchanges  = 2 × K × T          (upload + download, T rounds)
    total        = per_exchange × n_exchanges

V1 (SplitFed):
  Each batch, each party whose transactions appear in the batch sends per-edge
  embeddings to the manager (forward pass); manager sends gradients back (backward).
  Not every transaction is necessarily seen by two parties in the same batch — a
  transaction may only have one party active. The worst-case bound assumes both
  parties contribute for every edge in the batch.
    per_batch      = batch_size × 2 × embed_dim × 4 bytes   (both parties, worst case)
    n_exchanges    = 2 × n_batches × T                       (forward + backward)
    total          = per_batch × n_exchanges
  Which simplifies to:
    total = n_train_transactions × T × 2 × embed_dim × 4 × 2

  GNN weights are synced every s batches (SYNC_EVERY; the runs use s = 1), so
    n_exchanges = 2 × K_s × n_batches / s × T
  where K_s is the expected number of distinct banks active in s consecutive batches,
  i.e. E[K_batch] below with B replaced by s × B. For s = 1, K_s = K_batch.
  The expected number of unique parties per batch is computed empirically from the
  actual training-data bank-frequency distribution:
    E[K_batch] = Σ_i (1 - (1 - f_i/N)^B)
  where f_i is the number of training transactions in which bank i appears (as
  From or To Bank), N is the total number of training transactions in the pool,
  and B is the batch size.  This replaces the birthday-paradox approximation
  K × (1 - exp(-2B/K)), which assumes uniform bank sampling and severely
  overestimates K_batch in the system setting where a few hub banks dominate
  transaction volume (empirical system K_batch ≈ 2,007 vs. birthday ≈ 12,679
  for K = 30,528 banks).

Note on transaction counts: the 60/20/20 split cuts at end-of-day boundaries, so
obs_ava × 0.6 is an approximation; actual counts differ by at most a handful of batches.

Note: F1/P2 and V1 all run with --batching (BatchNorm). W counts named_parameters()
only, as send_local_weights() does; BatchNorm running stats are buffers and are not sent.
"""

import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from configs.paths import get_data_path
from models.gnn_models import GINe

# =============================================================================
# ====================== CONSTANTS FROM TRAINING SETUP ========================
# =============================================================================

BATCH_SIZE        = 8192
CLIENT_FRACTION   = 0.1
T_FEDAVG          = 100          # default --num_rounds
T_V1_COMPARABLE   = 50           # run_vertical_simple_comparable.sh
T_V1_SYSTEM       = 20           # run_vertical_simple_system.sh
# SplitFed GNN-weight sync interval s: parties sync w^GNN with the manager every s batches,
# i.e. n_batch / s syncs per epoch. The runs sync after every batch (s = 1). Embeddings are
# exchanged every batch regardless of s (the forward/backward pass needs them).
SYNC_EVERY        = 1
BYTES_PER_FLOAT   = 4            # float32
TRAIN_FRAC        = 0.6          # 60/20/20 temporal split


# =============================================================================
# ==================== MODEL PARAMETER COUNT (W) ==============================
# =============================================================================
# Parameters counted by instantiating GINe from the actual experiment's
# hyper_parameters.json (available locally; model.pth lives only on HPC).
#
# Input dimensions from feature engineering (ibm_fe=False, ibm_hp=True):
#   num_features = 1 (single node-level feature)
#   edge_dim     = 41 (4 continuous + OHE of two currency columns + OHE of
#                  payment format; confirmed from edge_emb.weight shape in
#                  comparable FedGraphSimple/GINe__emlps/batching__ibm_hp run)
#
# Architecture (same for F1/P2/V1 — same hyper_parameters.json):
#   n_hidden=66, num_gnn_layers=2, edge_updates=True (GINe__emlps), batching=True
#
# GINe has two heads: mlp (horizontal, used by F1/P2) and mlp_vert (SplitFed manager
# head). Each method only communicates the parts it trains:
#   F1/P2: backbone + mlp. mlp_vert is in named_parameters() and so is sent by the
#          implementation, but it is never trained, so it is left out here.
#   V1:    parties exchange the backbone only (embeddings come from the backbone);
#          mlp is unused, and mlp_vert stays with the manager and is never sent.

EXPERIMENTS = Path(get_data_path()) / 'AML_work_study/experiments'

# Load hyper_parameters.json from the actual comparable experiment (architecture
# is identical for system runs — same hidden_embedding_size and num_gnn_layers).
_HP_F1 = json.load(open(
    EXPERIMENTS / 'small_HI/split_0.6_0.2/comparable'
    / 'FedAvg/proportional_C0.1_E5/GINe__emlps/batching__ibm_hp'
    / '20260306_223047/hyper_parameters.json'
))

# Instantiate with the same arguments used in _create_gnn_model (gnn_base.py):
# batching=True as in the runs (BatchNorm; same parameter count as LayerNorm).
_model = GINe(
    num_features=1,
    num_gnn_layers=_HP_F1['num_gnn_layers'],
    n_hidden=_HP_F1['hidden_embedding_size'],
    edge_dim=41,
    edge_updates=True,   # GINe__emlps
    batching=True,
)
_state = dict(_model.named_parameters())

W_HEAD_H     = sum(v.numel() for k, v in _state.items() if k.startswith('mlp.'))       # 11,277
W_V1_MANAGER = sum(v.numel() for k, v in _state.items() if k.startswith('mlp_vert'))   # 21,177
W_BACKBONE   = sum(v.numel() for v in _state.values()) - W_HEAD_H - W_V1_MANAGER       # 64,812
W_FEDAVG     = W_BACKBONE + W_HEAD_H   # 76,089: backbone + horizontal head
W_V1_PARTY   = W_BACKBONE              # 64,812: backbone only

# embed_dim per party = mlp_vert first-layer input (396) / 2 parties
EMBED_DIM = _state['mlp_vert.0.weight'].shape[1] // 2   # 198

print(f"F1/P2  W (backbone + mlp, no mlp_vert): {W_FEDAVG:,}")
print(f"V1     W party (backbone): {W_V1_PARTY:,}  |  manager (mlp_vert, not sent): {W_V1_MANAGER:,}  |  unused mlp: {W_HEAD_H:,}")
print(f"Embed dim per party (V1): {EMBED_DIM}")


# =============================================================================
# ==================== LOAD PARTY COUNTS FROM RELEVANT BANKS ==================
# =============================================================================

RB_PATH = (
    Path(get_data_path())
    / 'AML_work_study/experiments/relevant_banks/small_HI__split_0.6_0.2.json'
)
with open(RB_PATH) as f:
    rb = json.load(f)

# FedAvg: train_banks = pool from which K = client_fraction × pool are sampled each round
K_FEDAVG_SYSTEM_POOL     = len(rb['FedAvg']['train_banks'])     # 1,093
K_FEDAVG_COMPARABLE_POOL = len(rb['individual']['banks'])       # 630

K_FEDAVG_SYSTEM     = round(K_FEDAVG_SYSTEM_POOL     * CLIENT_FRACTION)  # 109
K_FEDAVG_COMPARABLE = round(K_FEDAVG_COMPARABLE_POOL * CLIENT_FRACTION)  # 63

# V1 (SplitFed): all banks with data in the train split participate per epoch.
# System: all banks appearing in any train-split transaction (FedGraph.train_banks).
# Comparable: the 630 comparable-eligible banks.
K_V1_SYSTEM     = len(rb['FedGraph']['train_banks'])   # 30,528
K_V1_COMPARABLE = len(rb['individual']['banks'])       # 630

print(f"\nFedAvg K pool  — system: {K_FEDAVG_SYSTEM_POOL:,}, comparable: {K_FEDAVG_COMPARABLE_POOL:,}")
print(f"FedAvg K/round — system: {K_FEDAVG_SYSTEM}, comparable: {K_FEDAVG_COMPARABLE} (fraction={CLIENT_FRACTION})")
print(f"V1 K (all)     — system: {K_V1_SYSTEM:,}, comparable: {K_V1_COMPARABLE}")


# =============================================================================
# ========= EMPIRICAL BANK-FREQUENCY DISTRIBUTION FROM TRAINING DATA ==========
# =============================================================================
# Load the raw transaction CSV to compute per-bank frequencies in the training
# split.  The CSV is pre-sorted by Timestamp; taking the first 60% of rows
# approximates the temporal train split (actual split cuts at day boundaries,
# causing a small discrepancy of < 2.5% in transaction counts).

_CSV_PATH = Path(get_data_path()) / 'AML_work_study/formatted_transactions_small_HI.csv'
_df_raw = pd.read_csv(_CSV_PATH, usecols=['Timestamp', 'From Bank', 'To Bank'])

_train_cutoff = round(len(_df_raw) * TRAIN_FRAC)
_df_raw_train = _df_raw.iloc[:_train_cutoff]

_SYSTEM_POOL     = set(rb['FedGraph']['train_banks'])
_COMPARABLE_POOL = set(rb['individual']['banks'])

# Filter training rows to each eval mode's bank pool (OR: party participates if
# it appears as either From Bank or To Bank in a transaction).
_df_train_sys  = _df_raw_train[
    _df_raw_train['From Bank'].isin(_SYSTEM_POOL) | _df_raw_train['To Bank'].isin(_SYSTEM_POOL)
]
_df_train_comp = _df_raw_train[
    _df_raw_train['From Bank'].isin(_COMPARABLE_POOL) | _df_raw_train['To Bank'].isin(_COMPARABLE_POOL)
]

print(f"\nEmpirical train rows (CSV 60%): total {_train_cutoff:,} | "
      f"system {len(_df_train_sys):,} | comparable {len(_df_train_comp):,}")


# =============================================================================
# ================== ESTIMATE TRAINING TRANSACTION COUNTS =====================
# =============================================================================

# System: ~60% of FedAvg's obs_ava (≈ full dataset)
# Comparable: ~60% of individual's obs_ava
N_TRAIN_SYSTEM     = round(rb['FedAvg']['obs_ava'] * TRAIN_FRAC)
N_TRAIN_COMPARABLE = round(rb['individual']['obs_ava'] * TRAIN_FRAC)

N_BATCHES_SYSTEM     = math.ceil(N_TRAIN_SYSTEM     / BATCH_SIZE)
N_BATCHES_COMPARABLE = math.ceil(N_TRAIN_COMPARABLE / BATCH_SIZE)

print(f"\nTrain transactions — system: {N_TRAIN_SYSTEM:,}, comparable: {N_TRAIN_COMPARABLE:,}")
print(f"Batches/epoch      — system: {N_BATCHES_SYSTEM}, comparable: {N_BATCHES_COMPARABLE}")


# =============================================================================
# ========================= COMPUTE TOTAL BYTES ===============================
# =============================================================================

def fedavg_bytes(k, t, w=None, bpf=BYTES_PER_FLOAT):
    if w is None: w = W_FEDAVG
    """Total bytes = 2 (up+down) × K × W × 4 × T rounds."""
    return 2 * k * w * bpf * t

def v1_embed_bytes(n_batches, t, bs=BATCH_SIZE, ed=EMBED_DIM, bpf=BYTES_PER_FLOAT):
    """Total bytes = T × n_batches × batch_size × 2 (parties) × embed_dim × 4 × 2 (fwd+bwd)."""
    return t * n_batches * bs * 2 * ed * bpf * 2

def v1_weight_bytes(k_sync, n_batches, t, s=SYNC_EVERY, w=W_V1_PARTY, bpf=BYTES_PER_FLOAT):
    """GNN backbone weight exchange in SplitFed — at each sync (every s batches) the parties
    active since the last sync upload their accumulated gradient and download the current
    global w^GNN; the manager sums the gradients and takes the optimizer step
    (W_V1_PARTY params each direction). The runs use s = 1 (sync after every batch).
    The implementation shares one model object across parties, so this is implicit there;
    cost shown for a real distributed setting.
    k_sync = expected distinct banks active in s consecutive batches (empirical_k_batch with
    batch_size = s × B); for s = 1 this is the per-batch K_batch.
    Total = 2 (up+down) × K_s × W_V1_PARTY × 4 × ceil(n_batches / s) × T."""
    return 2 * k_sync * w * bpf * math.ceil(n_batches / s) * t

def empirical_k_batch(bank_pool_set, df_train, batch_size=BATCH_SIZE):
    """Expected unique parties per batch, computed from empirical bank-frequency distribution.

    E[K_batch] = Σ_i (1 - (1 - f_i/N)^B) where f_i = training transactions that
    involve bank i as From Bank OR To Bank (true OR count), N = total training
    transactions in the pool, B = batch_size.

    f_i is computed as from_count + to_count - intra_bank_count to avoid
    double-counting intra-bank transactions (From Bank == To Bank).  For the system
    pool ~20% of transactions are intra-bank, so without this correction the formula
    overestimates K_batch by ~150 parties.

    This replaces the birthday-paradox formula K × (1 - exp(-2B/K)), which assumes
    uniform bank sampling and overestimates K_batch when a few hub banks dominate
    transaction volume (e.g., system mode: empirical ≈ 1,856 vs. birthday ≈ 12,679
    for K = 30,528 banks).
    """
    fc = df_train['From Bank'].value_counts()
    tc = df_train['To Bank'].value_counts()
    # Intra-bank transactions (From Bank == To Bank) are counted in both fc and tc;
    # subtract one occurrence so f_i reflects distinct transactions involving bank i.
    intra = df_train[df_train['From Bank'] == df_train['To Bank']]['From Bank'].value_counts()
    N = len(df_train)
    if N == 0:
        return 0.0
    result = 0.0
    for bank in bank_pool_set:
        f_i = fc.get(bank, 0) + tc.get(bank, 0) - intra.get(bank, 0)
        p_i = min(f_i / N, 1.0)
        result += 1.0 - (1.0 - p_i) ** batch_size
    return result


def fmt_bytes(b):
    if b >= 1e12: return f"{b/1e12:.2f} TB"
    if b >= 1e9:  return f"{b/1e9:.2f} GB"
    if b >= 1e6:  return f"{b/1e6:.2f} MB"
    return f"{b/1e3:.2f} KB"


rows = []

# --- FedAvg / FedProx ---
for eval_mode, k, n_batches in [
    ('Comparable', K_FEDAVG_COMPARABLE, N_BATCHES_COMPARABLE),
    ('System',     K_FEDAVG_SYSTEM,     N_BATCHES_SYSTEM),
]:
    per_ex  = W_FEDAVG * BYTES_PER_FLOAT
    n_exch  = 2 * k * T_FEDAVG
    total   = fedavg_bytes(k, T_FEDAVG)
    rows.append({
        'Scenario':    'FedAvg / FedProx (F1, P2)',
        'Eval':        eval_mode,
        'K':           k,
        'T':           T_FEDAVG,
        'Per-exchange': f'$W \\times 4$ = {fmt_bytes(per_ex)}',
        'Exchanges':    f'$2 \\cdot K \\cdot T = {n_exch:,}$',
        'Total':        fmt_bytes(total),
        '_total_bytes': total,
    })

# --- Hypothetical: FedAvg / FedProx drawing from SplitFed's system bank pool ---
# Relaxes FedAvg's participation rule (both classes in local train data) so that any
# bank with train data is eligible, as in SplitFed. Comparable needs no such row:
# both methods already draw from the same 630 banks there.
k_hyp = round(K_V1_SYSTEM * CLIENT_FRACTION)
total_hyp = fedavg_bytes(k_hyp, T_FEDAVG)
rows.append({
    'Scenario':    'FedAvg / FedProx (SplitFed bank pool)',
    'Eval':        'System',
    'K':           k_hyp,
    'T':           T_FEDAVG,
    'Per-exchange': f'$W \\times 4$ = {fmt_bytes(W_FEDAVG * BYTES_PER_FLOAT)}',
    'Exchanges':    f'$2 \\cdot K \\cdot T = {2 * k_hyp * T_FEDAVG:,}$',
    'Total':        fmt_bytes(total_hyp),
    '_total_bytes': total_hyp,
})

# --- V1 (SplitFed) ---
for eval_mode, k, n_batches, t in [
    ('Comparable', K_V1_COMPARABLE, N_BATCHES_COMPARABLE, T_V1_COMPARABLE),
    ('System',     K_V1_SYSTEM,     N_BATCHES_SYSTEM,     T_V1_SYSTEM),
]:
    per_ex = BATCH_SIZE * 2 * EMBED_DIM * BYTES_PER_FLOAT   # both parties, one direction
    n_exch = 2 * n_batches * t                               # forward + backward
    total  = v1_embed_bytes(n_batches, t)
    rows.append({
        'Scenario':    'SplitFed (V1) — embeddings',
        'Eval':        eval_mode,
        'K':           k,
        'T':           t,
        'Per-exchange': f'$B \\times 2 \\times d \\times 4$ = {fmt_bytes(per_ex)}',
        'Exchanges':    f'$2 \\cdot n_{{\\text{{batch}}}} \\cdot T = {n_exch:,}$',
        'Total':        fmt_bytes(total),
        '_total_bytes': total,
    })

# --- V1 GNN weight exchange (real distributed setting) ---
# Every s batches (SYNC_EVERY) each party active since the last sync uploads delta_w^GNN
# and downloads the updated w^GNN. K_s = expected distinct banks active in s consecutive
# batches (empirical bank frequencies); s = 1 gives the per-batch count.
for eval_mode, k, n_batches, t, df_train_mode, bank_pool in [
    ('Comparable', K_V1_COMPARABLE, N_BATCHES_COMPARABLE, T_V1_COMPARABLE, _df_train_comp, _COMPARABLE_POOL),
    ('System',     K_V1_SYSTEM,     N_BATCHES_SYSTEM,     T_V1_SYSTEM,     _df_train_sys,  _SYSTEM_POOL),
]:
    kb     = round(empirical_k_batch(bank_pool, df_train_mode, batch_size=SYNC_EVERY * BATCH_SIZE))
    per_ex = W_V1_PARTY * BYTES_PER_FLOAT
    n_sync = math.ceil(n_batches / SYNC_EVERY)
    n_exch = 2 * kb * n_sync * t             # up + down, per sync, over all epochs
    total  = v1_weight_bytes(kb, n_batches, t)
    rows.append({
        'Scenario':    'SplitFed (V1) — GNN weights',
        'Eval':        eval_mode,
        'K':           kb,
        'T':           t,
        'Per-exchange': f'$W_{{\\text{{GNN}}}} \\times 4$ = {fmt_bytes(per_ex)}',
        'Exchanges':    f'$2 \\cdot \\hat{{K}}_{{s}} \\cdot n_{{\\text{{batch}}}}/s \\cdot T = {n_exch:,}$',
        'Total':        fmt_bytes(total),
        '_total_bytes': total,
    })

df = pd.DataFrame(rows)
print()
print(df[['Scenario', 'Eval', 'K', 'T', 'Per-exchange', 'Exchanges', 'Total']].to_string(index=False))


# =============================================================================
# ============================= LATEX TABLES ==================================
# =============================================================================
# One table per eval mode, so no Eval column (the caption names the mode):
#   communication_cost_comparable.tex  — common-bank sample
#   communication_cost_system.tex      — full system
# Each: FedAvg/FedProx rows, then SplitFed (embeddings + weights + total).

OUT_DIR = Path(__file__).resolve().parents[3] / 'writing/Experimental-Protocol/tables/data'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Eval-mode names as used in the paper
EVAL_NAMES = {'Comparable': 'common-bank sample', 'System': 'full system'}

def _esc(s):
    return str(s).replace('%', r'\%')

def _k_str(val):
    try:
        return f"{int(val):,}"
    except (ValueError, TypeError):
        return ''

_KB_COMP = round(empirical_k_batch(_COMPARABLE_POOL, _df_train_comp, batch_size=SYNC_EVERY * BATCH_SIZE))
_KB_SYS  = round(empirical_k_batch(_SYSTEM_POOL, _df_train_sys, batch_size=SYNC_EVERY * BATCH_SIZE))

v1_total_bytes = {
    'Comparable': (v1_embed_bytes(N_BATCHES_COMPARABLE, T_V1_COMPARABLE)
                   + v1_weight_bytes(_KB_COMP, N_BATCHES_COMPARABLE, T_V1_COMPARABLE)),
    'System':     (v1_embed_bytes(N_BATCHES_SYSTEM, T_V1_SYSTEM)
                   + v1_weight_bytes(_KB_SYS, N_BATCHES_SYSTEM, T_V1_SYSTEM)),
}

_TOTAL_ROW = lambda eval_mode, total_b: {
    'Scenario': 'SplitFed (V1) — Total',
    'Eval': eval_mode,
    'K': '',
    'T': '',
    'Per-exchange': '',
    'Exchanges': '',
    'Total': fmt_bytes(total_b),
    '_total_bytes': total_b,
}

table_rows = []   # all rows, both modes (for the summary printout)
for eval_mode, suffix in [('Comparable', 'comparable'), ('System', 'system')]:
    df_mode = df[df['Eval'] == eval_mode]
    mode_rows  = [r.to_dict() for _, r in df_mode[df_mode['Scenario'].str.startswith('FedAvg')].iterrows()]
    mode_rows += [r.to_dict() for _, r in df_mode[df_mode['Scenario'].str.startswith('SplitFed')].iterrows()]
    mode_rows.append(_TOTAL_ROW(eval_mode, v1_total_bytes[eval_mode]))
    table_rows += mode_rows

    body = []
    prev_group = None
    for row in mode_rows:
        curr_group = 'SplitFed' if row['Scenario'].startswith('SplitFed') else 'FedAvg'
        if prev_group is not None and curr_group != prev_group:
            body.append(r'\midrule')
        prev_group = curr_group
        total_str = (r'\textbf{' + row['Total'] + r'}') if row['Scenario'].endswith('Total') else row['Total']
        cells = [
            _esc(row['Scenario']),
            _k_str(row['K']),
            str(row['T']),
            row['Per-exchange'],
            row['Exchanges'],
            total_str,
        ]
        body.append(' & '.join(cells) + r' \\')

    lines = [
        r'\begin{tabular}{lrrrrl}',
        r'\toprule',
        r'Scenario & $K$ & $T$ & Per-exchange size & Exchanges & Total \\',
        r'\midrule',
        *body,
        r'\bottomrule',
        r'\end{tabular}',
    ]
    tex_path = OUT_DIR / f'communication_cost_{suffix}.tex'
    tex_path.write_text('\n'.join(lines) + '\n')
    print(f'LaTeX table ({EVAL_NAMES[eval_mode]}) → {tex_path}')

CSV_PATH = OUT_DIR / 'communication_cost.csv'
_csv = df[['Scenario', 'Eval', 'K', 'T', 'Per-exchange', 'Exchanges', 'Total']].copy()
_csv['Eval'] = _csv['Eval'].map(EVAL_NAMES)
_csv.to_csv(CSV_PATH, index=False)
print(f'CSV         → {CSV_PATH}')

# %%

# Summary printout
print('\n=== Summary ===')
print(f'W (FedAvg, backbone + mlp) = {W_FEDAVG:,} params × 4 bytes = {fmt_bytes(W_FEDAVG * 4)}')
print(f'Embed dim (V1) = {EMBED_DIM}')
for row in table_rows:
    print(f"  {row['Scenario'][:25]:25s} {EVAL_NAMES[row['Eval']]:20s}  total={row['Total']}")

# %%
