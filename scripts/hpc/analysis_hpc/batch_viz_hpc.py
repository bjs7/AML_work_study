"""
HPC batch visualization — graph figures only.

Loads BATCH_INDICES batches, computes BFS neighbourhoods and MP cones,
then produces Cells 0a–4 as PDFs in hpc_output/.  No statistics or tables.

For statistics/tables run batch_tables_hpc.py.

Changes from the notebook version:
  - Non-interactive backend (Agg) — no plt.show()
  - Full-batch BFS with no node cap for Cell 0
  - All outputs written to HPC_OUTPUT_DIR for one-shot download
"""

import sys
import os
import time

import matplotlib
matplotlib.use('Agg')

_hpc_repo = '/data/leuven/362/vsc36278/AML_work_study/AML_work_study'
if os.path.exists(_hpc_repo):
    sys.path.insert(0, _hpc_repo)
else:
    # scripts/hpc/analysis_hpc/ → scripts/hpc/ → scripts/ → repo root (4 parents)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

import copy
import logging
from collections import defaultdict
import numpy as np
import torch
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import utils
import data.fl_data_helpers as dfn
from federated_learning.fl_base import Manager
import federated_learning.fl_algos
import models.gnn_models
from federated_learning.gnn.fedgraph.batching import LAZY_BATCH_KEY
from federated_learning.hp_tuning import ibm_gnn


# ==============================================================
# ==================== CONFIGURATION ==========================
# ==============================================================

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Set from run_batch_analysis.sh via the EVAL_MODE environment variable.
_EVAL_MODE = os.environ.get('EVAL_MODE', 'comparable')  # 'comparable' | 'system' — drives output subdir + _ARGS
assert _EVAL_MODE in ('comparable', 'system'), f"EVAL_MODE must be 'comparable' or 'system', got {_EVAL_MODE!r}"

# Batches differ between eval modes (the loader runs over different transactions),
# so batch/seed picks are per mode. The system picks are placeholders: choose them
# with the batch scanner in analysis/party_visibility/batch_viz_explore_nb.py run
# with _EVAL_MODE = 'system'. Without an override, the seed is SEED_PICK % n_laund.
_VIZ_PICKS = {
    'comparable': dict(batch_indices=[1, 3], seed_override={1: 430559}),
    # Picked from the system cone_candidates overviews (batches 0-59, default seed):
    # 13 = most of the cone unseen by both banks, 59 = most of it seen by the sender bank.
    'system':     dict(batch_indices=[13, 59], seed_override={13: 2835271, 59: 1588531}),
}
BATCH_INDICES           = _VIZ_PICKS[_EVAL_MODE]['batch_indices']

# VIZ_TARGET=cone_candidates (set by run_batch_analysis.sh ... cones) draws only Cell 3,
# into hpc_output/<mode>/cone_candidates/:
#   - cone_candidates_overview.pdf: one panel per CONE_CANDIDATE_BATCHES batch, 12 per page
#   - batch_viz_cell3_mp_cone_hpc.pdf: the paper figure for the _VIZ_PICKS batches
# Pick batches from the overview, put them in _VIZ_PICKS, and rerun 'cones' for the paper
# figure. It skips the full-batch layout of Cell 0, the slow part, but keeps the
# neighbourhood layout, so each panel looks exactly as it would in the full run.
VIZ_TARGET = os.environ.get('VIZ_TARGET', 'all')
assert VIZ_TARGET in ('all', 'cone_candidates'), f"VIZ_TARGET must be 'all' or 'cone_candidates', got {VIZ_TARGET!r}"
_CONE_ONLY = VIZ_TARGET == 'cone_candidates'
# Candidates were browsed in two runs (0-19, then 20-59). Now only the picks, so a
# 'cones' run just redraws the paper figure.
CONE_CANDIDATE_BATCHES = list(_VIZ_PICKS[_EVAL_MODE]['batch_indices'])
if _CONE_ONLY:
    BATCH_INDICES = sorted(set(CONE_CANDIDATE_BATCHES) | set(BATCH_INDICES))
SEED_MUST_BE_LAUNDERING = True
SEED_PICK               = 3
SEED_OVERRIDE           = _VIZ_PICKS[_EVAL_MODE]['seed_override']  # {batch_idx: global_txn_id} — pin a specific transaction
_K_HOPS                 = 2

HPC_OUTPUT_DIR = os.path.join(_SCRIPT_DIR, 'hpc_output', _EVAL_MODE)
os.makedirs(HPC_OUTPUT_DIR, exist_ok=True)

OUTPUT_SUFFIX = '_hpc'
OUTPUT_DIR    = HPC_OUTPUT_DIR

# node-fill colours
_C2_A     = '#e74c3c'
_C2_B     = '#3498db'
_C2_BOTH  = '#9b59b6'
_C2_NONE  = '#d5d8dc'
_C2_SEED  = '#e67e22'
_C1B_CONE = '#f39c12'
_C4_LAUND = '#c0392b'
_C4_LEGIT = '#aab7b8'

_ARGS = [
    '--fl_algo',       'SplitFed',
    '--model',         'GINe',
    '--size',          'small',
    '--ir',            'HI',
    '--batching',
    '--batching_mode', 'lazy_link_neighbor',
    '--ibm_hp',
    '--emlps',
    '--eval_mode',     _EVAL_MODE,
]

sys.argv = ['batch_viz_hpc'] + _ARGS


# ==============================================================
# ====================== SETUP ================================
# ==============================================================

utils.logger_setup()
logging.getLogger().setLevel(logging.WARNING)

parsers, df, scaler_encoders = utils.setup_get_data()

laundering_values_vali, laundering_values_test = dfn.prep_laundering_dfs(
    parsers['data_parser'], {'regular_data': copy.deepcopy(df['regular_data'])})

manager = Manager.get_algo_class(parsers)
manager.verbose_setup = True
print("Setting up parties...")
manager.setup_parties(df, parsers, scaler_encoders, laundering_values_vali)
print("Party setup complete.")

from federated_learning.gnn.splitfed import setup
setup.setup_splitfed(manager, batching=True, batching_mode='lazy_link_neighbor')
manager.setup_model(ibm_gnn, laundering_values_test)


# ==============================================================
# ===== LOAD BATCHES FOR VISUALIZATION ========================
# ==============================================================
# Loads BATCH_INDICES batches. Cell-0 BFS uses all seed nodes as
# starting points and no node cap — produces a full-batch graph.
#
# Seed selection uses SEED_PICK % n_laund (no per-batch offset) so
# the seed index is identical for every batch unless overridden by
# SEED_OVERRIDE. This matches the batch scanner in
# batch_viz_explore_nb.py.

_t0         = time.time()
mode        = 'train'
_all_labels = manager.ctx[mode]['df_labels']

print(f"\nLoading visualization batches {BATCH_INDICES}...")
torch.manual_seed(1)
_loaded: dict = {}
for _bi_load, _batch_obj in enumerate(manager.loaders[mode]):
    if _bi_load in BATCH_INDICES:
        _loaded[_bi_load] = _batch_obj
    if len(_loaded) == len(BATCH_INDICES):
        break

_batches = []

for _bi_enum, _batch_idx in enumerate(BATCH_INDICES):
    assert _batch_idx in _loaded, \
        f"Batch {_batch_idx} not found — loader has {max(_loaded)+1} batches"
    _vb = _loaded[_batch_idx]
    print(f"\n--- Batch {_batch_idx} ---")
    print(f"  {_vb.x.shape[0]} nodes · {_vb.edge_attr.shape[0]} edges · "
          f"{_vb.edge_label.shape[0]} seed transactions")

    _node_bank: dict = {}
    def _reg_own(edge_index, global_ids):
        gids = global_ids.numpy()
        for i in range(edge_index.shape[1]):
            src, dst = int(edge_index[0, i]), int(edge_index[1, i])
            gid = int(gids[i])
            if gid not in _all_labels.index:
                continue
            row = _all_labels.loc[gid]
            if src not in _node_bank: _node_bank[src] = row['From Bank']
            if dst not in _node_bank: _node_bank[dst] = row['To Bank']
    _reg_own(_vb.edge_index, _vb.edge_attr[:, 0].long())
    _reg_own(_vb.edge_label_index, _vb.edge_label)

    _radj: dict = defaultdict(set)
    for _s, _d in zip(_vb.edge_index[0].tolist(), _vb.edge_index[1].tolist()):
        _radj[_d].add(_s)

    _laund_pairs: set = set()
    for _s, _d, _g in zip(
        _vb.edge_index[0].tolist(),
        _vb.edge_index[1].tolist(),
        _vb.edge_attr[:, 0].long().numpy().tolist(),
    ):
        if int(_g) in _all_labels.index and bool(_all_labels.loc[int(_g), 'Is Laundering']):
            _laund_pairs.add((int(_s), int(_d)))

    _src_ov = _vb.edge_index[0].numpy().tolist()
    _dst_ov = _vb.edge_index[1].numpy().tolist()
    _adj_ov: dict = defaultdict(set)
    for _s, _d in zip(_src_ov, _dst_ov):
        _adj_ov[_s].add(_d)
        _adj_ov[_d].add(_s)

    torch.manual_seed(1)
    _n_seeds_total = _vb.edge_label_index.shape[1]
    _seed_gids_all = _vb.edge_label.long().numpy()
    _in_lbl        = pd.Series(_seed_gids_all).isin(_all_labels.index)
    _known_pos     = _in_lbl[_in_lbl].index.to_numpy()

    if SEED_MUST_BE_LAUNDERING and len(_known_pos) > 0:
        _laund_flags = _all_labels.loc[_seed_gids_all[_known_pos], 'Is Laundering'].values.astype(bool)
        _laund_pos   = _known_pos[_laund_flags]
        if len(_laund_pos) > 0:
            if _batch_idx in SEED_OVERRIDE:
                _override_gid = SEED_OVERRIDE[_batch_idx]
                _override_matches = [i for i in _laund_pos if _seed_gids_all[i] == _override_gid]
                if _override_matches:
                    _seed_idx_ov = torch.tensor([_override_matches[0]], dtype=torch.long)
                    print(f"  Seed override: using txn {_override_gid}")
                else:
                    print(f"  Warning: override txn {_override_gid} not found — falling back to SEED_PICK.")
                    _seed_idx_ov = torch.tensor([int(_laund_pos[SEED_PICK % len(_laund_pos)])], dtype=torch.long)
            else:
                _pick        = SEED_PICK % len(_laund_pos)
                _seed_idx_ov = torch.tensor([int(_laund_pos[_pick])], dtype=torch.long)
        else:
            print("  Warning: no laundering seeds found — picking randomly.")
            _seed_idx_ov = torch.randperm(_n_seeds_total)[:1]
    else:
        _seed_idx_ov = torch.randperm(_n_seeds_total)[:1]

    _seed_pos      = int(_seed_idx_ov[0])
    _seed_gid      = int(_vb.edge_label[_seed_pos])
    _seed_src      = int(_vb.edge_label_index[0, _seed_pos])
    _seed_dst      = int(_vb.edge_label_index[1, _seed_pos])
    _seed_row      = _all_labels.loc[_seed_gid]
    _pa            = _seed_row['From Bank']
    _pb            = _seed_row['To Bank']
    _is_laundering = bool(_seed_row['Is Laundering'])
    print(f"  Seed {_seed_gid}: {_pa} → {_pb}  (laundering={_is_laundering})")

    _pa_nodes: set = set()
    _pb_nodes: set = set()
    for _ei in range(_vb.edge_index.shape[1]):
        _s2, _d2 = int(_vb.edge_index[0, _ei]), int(_vb.edge_index[1, _ei])
        _bs = _node_bank.get(_s2)
        _bd = _node_bank.get(_d2)
        if _bs == _pa or _bd == _pa:
            _pa_nodes.add(_s2); _pa_nodes.add(_d2)
        if _bs == _pb or _bd == _pb:
            _pb_nodes.add(_s2); _pb_nodes.add(_d2)

    def _fill(n, _a=_pa_nodes, _b=_pb_nodes):
        in_a, in_b = n in _a, n in _b
        if in_a and in_b: return _C2_BOTH
        elif in_a:        return _C2_A
        elif in_b:        return _C2_B
        else:             return _C2_NONE

    _frontier_cone = {_seed_src, _seed_dst}
    _cone: set     = set(_frontier_cone)
    for _ in range(_K_HOPS):
        _next_cone = set()
        for _n in _frontier_cone:
            for _nb in _radj[_n]:
                if _nb not in _cone:
                    _next_cone.add(_nb)
        _cone         |= _next_cone
        _frontier_cone = _next_cone

    _frontier_ov = {_seed_src, _seed_dst}
    _visited_ov: set = set(_frontier_ov)
    for _ in range(_K_HOPS):
        _next_ov = set()
        for _n in _frontier_ov:
            for _nb in _adj_ov[_n]:
                if _nb not in _visited_ov:
                    _next_ov.add(_nb)
        _visited_ov  |= _next_ov
        _frontier_ov  = _next_ov

    if _CONE_ONLY:
        _visited_c0, _c0_edges, _is_full_c0, _c0_label = set(), [], False, ''
        _G_c0, _pos_c0 = None, None
    else:
        # Cell 0: full-batch BFS from all seed nodes (no node cap)
        _c0_init = set()
        for _i in range(_n_seeds_total):
            _c0_init.add(int(_vb.edge_label_index[0, _i]))
            _c0_init.add(int(_vb.edge_label_index[1, _i]))
        _frontier_c0 = set(_c0_init)
        _visited_c0: set = set(_frontier_c0)
        while _frontier_c0:
            _next_c0 = set()
            for _n in _frontier_c0:
                for _nb in _adj_ov[_n]:
                    if _nb not in _visited_c0:
                        _next_c0.add(_nb)
            _visited_c0 |= _next_c0
            _frontier_c0  = _next_c0
        _c0_edges = [
            (int(_s), int(_d)) for _s, _d in zip(_src_ov, _dst_ov)
            if int(_s) in _visited_c0 and int(_d) in _visited_c0 and int(_s) != int(_d)
        ]
        _is_full_c0 = len(_visited_c0) >= _vb.x.shape[0]
        _c0_label   = 'full batch' if _is_full_c0 else f'{len(_visited_c0)} nodes'
        _G_c0 = nx.DiGraph()
        _G_c0.add_nodes_from(_visited_c0)
        _G_c0.add_edges_from(_c0_edges)
        print(f"  Cell 0: {len(_visited_c0)}/{_vb.x.shape[0]} nodes  ({_c0_label})")
        print("  Computing Cell 0 layout...")
        _pos_c0 = nx.spring_layout(_G_c0, seed=42, k=2, iterations=80)

    _ov_edges = [
        (int(_s), int(_d)) for _s, _d in zip(_src_ov, _dst_ov)
        if int(_s) in _visited_ov and int(_d) in _visited_ov and int(_s) != int(_d)
    ]
    _G_ov = nx.DiGraph()
    _G_ov.add_nodes_from(_visited_ov)
    _G_ov.add_edges_from(_ov_edges)
    print(f"  Cell 1: {len(_visited_ov)} nodes · {len(_ov_edges)} edges")
    print("  Computing Cell 1 layout...")
    _pos_ov = nx.spring_layout(_G_ov, seed=42, k=4, iterations=150)

    _cone_edges = [
        (int(_s), int(_d))
        for _s, _d in zip(_vb.edge_index[0].tolist(), _vb.edge_index[1].tolist())
        if int(_s) in _cone and int(_d) in _cone and int(_s) != int(_d)
    ]
    _G_cone = nx.DiGraph()
    _G_cone.add_nodes_from(_cone)
    _G_cone.add_edges_from(_cone_edges)
    _pos_cone_known = {n: _pos_ov[n] for n in _G_cone.nodes() if n in _pos_ov}
    _pos_cone_miss  = {n for n in _G_cone.nodes() if n not in _pos_ov}
    if _pos_cone_miss:
        _pos_cone = nx.spring_layout(_G_cone, pos=_pos_cone_known,
                                     fixed=list(_pos_cone_known.keys()),
                                     seed=42, k=1.0, iterations=50)
    else:
        _pos_cone = _pos_cone_known
    print(f"  Cell 3: {_G_cone.number_of_nodes()} nodes · {_G_cone.number_of_edges()} edges")

    _batches.append({
        'batch_idx':     _batch_idx,
        'batch_label':   (f'Batch {_batch_idx}, txn {_seed_gid}' if _CONE_ONLY
                          else f'Batch {_bi_enum + 1}'),
        'pa_label':      'Party A',
        'pb_label':      'Party B',
        'n_nodes_batch': _vb.x.shape[0],
        'n_edges_batch': _vb.edge_attr.shape[0],
        'n_seeds_total': _n_seeds_total,
        'seed_gid':      _seed_gid,
        'seed_src':      _seed_src,
        'seed_dst':      _seed_dst,
        'pa':            _pa,
        'pb':            _pb,
        'is_laundering': _is_laundering,
        'node_bank':     _node_bank,
        'pa_nodes':      _pa_nodes,
        'pb_nodes':      _pb_nodes,
        'laund_pairs':   _laund_pairs,
        'cone':          _cone,
        'visited_ov':    _visited_ov,
        'fill':          _fill,
        'visited_c0':    _visited_c0,
        'G_c0':          _G_c0,
        'pos_c0':        _pos_c0,
        'c0_edges':      _c0_edges,
        'is_full_c0':    _is_full_c0,
        'c0_label':      _c0_label,
        'neigh_in_c0':   _visited_ov & _visited_c0,
        'neigh_out_c0':  _visited_ov - _visited_c0,
        'G_ov':          _G_ov,
        'pos_ov':        _pos_ov,
        'ov_edges':      _ov_edges,
        'G_cone':        _G_cone,
        'pos_cone':      _pos_cone,
        'cone_edges':    _cone_edges,
    })

# Assign consistent party labels across batches (order of first appearance).
# Same bank always gets the same letter, so readers can track parties across panels.
_all_banks = []
for bd in _batches:
    for _b in [bd['pa'], bd['pb']]:
        if _b not in _all_banks:
            _all_banks.append(_b)
_bank_labels = {b: f'Party {chr(65 + i)}' for i, b in enumerate(_all_banks)}
for bd in _batches:
    bd['pa_label'] = _bank_labels[bd['pa']]
    bd['pb_label'] = _bank_labels[bd['pb']]

_N = len(_batches)
print(f"\nAll {_N} batches loaded and pre-computed ({time.time() - _t0:.0f}s).")
print("Party label mapping:", {v: k for k, v in _bank_labels.items()})


_CONE_LEGEND = [
    mpatches.Patch(color=_C2_A,    label='Sender bank'),
    mpatches.Patch(color=_C2_B,    label='Receiver bank'),
    mpatches.Patch(color=_C2_BOTH, label='Both banks'),
    mpatches.Patch(color=_C2_NONE, label='Neither bank'),
    mpatches.Patch(facecolor=_C2_SEED, edgecolor=_C2_A, linewidth=1.5, label='Seed sender account'),
    mpatches.Patch(facecolor=_C2_SEED, edgecolor=_C2_B, linewidth=1.5, label='Seed receiver account'),
]


def _draw_cone_panel(ax, bd, label, title_size):
    """One Cell 3 panel: the 2-hop MP cone, accounts coloured by which seed bank sees them."""
    G_cone   = bd['G_cone']
    pos_cone = bd['pos_cone']
    fill     = bd['fill']
    _nc, _ns, _nec, _nlw = [], [], [], []
    for _n in G_cone.nodes():
        if _n == bd['seed_src']:
            _nc.append(_C2_SEED); _ns.append(90)
            _nec.append(_C2_A);   _nlw.append(1.5)
        elif _n == bd['seed_dst']:
            _nc.append(_C2_SEED); _ns.append(90)
            _nec.append(_C2_B);   _nlw.append(1.5)
        else:
            _nc.append(fill(_n)); _ns.append(35)
            _nec.append('#2c3e50'); _nlw.append(0.3)
    nx.draw_networkx_nodes(G_cone, pos_cone, ax=ax,
                           node_color=_nc, node_size=_ns,
                           edgecolors=_nec, linewidths=_nlw)
    nx.draw_networkx_edges(G_cone, pos_cone, ax=ax,
                           edge_color='#5d6d7e', width=0.8,
                           arrows=True, alpha=0.8,
                           connectionstyle='arc3,rad=0.08', arrowsize=8)
    ax.set_title(f'{label}: {G_cone.number_of_nodes()} accounts, '
                 f'{G_cone.number_of_edges()} transactions', fontsize=title_size)
    ax.axis('off')


def _draw_cone_figure(batches, out_path, labels=None):
    """Cell 3 for the paper, one panel per batch side by side.

    Sized for text width (~6.3 in), so the canvas is kept small and fonts large
    enough to stay readable after scaling.
    """
    labels = labels or [bd['batch_label'] for bd in batches]
    n = len(batches)
    fig, axes = plt.subplots(1, n, figsize=(6.5 * n, 6.5))
    if n == 1: axes = [axes]
    for ax, bd, label in zip(axes, batches, labels):
        _draw_cone_panel(ax, bd, label, title_size=17)
    fig.legend(handles=_CONE_LEGEND, loc='lower center', ncol=3, fontsize=15,
               frameon=False, bbox_to_anchor=(0.5, -0.08))
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches='tight', dpi=200)
    plt.close()
    print(f"Saved: {out_path}")


def _draw_cone_overview(batches, out_path, ncols=4, nrows=3):
    """All candidate panels in one multi-page PDF, ncols x nrows per page, for browsing."""
    from matplotlib.backends.backend_pdf import PdfPages
    per_page = ncols * nrows
    with PdfPages(out_path) as pdf:
        for start in range(0, len(batches), per_page):
            fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4.5 * nrows))
            for ax in axes.flat:
                ax.axis('off')
            for ax, bd in zip(axes.flat, batches[start:start + per_page]):
                _draw_cone_panel(ax, bd, bd['batch_label'], title_size=10)
            fig.legend(handles=_CONE_LEGEND, loc='lower center', ncol=6, fontsize=11, frameon=False)
            fig.tight_layout(rect=(0, 0.04, 1, 1))
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Saved: {out_path}")


if _CONE_ONLY:
    _cand_dir = os.path.join(OUTPUT_DIR, 'cone_candidates')
    os.makedirs(_cand_dir, exist_ok=True)
    _by_idx = {bd['batch_idx']: bd for bd in _batches}
    _draw_cone_overview([_by_idx[b] for b in CONE_CANDIDATE_BATCHES],
                        os.path.join(_cand_dir, 'cone_candidates_overview.pdf'))
    _picks = _VIZ_PICKS[_EVAL_MODE]['batch_indices']
    _draw_cone_figure([_by_idx[b] for b in _picks],
                      os.path.join(_cand_dir, f'batch_viz_cell3_mp_cone{OUTPUT_SUFFIX}.pdf'),
                      labels=[f'Batch {k + 1}' for k in range(len(_picks))])
    print(f"\nCone candidates done ({time.time() - _t0:.0f}s): {_cand_dir}")
    sys.exit(0)


# ==============================================================
# ===== CELL 0a: BATCH OVERVIEW ===============================
# ==============================================================

_VIZ_CELL0A = os.path.join(OUTPUT_DIR, f'batch_viz_cell0a{OUTPUT_SUFFIX}.pdf')
fig, axes = plt.subplots(1, _N, figsize=(13 * _N, 14))
if _N == 1: axes = [axes]
for ax, bd in zip(axes, _batches):
    nx.draw_networkx_nodes(bd['G_c0'], bd['pos_c0'], ax=ax,
                           node_color='#3498db', node_size=50,
                           edgecolors='none', linewidths=0, alpha=0.85)
    nx.draw_networkx_edges(bd['G_c0'], bd['pos_c0'], ax=ax,
                           edge_color='#aaaaaa', width=0.7, arrows=True,
                           arrowsize=10, arrowstyle='->', alpha=0.35,
                           connectionstyle='arc3,rad=0.05')
    ax.set_title(
        f'{bd["batch_label"]} — {len(bd["visited_c0"])}/{bd["n_nodes_batch"]} nodes  '
        f'({bd["c0_label"]})\n'
        f'seed {bd["seed_gid"]}: {bd["pa_label"]} → {bd["pb_label"]}  '
        f'(laundering={bd["is_laundering"]})',
        fontsize=17,
    )
    ax.axis('off')
fig.suptitle('Cell 0a: Full batch overview', fontsize=17)
plt.tight_layout()
plt.savefig(_VIZ_CELL0A, bbox_inches='tight', dpi=200)
plt.close()
print(f"Saved: {_VIZ_CELL0A}")


# ==============================================================
# ===== CELL 0b: BATCH WITH K-HOP NEIGHBOURHOOD HIGHLIGHTED ===
# ==============================================================

_VIZ_CELL0B = os.path.join(OUTPUT_DIR, f'batch_viz_cell0b{OUTPUT_SUFFIX}.pdf')
fig, axes = plt.subplots(1, _N, figsize=(13 * _N, 14))
if _N == 1: axes = [axes]
for ax, bd in zip(axes, _batches):
    G_c0     = bd['G_c0']
    pos_c0   = bd['pos_c0']
    vis_ov   = bd['visited_ov']
    seed_src = bd['seed_src']
    seed_dst = bd['seed_dst']
    _bg_nds, _fg_nds = [], []
    _fg_nc, _fg_ns, _fg_nec, _fg_nlw = [], [], [], []
    for _n in G_c0.nodes():
        if _n not in vis_ov:
            _bg_nds.append(_n)
        else:
            _fg_nds.append(_n)
            if _n == seed_src:
                _fg_nc.append(_C2_SEED); _fg_ns.append(280)
                _fg_nec.append(_C2_A);   _fg_nlw.append(2.5)
            elif _n == seed_dst:
                _fg_nc.append(_C2_SEED); _fg_ns.append(280)
                _fg_nec.append(_C2_B);   _fg_nlw.append(2.5)
            else:
                _fg_nc.append('#3498db'); _fg_ns.append(50)
                _fg_nec.append('none');   _fg_nlw.append(0.0)
    _fg_edges = [(s, d) for s, d in G_c0.edges() if s in vis_ov and d in vis_ov]
    _bg_edges = [(s, d) for s, d in G_c0.edges() if s not in vis_ov or d not in vis_ov]
    if _bg_nds:
        nx.draw_networkx_nodes(G_c0, pos_c0, ax=ax, nodelist=_bg_nds,
                               node_color='#d5d8dc', node_size=50,
                               edgecolors='none', linewidths=0, alpha=0.75)
    nx.draw_networkx_nodes(G_c0, pos_c0, ax=ax, nodelist=_fg_nds,
                           node_color=_fg_nc, node_size=_fg_ns,
                           edgecolors=_fg_nec, linewidths=_fg_nlw, alpha=0.95)
    if _bg_edges:
        nx.draw_networkx_edges(G_c0, pos_c0, ax=ax, edgelist=_bg_edges,
                               edge_color='#aaaaaa', width=0.7, arrows=True,
                               arrowsize=10, arrowstyle='->', alpha=0.35,
                               connectionstyle='arc3,rad=0.05')
    if _fg_edges:
        nx.draw_networkx_edges(G_c0, pos_c0, ax=ax, edgelist=_fg_edges,
                               edge_color='#888888', width=0.9, arrows=True,
                               arrowsize=12, arrowstyle='->', alpha=0.5,
                               connectionstyle='arc3,rad=0.05')
    _nin  = len(bd['neigh_in_c0'])
    _nout = len(bd['neigh_out_c0'])
    _miss = f'  ({_nout} neigh. nodes outside BFS)' if _nout else ''
    ax.legend(handles=[
        mpatches.Patch(color='#3498db',  label=f'{_K_HOPS}-hop neighbourhood ({_nin} nodes)'),
        mpatches.Patch(facecolor=_C2_SEED, edgecolor=_C2_A, linewidth=2,
                       label=f'Seed src ({bd["pa_label"]})'),
        mpatches.Patch(facecolor=_C2_SEED, edgecolor=_C2_B, linewidth=2,
                       label=f'Seed dst ({bd["pb_label"]})'),
        mpatches.Patch(color='#d5d8dc', alpha=0.75, label='Rest of batch (greyed)'),
    ], loc='upper right', fontsize=14, handlelength=2, handleheight=1.2)
    ax.set_title(
        f'{bd["batch_label"]} — {_K_HOPS}-hop neighbourhood highlighted{_miss}\n'
        f'seed {bd["seed_gid"]}: {bd["pa_label"]} → {bd["pb_label"]}  '
        f'(laundering={bd["is_laundering"]})',
        fontsize=17,
    )
    ax.axis('off')
fig.suptitle(f'Cell 0b: Batch with {_K_HOPS}-hop neighbourhood highlighted', fontsize=17)
plt.tight_layout()
plt.savefig(_VIZ_CELL0B, bbox_inches='tight', dpi=200)
plt.close()
print(f"Saved: {_VIZ_CELL0B}")


# ==============================================================
# ===== CELL 1: K-HOP NEIGHBOURHOOD OF SEED ==================
# ==============================================================

_VIZ_CELL1 = os.path.join(OUTPUT_DIR, f'batch_viz_cell1_neighborhood{OUTPUT_SUFFIX}.pdf')
fig, axes = plt.subplots(1, _N, figsize=(13 * _N, 14))
if _N == 1: axes = [axes]
for ax, bd in zip(axes, _batches):
    nx.draw_networkx_nodes(bd['G_ov'], bd['pos_ov'], ax=ax,
                           node_color='#3498db', node_size=100,
                           edgecolors='none', linewidths=0, alpha=0.85)
    nx.draw_networkx_edges(bd['G_ov'], bd['pos_ov'], ax=ax,
                           edge_color='#888888', width=1.2, arrows=True,
                           arrowsize=14, arrowstyle='->', alpha=0.5,
                           connectionstyle='arc3,rad=0.05')
    ax.set_title(
        f'{bd["batch_label"]} — {len(bd["visited_ov"])} nodes · {len(bd["ov_edges"])} edges\n'
        f'seed {bd["seed_gid"]}: {bd["pa_label"]} → {bd["pb_label"]}  '
        f'(laundering={bd["is_laundering"]})',
        fontsize=17,
    )
    ax.axis('off')
fig.suptitle(f'Cell 1: {_K_HOPS}-hop undirected neighbourhood of seed', fontsize=17)
plt.tight_layout()
plt.savefig(_VIZ_CELL1, bbox_inches='tight', dpi=200)
plt.close()
print(f"Saved: {_VIZ_CELL1}")


# ==============================================================
# ===== CELL 1b: CONE HIGHLIGHTED IN NEIGHBOURHOOD ============
# ==============================================================

_VIZ_CELL1B = os.path.join(OUTPUT_DIR, f'batch_viz_cell1b_cone_in_neighborhood{OUTPUT_SUFFIX}.pdf')
fig, axes = plt.subplots(1, _N, figsize=(13 * _N, 14))
if _N == 1: axes = [axes]
for ax, bd in zip(axes, _batches):
    G_ov     = bd['G_ov']
    pos_ov   = bd['pos_ov']
    cone     = bd['cone']
    seed_src = bd['seed_src']
    seed_dst = bd['seed_dst']
    _nc, _ns, _nec, _nlw = [], [], [], []
    for _n in G_ov.nodes():
        if _n == seed_src:
            _nc.append(_C2_SEED); _ns.append(280)
            _nec.append(_C2_A);   _nlw.append(2.5)
        elif _n == seed_dst:
            _nc.append(_C2_SEED); _ns.append(280)
            _nec.append(_C2_B);   _nlw.append(2.5)
        elif _n in cone:
            _nc.append(_C1B_CONE); _ns.append(130)
            _nec.append('none');   _nlw.append(0.0)
        else:
            _nc.append('#3498db'); _ns.append(80)
            _nec.append('none');   _nlw.append(0.0)
    _n_in_cone = sum(1 for n in G_ov.nodes() if n in cone and n not in {seed_src, seed_dst})
    nx.draw_networkx_nodes(G_ov, pos_ov, ax=ax,
                           node_color=_nc, node_size=_ns,
                           edgecolors=_nec, linewidths=_nlw, alpha=0.85)
    nx.draw_networkx_edges(G_ov, pos_ov, ax=ax,
                           edge_color='#888888', width=1.2, arrows=True,
                           arrowsize=14, arrowstyle='->', alpha=0.5,
                           connectionstyle='arc3,rad=0.05')
    ax.legend(handles=[
        mpatches.Patch(color=_C1B_CONE, label=f'In {_K_HOPS}-hop MP cone ({_n_in_cone})'),
        mpatches.Patch(color='#3498db', label='Neighbourhood but outside cone'),
        mpatches.Patch(facecolor=_C2_SEED, edgecolor=_C2_A, linewidth=2,
                       label=f'Seed src ({bd["pa_label"]})'),
        mpatches.Patch(facecolor=_C2_SEED, edgecolor=_C2_B, linewidth=2,
                       label=f'Seed dst ({bd["pb_label"]})'),
    ], loc='upper right', fontsize=14, handlelength=2, handleheight=1.2)
    ax.set_title(
        f'{bd["batch_label"]} — {len(bd["visited_ov"])} nodes  ·  cone: {_n_in_cone}\n'
        f'seed {bd["seed_gid"]}: {bd["pa_label"]} → {bd["pb_label"]}  '
        f'(laundering={bd["is_laundering"]})',
        fontsize=17,
    )
    ax.axis('off')
fig.suptitle(f'Cell 1b: {_K_HOPS}-hop neighbourhood — gold = feeds prediction via MP', fontsize=17)
plt.tight_layout()
plt.savefig(_VIZ_CELL1B, bbox_inches='tight', dpi=200)
plt.close()
print(f"Saved: {_VIZ_CELL1B}")


# ==============================================================
# ===== CELL 2: PARTY VISIBILITY ON K-HOP NEIGHBOURHOOD =======
# ==============================================================

_VIZ_CELL2 = os.path.join(OUTPUT_DIR, f'batch_viz_cell2_visibility{OUTPUT_SUFFIX}.pdf')
fig, axes = plt.subplots(1, _N, figsize=(13 * _N, 14))
if _N == 1: axes = [axes]
for ax, bd in zip(axes, _batches):
    G_ov     = bd['G_ov']
    pos_ov   = bd['pos_ov']
    cone     = bd['cone']
    fill     = bd['fill']
    seed_src = bd['seed_src']
    seed_dst = bd['seed_dst']
    _grey_dim = [n for n in G_ov.nodes()
                 if fill(n) == _C2_NONE and n not in cone and n not in {seed_src, seed_dst}]
    _grey_set = set(_grey_dim)
    _p2_nds, _p2_nc, _p2_ns, _p2_nec, _p2_nlw = [], [], [], [], []
    for _n in G_ov.nodes():
        if _n in _grey_set: continue
        _p2_nds.append(_n)
        if _n == seed_src:
            _p2_nc.append(_C2_SEED); _p2_ns.append(280)
            _p2_nec.append(_C2_A);   _p2_nlw.append(2.5)
        elif _n == seed_dst:
            _p2_nc.append(_C2_SEED); _p2_ns.append(280)
            _p2_nec.append(_C2_B);   _p2_nlw.append(2.5)
        elif _n in cone:
            _p2_nc.append(fill(_n)); _p2_ns.append(80)
            _p2_nec.append('#f39c12'); _p2_nlw.append(1.5)
        else:
            _p2_nc.append(fill(_n)); _p2_ns.append(70)
            _p2_nec.append('none');   _p2_nlw.append(0.0)
    if _grey_dim:
        nx.draw_networkx_nodes(G_ov, pos_ov, ax=ax, nodelist=_grey_dim,
                               node_color=_C2_NONE, node_size=50,
                               edgecolors='none', linewidths=0, alpha=0.75)
    nx.draw_networkx_nodes(G_ov, pos_ov, ax=ax, nodelist=_p2_nds,
                           node_color=_p2_nc, node_size=_p2_ns,
                           edgecolors=_p2_nec, linewidths=_p2_nlw, alpha=0.85)
    nx.draw_networkx_edges(G_ov, pos_ov, ax=ax,
                           edge_color='#888888', width=1.2, arrows=True,
                           arrowsize=14, arrowstyle='->', alpha=0.5,
                           connectionstyle='arc3,rad=0.05')
    ax.legend(handles=[
        mpatches.Patch(color=_C2_A,    label=bd["pa_label"]),
        mpatches.Patch(color=_C2_B,    label=bd["pb_label"]),
        mpatches.Patch(color=_C2_BOTH, label='Both parties'),
        mpatches.Patch(color=_C2_NONE, label='Neither party'),
        mpatches.Patch(facecolor='white', edgecolor='#f39c12', linewidth=1.5,
                       label=f'Gold border = in {_K_HOPS}-hop MP cone'),
        mpatches.Patch(facecolor=_C2_SEED, edgecolor=_C2_A, linewidth=2,
                       label=f'Seed src ({bd["pa_label"]})'),
        mpatches.Patch(facecolor=_C2_SEED, edgecolor=_C2_B, linewidth=2,
                       label=f'Seed dst ({bd["pb_label"]})'),
    ], loc='upper right', fontsize=14, handlelength=2, handleheight=1.2)
    ax.set_title(
        f'{bd["batch_label"]} — party visibility\n'
        f'seed {bd["seed_gid"]}: {bd["pa_label"]} → {bd["pb_label"]}  '
        f'(laundering={bd["is_laundering"]})',
        fontsize=17,
    )
    ax.axis('off')
fig.suptitle(f'Cell 2: Party visibility · {_K_HOPS}-hop neighbourhood  '
             f'(gold border = in MP cone · grey dim = neither party)', fontsize=17)
plt.tight_layout()
plt.savefig(_VIZ_CELL2, bbox_inches='tight', dpi=200)
plt.close()
print(f"Saved: {_VIZ_CELL2}")


# ==============================================================
# ===== CELL 3: MP CONE — PARTY COLOURED =====================
# ==============================================================

_VIZ_CELL3 = os.path.join(OUTPUT_DIR, f'batch_viz_cell3_mp_cone{OUTPUT_SUFFIX}.pdf')
_draw_cone_figure(_batches, _VIZ_CELL3)


# ==============================================================
# ===== CELL 3b: PER-PARTY VIEW OF MP CONE (2 × N grid) ======
# ==============================================================

def _cone_layers(G_cone, seed_src, seed_dst, party_nodes, party_color):
    grey = [n for n in G_cone.nodes()
            if n not in party_nodes and n not in {seed_src, seed_dst}]
    vis_nds, vis_nc, vis_ns, vis_nec, vis_nlw = [], [], [], [], []
    for _n in G_cone.nodes():
        if _n not in party_nodes and _n not in {seed_src, seed_dst}:
            continue
        vis_nds.append(_n)
        if _n == seed_src:
            vis_nc.append(_C2_SEED); vis_ns.append(280)
            vis_nec.append(_C2_A);   vis_nlw.append(2.5)
        elif _n == seed_dst:
            vis_nc.append(_C2_SEED); vis_ns.append(280)
            vis_nec.append(_C2_B);   vis_nlw.append(2.5)
        else:
            vis_nc.append(party_color); vis_ns.append(130)
            vis_nec.append('#2c3e50'); vis_nlw.append(0.5)
    return grey, vis_nds, vis_nc, vis_ns, vis_nec, vis_nlw

for _fig_path, _party_name, _nodes_attr, _bank_attr, _party_color in [
    (os.path.join(OUTPUT_DIR, f'batch_viz_cell3b_party_a{OUTPUT_SUFFIX}.pdf'),
     'Party A', 'pa_nodes', 'pa', _C2_A),
    (os.path.join(OUTPUT_DIR, f'batch_viz_cell3b_party_b{OUTPUT_SUFFIX}.pdf'),
     'Party B', 'pb_nodes', 'pb', _C2_B),
]:
    fig, axes = plt.subplots(1, _N, figsize=(13 * _N, 14))
    if _N == 1: axes = [axes]
    for ax, bd in zip(axes, _batches):
        G_cone    = bd['G_cone']
        pos_cone  = bd['pos_cone']
        node_bank = bd['node_bank']
        seed_src  = bd['seed_src']
        seed_dst  = bd['seed_dst']
        p_nodes   = bd[_nodes_attr]
        p_bank    = bd[_bank_attr]

        grey, vis_nds, vis_nc, vis_ns, vis_nec, vis_nlw = _cone_layers(
            G_cone, seed_src, seed_dst, p_nodes, _party_color)
        if grey:
            nx.draw_networkx_nodes(G_cone, pos_cone, ax=ax, nodelist=grey,
                                   node_color=_C2_NONE, node_size=80,
                                   edgecolors='none', linewidths=0, alpha=0.4)
        nx.draw_networkx_nodes(G_cone, pos_cone, ax=ax, nodelist=vis_nds,
                               node_color=vis_nc, node_size=vis_ns,
                               edgecolors=vis_nec, linewidths=vis_nlw, alpha=0.9)
        _obs   = [(s, d) for s, d in G_cone.edges()
                  if node_bank.get(s) == p_bank or node_bank.get(d) == p_bank]
        _unobs = [(s, d) for s, d in G_cone.edges()
                  if node_bank.get(s) != p_bank and node_bank.get(d) != p_bank]
        if _unobs:
            nx.draw_networkx_edges(G_cone, pos_cone, ax=ax, edgelist=_unobs,
                                   edge_color='#5d6d7e', width=0.5,
                                   arrows=True, alpha=0.2,
                                   connectionstyle='arc3,rad=0.08', arrowsize=14)
        if _obs:
            nx.draw_networkx_edges(G_cone, pos_cone, ax=ax, edgelist=_obs,
                                   edge_color='#5d6d7e', width=2.0,
                                   arrows=True, alpha=0.8,
                                   connectionstyle='arc3,rad=0.08', arrowsize=20)
        ax.legend(handles=[
            mpatches.Patch(color=_party_color, label=_party_name),
            mpatches.Patch(color=_C2_NONE,     label='Not observed by this party'),
            mpatches.Patch(facecolor=_C2_SEED, edgecolor=_C2_A, linewidth=2,
                           label=f'Seed src ({bd["pa_label"]})'),
            mpatches.Patch(facecolor=_C2_SEED, edgecolor=_C2_B, linewidth=2,
                           label=f'Seed dst ({bd["pb_label"]})'),
        ], loc='upper right', fontsize=14, handlelength=2, handleheight=1.2)
        ax.set_title(
            f'{bd["batch_label"]} · {_party_name} — '
            f'{len(vis_nds)}/{G_cone.number_of_nodes()} nodes observed  '
            f'({len(grey)} not observed)',
            fontsize=17,
        )
        ax.axis('off')
    fig.suptitle(
        f'Cell 3b: {_party_name} cone view — grey = in cone but party cannot observe',
        fontsize=17,
    )
    plt.tight_layout()
    plt.savefig(_fig_path, bbox_inches='tight', dpi=200)
    plt.close()
    print(f"Saved: {_fig_path}")


# ==============================================================
# ===== CELL 4: LAUNDERING ENRICHMENT IN MP CONE ==============
# ==============================================================

_VIZ_CELL4 = os.path.join(OUTPUT_DIR, f'batch_viz_cell4_laund_cone{OUTPUT_SUFFIX}.pdf')
fig, axes = plt.subplots(1, _N, figsize=(13 * _N, 14))
if _N == 1: axes = [axes]
for ax, bd in zip(axes, _batches):
    G_cone   = bd['G_cone']
    pos_cone = bd['pos_cone']
    fill     = bd['fill']
    seed_src = bd['seed_src']
    seed_dst = bd['seed_dst']
    _nc, _ns, _nec, _nlw = [], [], [], []
    for _n in G_cone.nodes():
        if _n == seed_src:
            _nc.append(_C2_SEED); _ns.append(280)
            _nec.append(_C2_A);   _nlw.append(2.5)
        elif _n == seed_dst:
            _nc.append(_C2_SEED); _ns.append(280)
            _nec.append(_C2_B);   _nlw.append(2.5)
        else:
            _nc.append(fill(_n)); _ns.append(130)
            _nec.append('#2c3e50'); _nlw.append(0.5)
    _ec, _ew, _n_laund = [], [], 0
    for _s, _d in G_cone.edges():
        _is_l = (_s, _d) in bd['laund_pairs']
        if _is_l:
            _ec.append(_C4_LAUND); _ew.append(4.0); _n_laund += 1
        else:
            _ec.append(_C4_LEGIT); _ew.append(1.5)
    print(f"  Batch {bd['batch_idx']} — cone {G_cone.number_of_nodes()} nodes · "
          f"{G_cone.number_of_edges()} edges · laundering pairs: {_n_laund}")
    nx.draw_networkx_nodes(G_cone, pos_cone, ax=ax,
                           node_color=_nc, node_size=_ns,
                           edgecolors=_nec, linewidths=_nlw)
    nx.draw_networkx_edges(G_cone, pos_cone, ax=ax,
                           edge_color=_ec, width=_ew,
                           arrows=True, alpha=0.85,
                           connectionstyle='arc3,rad=0.08', arrowsize=20)
    ax.legend(handles=[
        mpatches.Patch(color=_C2_A,    label=bd["pa_label"]),
        mpatches.Patch(color=_C2_B,    label=bd["pb_label"]),
        mpatches.Patch(color=_C2_BOTH, label='Both parties'),
        mpatches.Patch(color=_C2_NONE, label='Neither party'),
        mpatches.Patch(facecolor=_C2_SEED, edgecolor=_C2_A, linewidth=2,
                       label=f'Seed src ({bd["pa_label"]})'),
        mpatches.Patch(facecolor=_C2_SEED, edgecolor=_C2_B, linewidth=2,
                       label=f'Seed dst ({bd["pb_label"]})'),
        mpatches.Patch(color=_C4_LAUND, label='Laundering edge'),
        mpatches.Patch(color=_C4_LEGIT, label='Legitimate edge'),
    ], loc='upper right', fontsize=14, handlelength=2, handleheight=1.2)
    ax.set_title(
        f'{bd["batch_label"]} — {G_cone.number_of_nodes()} nodes\n'
        f'seed {bd["seed_gid"]}: {bd["pa_label"]} → {bd["pb_label"]}  '
        f'(laundering={bd["is_laundering"]})',
        fontsize=17,
    )
    ax.axis('off')
fig.suptitle(
    f'Cell 4: {_K_HOPS}-hop MP cone — red = edge pair carries ≥1 laundering tx '
    f'(not necessarily same scheme as seed)',
    fontsize=17,
)
plt.tight_layout()
plt.savefig(_VIZ_CELL4, bbox_inches='tight', dpi=200)
plt.close()
print(f"Saved: {_VIZ_CELL4}")


# ==============================================================
# ===== DONE ===================================================
# ==============================================================

print(f"\nAll outputs written to: {HPC_OUTPUT_DIR}")
print("Contents:")
for _f in sorted(os.listdir(HPC_OUTPUT_DIR)):
    _fp = os.path.join(HPC_OUTPUT_DIR, _f)
    print(f"  {_f:50s}  {os.path.getsize(_fp) / 1024:8.1f} KB")
