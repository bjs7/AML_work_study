"""Forward pass for RestrictedMerge FL (S5, restricted centralised model).

For each bank pair {sender bank, receiver bank} in a batch:
1. Get both parties' lazy batch subgraphs (same restriction as SplitFed).
2. Build their union: one node per account and one copy per transaction.
   Accounts are matched by global account ID, transactions by global edge ID.
   A transaction in both graphs (sent from one of the two banks to the other) is
   kept once, as the sending bank's copy. The seed transaction follows the same rule.
   The result is the centralised batch graph minus the nodes and edges that neither
   bank observes.
3. Run one GNN over all union graphs (chunked, per-graph LayerNorm).
4. Classify using the standard single-view mlp head (not mlp_vert).

The union is symmetric, so seeds sent A→B and B→A share one graph.

Edge features come from the parties' own processed graphs (per-party scaling), as in
SplitFed. Filtering the centralised graph instead would bring in the centralised
model's global scaling as a second difference besides the restricted information.

Experiment motivation
---------------------
SplitFed: 2 independent GNNs (one per party) + mlp_vert (2× embed concatenation)
RestrictedMerge: 1 GNN (per union graph) + mlp (standard embed)

Both see the same restricted information. Comparing them isolates whether
performance differences from full_info stem from restricted information
(hypothesis: yes) or from the two-view concatenation architecture.
"""

from typing import NamedTuple

import torch
from torch.utils.checkpoint import checkpoint
from torch_geometric.data import Data, Batch

# Number of union graphs to process per GPU call. Speed/memory only: LayerNorm
# normalises per graph, so results do not depend on it.
# Smaller = less peak memory; larger = fewer GPU calls. Measured on system data with the
# earlier seed-only merge (H100, fwd+bwd per batch / peak GPU): 16: 10.7 s / 6.3 GB,
# 256: 4.7 s / 13.7 GB, 1024: 4.1 s / 34.9 GB. 256 keeps most of the gain with ample
# memory headroom.
PAIR_CHUNK_SIZE = 256


def _seed_embeddings(gnn, x, edge_attr, edge_index, positions, batch):
    """Run the GNN on one chunk and return only the seed-edge embeddings.
    batch maps each node to its union graph, so LayerNorm normalises per graph
    and results do not depend on PAIR_CHUNK_SIZE."""
    emb = gnn.emed_features(x, edge_attr)
    for layer_idx in range(gnn.num_gnn_layers):
        emb = gnn.apply_gnn_layer(emb['nodes'], emb['edges'], edge_index, layer_idx, batch=batch)
    final = gnn.prep_nodes_edges(emb['nodes'], emb['edges'], edge_index)
    return final[positions]


# ---------------------------------------------------------------------------
# Global ID tables
# ---------------------------------------------------------------------------

def edge_tables(manager):
    """Dense tables indexed by global edge ID: (sender account, receiver account,
    sender bank). Built once from the transaction data and cached on the manager."""
    tables = getattr(manager, 'rm_edge_tables', None)
    if tables is not None:
        return tables
    splits = [manager.data[k] for k in ('train_data', 'vali_data', 'test_data') if k in manager.data]
    n = max(int(df.index.max()) for df in splits) + 1
    from_acc, to_acc, from_bank = (torch.full((n,), -1, dtype=torch.long) for _ in range(3))
    for df in splits:
        gid = torch.as_tensor(df.index.values.astype('int64'))
        from_acc[gid] = torch.as_tensor(df['from_id'].values.astype('int64'))
        to_acc[gid] = torch.as_tensor(df['to_id'].values.astype('int64'))
        from_bank[gid] = torch.as_tensor(df['From Bank'].values.astype('int64'))
    manager.rm_edge_tables = (from_acc, to_acc, from_bank)
    return manager.rm_edge_tables


def _lookup(sorted_vals, order, queries):
    """Position of each query in the unsorted array that sorted_vals/order came from
    (torch.sort), or -1 when absent."""
    if len(sorted_vals) == 0:
        return torch.full_like(queries, -1)
    idx = torch.searchsorted(sorted_vals, queries).clamp_(max=len(sorted_vals) - 1)
    return torch.where(sorted_vals[idx] == queries, order[idx], -1)


class PartyView(NamedTuple):
    """One party's batch subgraph with global IDs, built once per party per batch
    and reused by every pair the party is in."""
    graph: object          # GraphData: x, edge_index (local), edge_attr (col 0 = global edge ID)
    gids: torch.Tensor     # [E] global edge ID per edge
    gid_sorted: torch.Tensor
    gid_order: torch.Tensor
    accounts: torch.Tensor  # [N] global account ID per local node (-1: no incident edge)
    acc_sorted: torch.Tensor
    acc_order: torch.Tensor
    sender_bank: torch.Tensor  # [E] sending bank per edge


def party_view(graph, tables):
    from_acc, to_acc, from_bank = tables
    gids = graph.edge_attr[:, 0].long()
    accounts = torch.full((graph.x.shape[0],), -1, dtype=torch.long)
    accounts[graph.edge_index[0]] = from_acc[gids]
    accounts[graph.edge_index[1]] = to_acc[gids]
    gid_sorted, gid_order = torch.sort(gids)
    acc_sorted, acc_order = torch.sort(accounts)
    return PartyView(graph, gids, gid_sorted, gid_order, accounts, acc_sorted, acc_order,
                     from_bank[gids])


# ---------------------------------------------------------------------------
# Union graph
# ---------------------------------------------------------------------------

class UnionGraph(NamedTuple):
    graph: Data              # for the GNN (global-ID column stripped)
    seed_pos: torch.Tensor   # [S] edge position of each pair seed in graph, -1 if absent
    gids: torch.Tensor       # [E'] global edge ID per edge of graph
    accounts: torch.Tensor   # [N'] global account ID per node of graph


def build_union_graph(view_a, view_b, bank_b, pair_seed_gids):
    """Union of two party batch subgraphs: one node per account, one copy per transaction.

    Args:
        view_a: PartyView of bank A.
        view_b: PartyView of bank B, or None (intra-bank pair, or B has no data).
        bank_b: bank ID of B (unused when view_b is None).
        pair_seed_gids: [S] global edge IDs of the pair's seeds.
    """
    if view_b is None:
        ga = view_a.graph
        graph = Data(x=ga.x, edge_index=ga.edge_index, edge_attr=ga.edge_attr[:, 1:],
                     num_nodes=ga.x.shape[0])
        return UnionGraph(graph, _lookup(view_a.gid_sorted, view_a.gid_order, pair_seed_gids),
                          view_a.gids, view_a.accounts)

    # The union is symmetric. A is the larger graph and is copied whole; only the
    # smaller B is looked up and filtered, so a hub bank's subgraph is not scanned
    # again for every pair it is in.
    swap = len(view_b.gids) > len(view_a.gids)
    if swap:
        view_a, view_b = view_b, view_a
    ga, gb = view_a.graph, view_b.graph
    n_a, e_a = ga.x.shape[0], ga.edge_index.shape[1]

    # Nodes: B's accounts already in A map to A's node; the rest are appended.
    b_to_merged = _lookup(view_a.acc_sorted, view_a.acc_order, view_b.accounts)
    b_to_merged[view_b.accounts < 0] = -1
    new_b = (b_to_merged < 0).nonzero(as_tuple=True)[0]
    b_to_merged[new_b] = torch.arange(n_a, n_a + len(new_b), dtype=torch.long)

    # Edges: a transaction in both graphs (sent from one of the two banks to the other)
    # is kept once, at A's position. Both copies join the same two accounts, so only
    # the features depend on the copy: the sending bank's.
    b_pos_in_a = _lookup(view_a.gid_sorted, view_a.gid_order, view_b.gids)
    b_in_a = b_pos_in_a >= 0
    keep_b = ~b_in_a
    # bank_b names the B graph unless swapped, in which case it names the A graph.
    sent_by_b = (view_b.sender_bank != bank_b) if swap else (view_b.sender_bank == bank_b)
    use_b_copy = b_in_a & sent_by_b

    edge_attr = torch.cat([ga.edge_attr[:, 1:], gb.edge_attr[keep_b, 1:]], dim=0)
    edge_attr[b_pos_in_a[use_b_copy]] = gb.edge_attr[use_b_copy, 1:]
    graph = Data(
        x=torch.cat([ga.x, gb.x[new_b]], dim=0),
        edge_index=torch.cat([ga.edge_index, b_to_merged[gb.edge_index[:, keep_b]]], dim=1),
        edge_attr=edge_attr,
        num_nodes=n_a + len(new_b),
    )

    # Seed positions: A's position, else after A's edges at the rank among B's kept edges.
    # A pair's seeds are transactions between its two banks, so normally all are in A.
    seed_pos = _lookup(view_a.gid_sorted, view_a.gid_order, pair_seed_gids)
    if (seed_pos < 0).any():
        pos_b = _lookup(view_b.gid_sorted, view_b.gid_order, pair_seed_gids)
        rank_b = torch.cumsum(keep_b, 0) - 1 + e_a
        seed_pos = torch.where(seed_pos >= 0, seed_pos,
                               torch.where(pos_b >= 0, rank_b[pos_b.clamp(min=0)], -1))

    return UnionGraph(graph, seed_pos,
                      torch.cat([view_a.gids, view_b.gids[keep_b]]),
                      torch.cat([view_a.accounts, view_b.accounts[new_b]]))


def _pair_inputs(batch_df, batch_data):
    """Group batch seeds by unordered bank pair {From Bank, To Bank}.

    Yields (sample_positions, seed_gids, bank_a, bank_b or None) per pair. Intra-bank
    pairs and pairs where only one bank has data yield bank_b None; bank_a always has data.
    """
    from_banks = batch_df['From Bank'].values.astype(int)
    to_banks = batch_df['To Bank'].values.astype(int)
    seed_gids = batch_df.index.values.astype('int64')

    pair_to_samples = {}
    for i, (fb, tb) in enumerate(zip(from_banks, to_banks)):
        pair_to_samples.setdefault((min(fb, tb), max(fb, tb)), []).append(i)

    for (bank_a, bank_b), samples in pair_to_samples.items():
        has_a, has_b = bank_a in batch_data, bank_b in batch_data and bank_b != bank_a
        if not has_a:
            if not has_b:
                continue
            bank_a, has_b = bank_b, False
        samples = torch.tensor(samples, dtype=torch.long)
        yield samples, torch.as_tensor(seed_gids[samples.numpy()]), bank_a, (bank_b if has_b else None)


def forward_pass_restricted_merge(manager, mode, batch_num, batch_banks, batch_data):
    """Union-graph forward pass for RestrictedMerge.

    Groups batch seeds by bank pair, builds each pair's union graph, runs the GNN
    over all union graphs (chunked) and classifies with the standard mlp head.

    Args:
        manager: FLGNNManagerRestrictedMerge instance.
        mode: 'train', 'vali', or 'test'.
        batch_num: Batch key (typically LAZY_BATCH_KEY).
        batch_banks: List of bank IDs active in this batch.
        batch_data: {bank_id: (party, GraphData)}.

    Returns:
        preds_tensor: [n_samples, n_classes] logits.
        true_y_tensor: [n_samples] ground-truth labels.
    """
    device = manager.device
    batch_df = manager.ctx[mode][batch_num]['batch_labels']
    true_y = batch_df['Is Laundering'].values
    n_samples = len(batch_df)
    tables = edge_tables(manager)

    views = {}   # bank -> PartyView, shared by every pair the bank is in

    def view_of(bank):
        if bank not in views:
            views[bank] = party_view(batch_data[bank][1], tables)
        return views[bank]

    # Build one union graph per pair; record which seeds it holds and where
    graphs, graph_samples, graph_positions = [], [], []
    for samples, seed_gids, bank_a, bank_b in _pair_inputs(batch_df, batch_data):
        union = build_union_graph(view_of(bank_a), view_of(bank_b) if bank_b is not None else None,
                                  bank_b, seed_gids)
        found = union.seed_pos >= 0
        graphs.append(union.graph)
        graph_samples.append(samples[found])
        graph_positions.append(union.seed_pos[found])

    if not graphs:
        preds = torch.zeros(n_samples, 2, device=device)
        return preds, torch.tensor(true_y, dtype=torch.long, device=device)

    gnn = manager.model.gnn
    sample_embeds = torch.zeros(n_samples, 3 * gnn.n_hidden, device=device)

    # Chunked + checkpointed: activations of all chunks would otherwise be held
    # until backward (union graphs repeat hub-bank subgraphs across pairs).
    # Each chunk keeps only its seed embeddings and is recomputed during backward.
    chunk_sample_idx, chunk_embs = [], []
    for start in range(0, len(graphs), PAIR_CHUNK_SIZE):
        chunk = range(start, min(start + PAIR_CHUNK_SIZE, len(graphs)))
        samples, positions, offset = [], [], 0
        for j in chunk:
            samples.append(graph_samples[j])
            positions.append(graph_positions[j] + offset)
            offset += graphs[j].edge_index.shape[1]
        samples = torch.cat(samples)
        if len(samples) == 0:
            continue

        combined = Batch.from_data_list([graphs[j] for j in chunk]).to(device)
        pos = torch.cat(positions).to(device)
        args = (gnn, combined.x, combined.edge_attr, combined.edge_index, pos, combined.batch)
        if torch.is_grad_enabled():
            emb = checkpoint(_seed_embeddings, *args, use_reentrant=False)
        else:
            emb = _seed_embeddings(*args)
        chunk_sample_idx.append(samples.to(device))
        chunk_embs.append(emb)

    if chunk_embs:
        sample_embeds = sample_embeds.index_put(
            (torch.cat(chunk_sample_idx),), torch.cat(chunk_embs))

    preds_tensor = gnn.mlp(sample_embeds)
    true_y_tensor = torch.tensor(true_y, dtype=torch.long, device=device)
    return preds_tensor, true_y_tensor
