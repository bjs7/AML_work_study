"""Timing breakdown for RestrictedMerge, plus a union-graph check.

Per train batch: loader sampling, party subgraph build, GNN, union-graph build
(CPU), head, other (assembly, batching, transfer), backward with the checkpoint
recompute shown separately; peak GPU memory; extrapolated epoch and full-run time.
Shared machinery lives in benchmark_timing_comparison.py; this file adds the
RestrictedMerge-specific timing hooks.

Union check (--check_union N): on N vali batches, compares every pair's union graph
with its definition, the centralised batch graph filtered to the transactions that
the pair's two banks observe (in their party graphs):
  - edge set     same global edge IDs, each once
  - node set     same accounts, each once
  - endpoints    every edge joins its sender and receiver account
  - features     every edge carries the sending bank's copy (or the only copy)
  - seeds        every seed sits at the reported edge position
It also compares the graph sizes with the earlier seed-only merge (ordered pairs,
only the seed's two accounts joined), which predicts the change in GNN cost.

Usage:
  python scripts/hpc/benchmark/gnn/benchmark_timing_restricted_merge.py \\
      --fl_algo RestrictedMerge --size small --ir HI --ibm_hp --emlps \\
      --batching --batching_mode lazy_link_neighbor --eval_mode system --num_rounds 20 \\
      --n_benchmark_epochs 1 --n_benchmark_batches 30 --check_union 10
"""

import argparse
import time

import torch

import benchmark_timing_comparison as core
import federated_learning.gnn.restricted_merge.forward as _rm_fwd_mod

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument('--check_union', type=int, default=0,
                     help='Check every pair union graph against the filtered centralised batch '
                          'graph on N vali batches, and compare sizes with the seed-only merge')
_parser.add_argument('--check_chunk_sizes', type=int, default=0,
                     help='On N vali batches: check results are identical across PAIR_CHUNK_SIZE '
                          'values (per-graph LayerNorm) and time train fwd+bwd / peak GPU per size')
_parser.add_argument('--chunk_sizes', type=int, nargs='+', default=[16, 64, 256, 1024])
_args, _ = _parser.parse_known_args()

_orig_rm_fwd = _rm_fwd_mod.forward_pass_restricted_merge
_orig_union = _rm_fwd_mod.build_union_graph
_orig_party_view = _rm_fwd_mod.party_view


def _t_rm_fwd(*a, **kw):
    t = core._active_timer
    if t is None: return _orig_rm_fwd(*a, **kw)
    with t.section('forward_total'): return _orig_rm_fwd(*a, **kw)


def _t_union(*a, **kw):
    t = core._active_timer
    if t is None: return _orig_union(*a, **kw)
    with t.section('rm_merge_build'): return _orig_union(*a, **kw)


def _t_party_view(*a, **kw):
    t = core._active_timer
    if t is None: return _orig_party_view(*a, **kw)
    with t.section('rm_merge_build'): return _orig_party_view(*a, **kw)


# The manager calls rm_forward.forward_pass_restricted_merge and the forward pass calls
# the helpers by module-global lookup, so patching the module attributes is enough.
_rm_fwd_mod.forward_pass_restricted_merge = _t_rm_fwd
_rm_fwd_mod.build_union_graph = _t_union
_rm_fwd_mod.party_view = _t_party_view


# ---------------------------------------------------------------------------
# Earlier seed-only merge (ordered pairs; only each seed's two accounts joined,
# other shared accounts and transactions kept twice). Used for the size comparison.
# ---------------------------------------------------------------------------

def _seed_only_size(gdata_a, gdata_b, seed_gids):
    """(nodes, edges) of the earlier seed-only merged graph."""
    if gdata_b is None:
        return gdata_a.x.shape[0], gdata_a.edge_index.shape[1]
    a_gids = gdata_a.edge_attr[:, 0].long()
    b_gids = gdata_b.edge_attr[:, 0].long()
    seeds = torch.as_tensor(sorted(seed_gids))
    a_seeds = set(a_gids[torch.isin(a_gids, seeds)].tolist())
    b_mask = torch.isin(b_gids, seeds)
    b_pos = dict(zip(b_gids[b_mask].tolist(), b_mask.nonzero(as_tuple=True)[0].tolist()))
    shared = [p for g, p in b_pos.items() if g in a_seeds]
    joined = set()
    for pb in shared:
        joined.add(int(gdata_b.edge_index[0, pb])); joined.add(int(gdata_b.edge_index[1, pb]))
    return (gdata_a.x.shape[0] + gdata_b.x.shape[0] - len(joined),
            gdata_a.edge_index.shape[1] + gdata_b.edge_index.shape[1] - len(shared))


def _seed_only_sizes(batch_df, batch_data):
    pairs = {}
    for fb, tb, gid in zip(batch_df['From Bank'].values.astype(int),
                           batch_df['To Bank'].values.astype(int), batch_df.index.values.astype(int)):
        pairs.setdefault((fb, tb), set()).add(int(gid))
    n_graphs = n_nodes = n_edges = 0
    for (a, b), gids in pairs.items():
        ea = batch_data.get(a)
        eb = batch_data.get(b) if b != a else None
        if ea is None:
            ea, eb = eb, None
        if ea is None:
            continue
        nodes, edges = _seed_only_size(ea[1], eb[1] if eb is not None else None, gids)
        n_graphs += 1; n_nodes += nodes; n_edges += edges
    return n_graphs, n_nodes, n_edges


# ---------------------------------------------------------------------------
# Union check
# ---------------------------------------------------------------------------

def run_union_check(manager, n_batches: int):
    from federated_learning.gnn.fedgraph.batching import LAZY_BATCH_KEY
    from federated_learning.gnn.splitfed.batching import process_lazy_batch_splitfed

    mode = 'vali'
    mode_parties = manager.get_parties_for_mode(mode)
    tables = _rm_fwd_mod.edge_tables(manager)
    from_acc, to_acc, from_bank = tables
    party_gids = {b: p.procs_data[f'{mode}_data']['df'].edge_attr[:, 0].long() for b, p in mode_parties.items()}

    mismatches = {}
    n_done = n_pairs = n_two = n_missing_seeds = 0
    old_tot = [0, 0, 0]
    new_tot = [0, 0, 0]
    t_build = 0.0

    def fail(key):
        mismatches[key] = mismatches.get(key, 0) + 1

    for i, batch in enumerate(manager.loaders[mode]):
        if i >= n_batches:
            break
        n_done += 1
        process_lazy_batch_splitfed(manager, mode, batch, mode_parties)
        batch_banks = manager.ctx[mode][LAZY_BATCH_KEY]['batch_parties']
        batch_data = manager.get_batch_data(mode, LAZY_BATCH_KEY, batch_banks)
        batch_df = manager.ctx[mode][LAZY_BATCH_KEY]['batch_labels']
        seeds = torch.as_tensor(batch.edge_label.long())
        batch_gids = torch.cat([batch.edge_attr[:, 0].long(), seeds]).unique()

        g, n, e = _seed_only_sizes(batch_df, batch_data)
        old_tot[0] += g; old_tot[1] += n; old_tot[2] += e

        observed = {}   # bank -> batch edges in the bank's full party graph (definition)

        def observed_by(bank):
            if bank not in observed:
                observed[bank] = batch_gids[torch.isin(batch_gids, party_gids[bank])]
            return observed[bank]

        t0 = time.perf_counter()
        views = {b: _orig_party_view(batch_data[b][1], tables) for b in batch_data}
        unions = []
        for samples, seed_gids, bank_a, bank_b in _rm_fwd_mod._pair_inputs(batch_df, batch_data):
            vb = views[bank_b] if bank_b is not None else None
            unions.append((seed_gids, bank_a, bank_b,
                           _orig_union(views[bank_a], vb, bank_b, seed_gids)))
        t_build += time.perf_counter() - t0

        for seed_gids, bank_a, bank_b, u in unions:
            n_pairs += 1
            n_two += bank_b is not None
            new_tot[0] += 1; new_tot[1] += u.graph.num_nodes; new_tot[2] += u.graph.edge_index.shape[1]

            # Edge set: the batch transactions either bank observes, each once
            exp = observed_by(bank_a) if bank_b is None else \
                torch.cat([observed_by(bank_a), observed_by(bank_b)]).unique()
            if not torch.equal(torch.sort(u.gids).values, exp):
                fail('edge set'); continue
            # Node set: every account of those transactions, each once
            if not torch.equal(torch.sort(u.accounts).values, torch.cat([from_acc[exp], to_acc[exp]]).unique()):
                fail('node set'); continue
            # Endpoints: every edge joins its sender and receiver account
            ei = u.graph.edge_index
            if not (torch.equal(u.accounts[ei[0]], from_acc[u.gids]) and
                    torch.equal(u.accounts[ei[1]], to_acc[u.gids])):
                fail('endpoints'); continue
            # Features: the sending bank's copy when both banks hold the transaction
            va = views[bank_a]
            ga = va.graph
            pos_a = _rm_fwd_mod._lookup(va.gid_sorted, va.gid_order, u.gids)
            if bank_b is None:
                expected = ga.edge_attr[pos_a, 1:]
            else:
                vb = views[bank_b]
                pos_b = _rm_fwd_mod._lookup(vb.gid_sorted, vb.gid_order, u.gids)
                use_b = (pos_b >= 0) & ((pos_a < 0) | (from_bank[u.gids] == bank_b))
                expected = torch.where(use_b.unsqueeze(1), vb.graph.edge_attr[pos_b.clamp(min=0), 1:],
                                       ga.edge_attr[pos_a.clamp(min=0), 1:])
            if not torch.equal(u.graph.edge_attr, expected):
                fail('features'); continue
            # Seeds: at the reported positions
            found = u.seed_pos >= 0
            n_missing_seeds += int((~found).sum())
            if not torch.equal(u.gids[u.seed_pos[found]], seed_gids[found]):
                fail('seed positions')

    passed = n_pairs > 0 and not mismatches
    print(f"\n{'='*74}")
    print(f"  Union-graph check — {'PASS' if passed else 'FAIL'} "
          f"(union == centralised batch graph filtered to the two banks)")
    print(f"  {n_pairs} pair graphs over {n_done} vali batches ({n_two} with two parties), "
          f"{n_missing_seeds} seeds not in their graph")
    print(f"{'='*74}")
    if mismatches:
        print(f"  mismatching pairs by first failed check: {mismatches}")
    d = max(n_done, 1)
    print(f"  per batch               {'seed-only merge':>16}  {'union':>12}  {'change':>8}")
    for label, o, nw in (('graphs', old_tot[0], new_tot[0]), ('nodes', old_tot[1], new_tot[1]),
                         ('edges', old_tot[2], new_tot[2])):
        ch = f"{100 * (nw - o) / o:+.1f}%" if o else 'n/a'
        print(f"  {label:<22}  {o / d:>16,.0f}  {nw / d:>12,.0f}  {ch:>8}")
    print(f"  union build per batch   {t_build / d * 1000:.1f} ms (party views + union graphs, CPU)")
    print(f"{'='*74}\n", flush=True)


CHUNK_REL_TOL = 1e-4


def run_chunk_size_check(manager, n_batches: int, sizes: list[int]):
    """Per-graph LayerNorm makes PAIR_CHUNK_SIZE a pure speed/memory setting:
    embeddings must match across sizes. Also times train forward+backward per size."""
    gnn = manager.model.gnn
    captured = {}
    hook = gnn.mlp.register_forward_hook(lambda m, inp, out: captured.__setitem__('emb', inp[0].detach()))
    original_size = _rm_fwd_mod.PAIR_CHUNK_SIZE
    ref_size = sizes[0]
    stats = {s: {'rel': [], 'time': [], 'peak': 0.0, 'oom': False} for s in sizes}

    batches = []
    for i, item in enumerate(manager._iter_batches('vali', batching=True)):
        if i >= n_batches:
            break
        batch_key, batch_banks, batch_data = item
        # Keep each batch's labels: the lazy loader overwrites ctx between batches.
        batches.append((batch_key, batch_banks, batch_data,
                        manager.ctx['vali'][batch_key]['batch_labels']))

    for batch_key, batch_banks, batch_data, labels_df in batches:
        manager.ctx['vali'][batch_key]['batch_labels'] = labels_df
        ref_emb = None
        for size in sizes:
            st = stats[size]
            if st['oom']:
                continue
            _rm_fwd_mod.PAIR_CHUNK_SIZE = size
            try:
                gnn.eval()
                with torch.no_grad():
                    manager.forward_pass('vali', batch_key, batch_banks, batch_data)
                emb = captured['emb']
                if size == ref_size:
                    ref_emb = emb
                else:
                    nz = ref_emb.norm(dim=1) > 0
                    st['rel'].append(((emb - ref_emb).norm(dim=1)[nz] / ref_emb.norm(dim=1)[nz]).max().item())

                gnn.train()
                manager.optimizer.zero_grad()
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                core._cuda_sync(); t0 = time.perf_counter()
                preds, labels = manager.forward_pass('vali', batch_key, batch_banks, batch_data)
                manager.loss_fn(preds, labels).backward()
                core._cuda_sync(); st['time'].append(time.perf_counter() - t0)
                if torch.cuda.is_available():
                    st['peak'] = max(st['peak'], torch.cuda.max_memory_allocated() / 1e9)
            except torch.OutOfMemoryError:
                st['oom'] = True
                manager.optimizer.zero_grad()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        manager.optimizer.zero_grad()   # no optimizer.step(): the model stays unchanged

    hook.remove()
    _rm_fwd_mod.PAIR_CHUNK_SIZE = original_size
    gnn.eval()

    rels = [r for s in sizes[1:] for r in stats[s]['rel']]
    passed = bool(rels) and max(rels) < CHUNK_REL_TOL
    print(f"\n{'='*74}")
    print(f"  Chunk-size check — {'PASS' if passed else 'FAIL'} "
          f"(embeddings identical across sizes, max rel diff < {CHUNK_REL_TOL:g} vs size {ref_size})")
    print(f"  {len(batches)} vali batches; train forward+backward timed per size (no optimizer step)")
    print(f"{'='*74}")
    print(f"  {'chunk size':>10}  {'max rel diff':>13}  {'fwd+bwd / batch':>16}  {'peak GPU':>9}")
    for s in sizes:
        st = stats[s]
        if st['oom'] and not st['time']:
            print(f"  {s:>10}  {'':>13}  {'OOM':>16}  {'':>9}")
            continue
        rel = '(reference)' if s == ref_size else (f"{max(st['rel']):.2e}" if st['rel'] else 'n/a')
        t = f"{sum(st['time']) / len(st['time']):.2f} s" if st['time'] else 'n/a'
        oom = ' (OOM on some batches)' if st['oom'] else ''
        print(f"  {s:>10}  {rel:>13}  {t:>16}  {st['peak']:>7.1f} GB{oom}")
    print(f"{'='*74}\n", flush=True)


def _after_report(manager, algo):
    if _args.check_union > 0:
        run_union_check(manager, _args.check_union)
    if _args.check_chunk_sizes > 0:
        run_chunk_size_check(manager, _args.check_chunk_sizes, _args.chunk_sizes)


if __name__ == '__main__':
    core.run_benchmark(['RestrictedMerge'], after_report=_after_report)
