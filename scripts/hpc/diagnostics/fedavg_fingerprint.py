"""FedAvg reproducibility diagnostic: fingerprint everything that determines a FedAvg run,
up to the moment training starts, and test GPU (non)determinism on the real model and data.

Works with both the March code (commit 784585b) and the current code. It replicates main.py
up to manager.train(), replaces fl_training with a function that records:

  1. parties: train/vali/test bank ids (in order — the order feeds random.sample) and a
     hash of every party's processed data (edge_attr, edge_index, y, pred_indices, x)
  2. initial global model weights and the first party's weights after the broadcast
  3. RNG states (python random, numpy, torch CPU/CUDA) right before training
  4. the bank sample of the first 100 rounds (computed on a copy of the random state)
  5. the first training batch of the first sampled party
  6. GPU determinism: one bank trained twice from an identical state and identical seed
     (one step, and 5 local epochs as in F1) — max weight difference between the two runs;
     the same again with torch.use_deterministic_algorithms(True), if supported

and writes it all to a JSON file, then stops (no training, nothing saved to experiments).

Usage (same flags as the F1 run; repo and output given via environment variables):
  DIAG_REPO=/path/to/repo DIAG_OUT=/path/to/out.json \
      python fedavg_fingerprint.py --fl_algo FedAvg --model GINe ... [--run_id diag_fingerprint]
Compare two outputs with compare_fingerprints.py.
"""
import copy
import hashlib
import json
import os
import random
import sys
import time

REPO = os.environ["DIAG_REPO"]
OUT = os.environ["DIAG_OUT"]
sys.path.insert(0, REPO)
os.chdir(REPO)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import utils  # noqa: E402
from federated_learning.fl_base import Manager  # noqa: E402
import federated_learning.fl_algos  # noqa: E402,F401
import models.gnn_models  # noqa: E402,F401

try:                                   # current code
    import data.fl_data_helpers as dfn
except ImportError:                    # March code
    import data.data_functions as dfn
try:
    from models.gnn_base import batching_masker
except ImportError:
    from models.gnn import batching_masker


class _Done(Exception):
    pass


def h(*objs):
    """md5 over tensors / arrays / plain objects, 16 hex chars."""
    m = hashlib.md5()
    for o in objs:
        if o is None:
            m.update(b"None")
        elif isinstance(o, torch.Tensor):
            t = o.detach().cpu().contiguous()
            m.update(str((t.dtype, tuple(t.shape))).encode())
            m.update(t.numpy().tobytes() if t.dtype != torch.bfloat16 else t.float().numpy().tobytes())
        elif isinstance(o, np.ndarray):
            m.update(str((o.dtype, o.shape)).encode())
            m.update(np.ascontiguousarray(o).tobytes())
        else:
            m.update(repr(o).encode())
    return m.hexdigest()[:16]


def state_hash(state_dict):
    return h(*[state_dict[k] for k in sorted(state_dict)], sorted(state_dict))


def party_data_hash(party):
    parts = []
    for split in ("train_data", "vali_data", "test_data"):
        d = getattr(party, "procs_data", {}).get(split)
        if not d or d.get("df") is None:
            parts.append(f"{split}:none")
            continue
        g = d["df"]
        parts += [split, getattr(g, "edge_attr", None), getattr(g, "edge_index", None),
                  getattr(g, "y", None), getattr(g, "x", None), d.get("pred_indices")]
    return h(*parts)


def max_abs_diff(sd_a, sd_b):
    return max(float((sd_a[k].float() - sd_b[k].float()).abs().max()) for k in sd_a)


def rel_diff(sd_a, sd_b):
    num = sum(float(((sd_a[k].float() - sd_b[k].float()) ** 2).sum()) for k in sd_a)
    den = sum(float((sd_a[k].float() ** 2).sum()) for k in sd_a)
    return (num / den) ** 0.5 if den > 0 else 0.0


def fingerprint(self, laundering_values_vali, laundering_values_test=None, max_workers=None):
    t0 = time.time()
    out = {"repo": REPO, "argv": sys.argv[1:], "torch": torch.__version__,
           "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    try:
        import torch_geometric
        out["torch_geometric"] = torch_geometric.__version__
    except Exception:
        pass

    # --- 3. RNG states right at the start of training (before anything below touches them)
    out["rng"] = {
        "python_random": h(random.getstate()),
        "numpy": h(np.random.get_state()[1], np.random.get_state()[2]),
        "torch_cpu": h(torch.get_rng_state()),
        "torch_cuda": h(*torch.cuda.get_rng_state_all()) if torch.cuda.is_available() else None,
    }
    py_state, np_state = random.getstate(), np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    # --- 1. parties
    vali = getattr(self, "vali_parties", {}) or {}
    test = getattr(self, "test_parties", {}) or {}
    groups = {"train": list(self.parties.keys()), "vali": list(vali.keys()), "test": list(test.keys())}
    out["parties"] = {g: {"n": len(ids), "ids_in_order": h(ids), "ids_sorted": h(sorted(ids))}
                      for g, ids in groups.items()}
    per_party = {}
    for bid, party in self.iter_parties(include_test=True):
        per_party[str(bid)] = party_data_hash(party)
    out["party_data"] = {"n": len(per_party), "all": h(sorted(per_party.items())), "per_party": per_party}
    out["train_sizes"] = h([(str(b), p.procs_data["train_data"]["df"].num_edges) for b, p in self.parties.items()])

    # --- 2. weights
    out["global_weights"] = state_hash(self.global_weights)
    first_bid = groups["train"][0]
    out["first_party_weights"] = state_hash(self.parties[first_bid].model.gnn.state_dict())

    # --- 4. bank sample of the first 100 rounds (copy of the random state)
    all_ids = list(self.parties.keys())
    client_fraction = getattr(self.args["fl_parser"], "client_fraction", 1.0)
    n_sampled = max(1, int(client_fraction * len(all_ids)))
    seq = [random.sample(all_ids, n_sampled) if n_sampled < len(all_ids) else all_ids for _ in range(100)]
    random.setstate(py_state)
    out["sampling"] = {"n_per_round": n_sampled, "rounds_100": h(seq),
                       "round_1": [str(b) for b in seq[0][:20]]}

    # --- 5. first batch of the first sampled party (torch state restored afterwards)
    p0 = self.parties[seq[0][0]]
    p0._setup_train_loader()
    if getattr(p0, "_train_loader", None) is not None:
        batch = next(iter(p0._train_loader))
        out["first_batch"] = {"party": str(seq[0][0]),
                              "hash": h(batch.edge_index, batch.edge_attr, getattr(batch, "n_id", None),
                                        getattr(batch, "e_id", None), getattr(batch, "input_id", None))}
    torch.set_rng_state(torch_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)
    random.setstate(py_state)
    np.random.set_state(np_state)

    # --- 6. determinism test: one bank, identical state + seed, trained twice
    sizes = {b: p.procs_data["train_data"]["df"].num_edges for b, p in self.parties.items()}
    # a bank with a few batches of 8192 (closest to 50k train edges) that trains with batching;
    # fall back to the closest one (full-batch training) if none uses batching
    candidates = sorted(sizes, key=lambda b: abs(sizes[b] - 50_000))
    pid = candidates[0]
    for b in candidates[:200]:
        self.parties[b]._setup_train_loader()
        if getattr(self.parties[b], "_train_loader", None) is not None:
            pid = b
            break
    P = self.parties[pid]
    P._setup_train_loader()
    batched = getattr(P, "_train_loader", None) is not None
    init_w = copy.deepcopy(P.model.gnn.state_dict())
    init_opt = copy.deepcopy(P.model.optimizer.state_dict())
    num_local_epochs = getattr(self.args["fl_parser"], "num_local_epochs", 1)

    def reset(seed=12345):
        P.model.gnn.load_state_dict(init_w)
        P.model.optimizer.load_state_dict(init_opt)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def one_step():
        reset()
        if batched:
            batch = next(iter(P._train_loader))
            mask, _ = batching_masker(batch, P._train_loader_data, P._train_loader, P._train_indices,
                                      add_missing_edges=getattr(P, "_add_missing_edges", True))
            P.model.update_weights(batch, mask)
        else:
            P.model.update_weights_no_batching(P.procs_data["train_data"]["df"])
        return copy.deepcopy(P.model.gnn.state_dict())

    def local_epochs():
        reset()
        P.update_local_weights(num_local_epochs=num_local_epochs)
        return copy.deepcopy(P.model.gnn.state_dict())

    det = {"party": str(pid), "train_edges": int(sizes[pid]), "device": str(P.model.device),
           "batched": batched, "num_local_epochs": num_local_epochs}
    a, b = one_step(), one_step()
    det["one_step"] = {"max_abs_diff": max_abs_diff(a, b), "rel_diff": rel_diff(a, b), "identical": state_hash(a) == state_hash(b)}
    a, b = local_epochs(), local_epochs()
    det["local_epochs"] = {"max_abs_diff": max_abs_diff(a, b), "rel_diff": rel_diff(a, b), "identical": state_hash(a) == state_hash(b)}
    try:
        torch.use_deterministic_algorithms(True)
        a, b = one_step(), one_step()
        det["deterministic_mode_one_step"] = {"max_abs_diff": max_abs_diff(a, b), "identical": state_hash(a) == state_hash(b)}
    except Exception as e:                       # e.g. an op without a deterministic implementation
        det["deterministic_mode_one_step"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
    finally:
        torch.use_deterministic_algorithms(False)
    out["determinism"] = det
    out["seconds"] = round(time.time() - t0, 1)

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[fingerprint] written to {OUT}", flush=True)
    raise _Done()


def main():
    utils.logger_setup()
    parsers, df, scaler_encoders = utils.setup_get_data()
    lv_vali, lv_test = dfn.prep_laundering_dfs(parsers["data_parser"], {"regular_data": copy.deepcopy(df["regular_data"])})
    manager = Manager.get_algo_class(parsers)
    type(manager).fl_training = fingerprint
    tuned_hp = manager.setup_parties(df, parsers, scaler_encoders, lv_vali)
    try:
        manager.train(tuned_hp, lv_vali, lv_test)
    except _Done:
        print("[fingerprint] done (stopped before training)", flush=True)
        return
    raise RuntimeError("fl_training was never called — fingerprint not written")


if __name__ == "__main__":
    main()
