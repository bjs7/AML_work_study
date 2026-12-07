"""Compare two fedavg_fingerprint.py outputs (e.g. March code vs current code).

Usage: python compare_fingerprints.py march.json current.json
"""
import json
import sys

a_path, b_path = sys.argv[1], sys.argv[2]
A, B = json.load(open(a_path)), json.load(open(b_path))


def row(name, va, vb):
    same = "SAME" if va == vb else "DIFFERENT"
    print(f"{name:34s} {same:10s} {str(va)[:24]:26s} {str(vb)[:24]}")


print(f"{'':34s} {'':10s} {a_path[-26:]:26s} {b_path[-26:]}")
for k in ("torch", "torch_geometric", "cuda", "cudnn", "gpu"):
    row(k, A.get(k), B.get(k))
for g in ("train", "vali", "test"):
    for k in ("n", "ids_in_order", "ids_sorted"):
        row(f"parties.{g}.{k}", A["parties"][g][k], B["parties"][g][k])
row("party_data.n", A["party_data"]["n"], B["party_data"]["n"])
row("party_data.all", A["party_data"]["all"], B["party_data"]["all"])
row("train_sizes", A["train_sizes"], B["train_sizes"])
row("global_weights (initial)", A["global_weights"], B["global_weights"])
row("first_party_weights", A["first_party_weights"], B["first_party_weights"])
for k in A["rng"]:
    row(f"rng.{k}", A["rng"][k], B["rng"].get(k))
row("sampling.rounds_100", A["sampling"]["rounds_100"], B["sampling"]["rounds_100"])
row("first_batch", A.get("first_batch", {}).get("hash"), B.get("first_batch", {}).get("hash"))

pa, pb = A["party_data"]["per_party"], B["party_data"]["per_party"]
diff = [k for k in set(pa) | set(pb) if pa.get(k) != pb.get(k)]
print(f"\nparties with different data: {len(diff)}" + (f"  e.g. {sorted(diff)[:10]}" if diff else ""))

print("\nGPU determinism (same bank, same initial state and seed, trained twice):")
for name, F in (("A", A), ("B", B)):
    d = F["determinism"]
    print(f"  {name}: party {d['party']} ({d['train_edges']} train edges, {d['device']})")
    for k in ("one_step", "local_epochs", "deterministic_mode_one_step"):
        print(f"     {k:28s} {d.get(k)}")
