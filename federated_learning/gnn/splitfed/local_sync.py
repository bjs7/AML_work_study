"""SplitFed with periodic weight synchronisation (--sync_every k).

Default SplitFed shares one GNN between all parties, which amounts to syncing the
party-side weights after every batch. Here each party trains its own copy between
syncs, as banks would in a deployment:

  * every training batch, each participating party computes its embeddings with its
    own GNN weights and takes an Adam step on them with its own, persistent Adam
    state; the manager's mlp_vert is updated every batch as usual;
  * every k batches, and at the end of every epoch, the manager FedAvg-averages the
    copies of the parties active since the last sync (weighted by their number of
    seed transactions) into the global GNN; those copies are then dropped and the
    parties continue from the global weights.

Parties without a local copy use the global GNN, so validation, test and the saved
model always use the single global GNN (and the fast batched path).

Storage (on the model's device): local copies, Adam first/second moments and step
counts, one row per party of the training mode.
"""

import torch
from torch import nn
from torch.func import functional_call

HEAD_PREFIXES = ('mlp.', 'mlp_vert.')   # manager-side classifier heads, not party weights


class _PartyEmbeddings(nn.Module):
    """Wraps the GNN so functional_call can run its embedding steps with party weights."""

    def __init__(self, gnn):
        super().__init__()
        self.gnn = gnn

    def forward(self, x, edge_index, edge_attr):
        emb = self.gnn.emed_features(x, edge_attr)
        for layer_idx in range(self.gnn.num_gnn_layers):
            emb = self.gnn.apply_gnn_layer(emb['nodes'], emb['edges'], edge_index, layer_idx)
        return self.gnn.prep_nodes_edges(emb['nodes'], emb['edges'], edge_index)


class LocalPartySync:

    def __init__(self, gnn, bank_ids, lr, sync_every, betas=(0.9, 0.999), eps=1e-8):
        self.gnn = gnn
        self.wrapper = _PartyEmbeddings(gnn)
        self.sync_every = sync_every
        self.lr, (self.beta1, self.beta2), self.eps = lr, betas, eps
        self.names = [n for n, _ in gnn.named_parameters() if not n.startswith(HEAD_PREFIXES)]
        self.global_params = {n: p for n, p in gnn.named_parameters() if n in self.names}
        device = next(gnn.parameters()).device

        self.row = {int(b): i for i, b in enumerate(bank_ids)}
        n_rows = len(self.row)
        self.local = {n: torch.zeros((n_rows, *p.shape), device=device) for n, p in self.global_params.items()}
        self.exp_avg = {n: torch.zeros_like(t) for n, t in self.local.items()}
        self.exp_avg_sq = {n: torch.zeros_like(t) for n, t in self.local.items()}
        self.steps = torch.zeros(n_rows, device=device)
        self.has_local = torch.zeros(n_rows, dtype=torch.bool, device=device)
        self.n_seeds = torch.zeros(n_rows, device=device)
        self.batches_since_sync = 0

        self._rows = None      # rows of the current batch's parties
        self._leaves = None    # {name: [P, *shape]} party weights of the current batch (require grad)

    # ----- per batch ---------------------------------------------------------

    def prepare_batch(self, batch_banks):
        """Gather each batch party's current weights (local copy, else global) as leaves."""
        device = self.steps.device
        self._rows = torch.tensor([self.row[int(b)] for b in batch_banks], dtype=torch.long, device=device)
        has_local = self.has_local[self._rows]
        self._leaves = {}
        for n in self.names:
            g = self.global_params[n].detach()
            mask = has_local.view(-1, *([1] * g.dim()))
            current = torch.where(mask, self.local[n][self._rows], g.unsqueeze(0).expand(len(self._rows), *g.shape))
            self._leaves[n] = current.clone().requires_grad_(True)

    def party_embeddings(self, i, x, edge_index, edge_attr):
        """Final edge embeddings of batch party i, computed with its own weights."""
        params = {f'gnn.{n}': self._leaves[n][i] for n in self.names}
        return functional_call(self.wrapper, params, (x, edge_index, edge_attr))

    @torch.no_grad()
    def step(self, batch_labels, batch_banks):
        """Adam step per party on its own copy (vectorised over parties), then sync if due."""
        rows = self._rows
        t = self.steps[rows] + 1
        bc1 = 1 - self.beta1 ** t
        bc2 = 1 - self.beta2 ** t
        for n in self.names:
            grad = self._leaves[n].grad
            if grad is None:
                grad = torch.zeros_like(self._leaves[n])
            shape = (-1, *([1] * (grad.dim() - 1)))
            m = self.exp_avg[n][rows].mul_(self.beta1).add_(grad, alpha=1 - self.beta1)
            v = self.exp_avg_sq[n][rows].mul_(self.beta2).addcmul_(grad, grad, value=1 - self.beta2)
            denom = (v / bc2.view(shape)).sqrt_().add_(self.eps)
            self.local[n][rows] = self._leaves[n] - self.lr * (m / bc1.view(shape)) / denom
            self.exp_avg[n][rows] = m
            self.exp_avg_sq[n][rows] = v
        self.steps[rows] = t
        self.has_local[rows] = True

        counts = {int(b): 0 for b in batch_banks}
        for fb, tb in zip(batch_labels['From Bank'].values, batch_labels['To Bank'].values):
            for b in {int(fb), int(tb)}:
                if b in counts:
                    counts[b] += 1
        self.n_seeds[rows] += torch.tensor([counts[int(b)] for b in batch_banks],
                                           dtype=self.n_seeds.dtype, device=self.n_seeds.device)
        self._leaves = None

        self.batches_since_sync += 1
        if self.batches_since_sync >= self.sync_every:
            self.sync()

    @torch.no_grad()
    def sync(self):
        """FedAvg of the active parties' copies into the global GNN (weights: seed counts)."""
        active = self.has_local.nonzero(as_tuple=True)[0]
        if len(active) > 0:
            w = self.n_seeds[active]
            w = w / w.sum()
            for n in self.names:
                shape = (-1, *([1] * self.global_params[n].dim()))
                self.global_params[n].copy_((self.local[n][active] * w.view(shape)).sum(0))
        self.has_local.zero_()
        self.n_seeds.zero_()
        self.batches_since_sync = 0
