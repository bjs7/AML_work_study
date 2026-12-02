"""Federated GNN Manager - coordinates training across all parties with weight aggregation."""

import copy
import json
import time
import random
import utils
from inference import metrics
import inference as flin
from data.relevant_banks import load_relevant_banks, apply_bank_filter
from .communication import GNNCommunicationMixin
from .manager_mixin import GNNMixinManager
from federated_learning.hp_tuning import ibm_gnn
import logging
from sklearn.metrics import f1_score
from federated_learning.parallel import parallel_party_execute
from models.gnn_base import add_arange_ids
import pandas as pd
import numpy as np
import torch
from .fedgraph import setup, forward, training_utils
from .fedgraph.batching import process_lazy_batch, LAZY_BATCH_KEY
from .splitfed import setup as simple_setup, forward as simple_forward
from .splitfed.batching import process_lazy_batch_splitfed
from .splitfed.local_sync import LocalPartySync
from .restricted_merge import forward as rm_forward

logger = logging.getLogger(__name__)


class FLGNNManagerFedGraph(GNNCommunicationMixin, GNNMixinManager):
    """FedGraph Federated Learning Manager.

    Coordinates training across parties using embedding exchange rather than
    weight aggregation. All parties share a single model and exchange
    embeddings for cross-bank transactions.
    """

    def set_manager_data(self, reg_df, mode):
        # vali_data and test_data are cumulative (train+vali and train+vali+test).
        # Vertical FL setup uses the full cumulative DataFrame to locate cross-bank
        # intersections; self.indices carries the mode-specific slice within each.
        train = reg_df['train_data']['x']
        vali = reg_df['vali_data']['x']
        test = reg_df['test_data']['x']
        train_vali = pd.concat([train, vali])

        if mode == 'tuning':
            self.data = {'train_data': train, 'vali_data': train_vali}
            self.indices = {
                'train': train.index,
                'vali': train_vali.index[train.shape[0]:]
            }
        else:
            self.data = {'train_data': train, 'vali_data': train_vali, 'test_data': pd.concat([train_vali, test])}
            self.indices = {
                'train': train.index,
                'vali': train_vali.index[train.shape[0]:],
                'test': pd.concat([train_vali, test]).index[train_vali.shape[0]:]
            }

    def add_parties_prep_data(self, mode, df, parsers, scaler_encoders):

        self.set_manager_data(df['regular_data'], mode)
        self.graph = df['graph_data']

        if parsers['data_parser'].eval_mode == 'comparable':
            train_banks = load_relevant_banks(parsers['data_parser']).get('individual').get('banks')
            vali_banks, test_banks = train_banks, train_banks
        else:
            fedgraph_banks = load_relevant_banks(parsers['data_parser']).get('FedGraph')
            train_banks = fedgraph_banks['train_banks']
            vali_banks = fedgraph_banks['vali_banks']
            test_banks = fedgraph_banks['test_banks'] if mode == 'training' else None
        
        for banks, bank_type in zip([train_banks, vali_banks, test_banks], ['train', 'vali', 'test']):
            if banks is not None:  # None = tuning mode (skip test); [] = no new exclusive banks but still run superset merge
                utils.add_banks_to_manager(self.args, banks, self, df, scaler_encoders, bank_type=bank_type)

        self.set_mode(mode)
        parties = self.test_parties if mode == 'training' else self.vali_parties
        verbose = getattr(self, 'verbose_setup', False)
        n_parties = len(parties)
        for i, (bank_id, party) in enumerate(parties.items()):
            if verbose:
                import time as _time
                _t = _time.perf_counter()
            party.prep_data()
            if verbose:
                elapsed = _time.perf_counter() - _t
                print(f"  [prep_data] party {i + 1}/{n_parties} (bank {bank_id}) — {elapsed:.1f}s", flush=True)

    def setup_parties(self, df, parsers, scaler_encoders, laundering_values):
        """Setup parties for vertical FL.

        Args:
            df: DataFrame with graph and regular data
            parsers: Parser dict with data_parser, gnn_parser, fl_parser
            scaler_encoders: Scaler/encoder objects for data preprocessing
            laundering_values: Laundering values DataFrame for evaluation
        """


        add_arange_ids([df['graph_data']['train_data']['df'], 
                        df['graph_data']['vali_data']['df'],
                        df['graph_data']['test_data']['df']])

        if not self.args['data_parser'].ibm_hp:
            self.add_parties_prep_data('tuning', df, parsers, scaler_encoders)
            
        tuned_hp, _ = self.tuning(laundering_values)

        self.add_parties_prep_data('training', df, parsers, scaler_encoders)

        return tuned_hp
    
    def tuning(self, laundering_values):

        # --------------------------------

        return ibm_gnn, None

        #if self.args['data_parser'].ibm_hp:
        #    return ibm_gnn, None
        #self.set_mode('tuning')
        #for bank_id, party in self.parties.items():
        #    party.prep_data()
        #return 0 #self._gnn_tuning(laundering_values)

    def setup(self, batching=True, batching_mode='neighbor_sample'):
        """Set up FedGraph training structures (intersects, mappings, batches).

        Args:
            batching: Whether to use batching (True) or process all data at once (False)
            batching_mode: 'neighbor_sample' | 'simple' | 'link_neighbor'
        """
        setup.setup_fedgraph(self, batching=batching, batching_mode=batching_mode)

    def _prep_parties_data(self):
        pass  # Parties already prepped in add_parties_prep_data()

    def setup_model(self, hyperparameters, laundering_values):
        """Initialize the shared model and optimizer.

        Args:
            hyperparameters: Model hyperparameters dict
            laundering_values: Laundering values for evaluation
        """

        # Set device
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # Initialize model on first party and share with all
        first_bank_id = next(iter(self.parties))
        self.init_models(hyperparams=hyperparameters, bank_id=first_bank_id)
        all_parties = self.test_parties if self.mode == 'training' else self.vali_parties
        for bank_id, party in all_parties.items():
            if bank_id == first_bank_id:
                continue
            party.model = self.parties[first_bank_id].model
        self.model = self.parties[first_bank_id].model

        # Move model to device (all parties share this same model reference)
        self.model.gnn.to(self.device)

        self.optimizer = torch.optim.Adam(
            self.model.gnn.parameters(),
            lr=hyperparameters.get('learning_rate')
        )
        self.loss_fn = torch.nn.CrossEntropyLoss(
            weight=torch.FloatTensor([
                hyperparameters.get('w_ce1'),
                hyperparameters.get('w_ce2')
            ]).to(self.device)
        )

        return hyperparameters

    def get_batch_data(self, mode, batch_num=None, batch_banks=None):
        """Get batch data for a given mode and batch."""
        return forward.get_batch_data(self, mode, batch_num, batch_banks)

    def forward_pass(self, mode, batch_num, batch_banks, batch_data):
        """Execute forward pass with embedding exchange."""
        return forward.forward_pass(self, mode, batch_num, batch_banks, batch_data)
    
    def _train(self, hyperparameters, laundering_values_vali, laundering_values_test):
        batching_mode = getattr(self.args['data_parser'], 'batching_mode', 'neighbor_sample')
        self.setup(batching=self.args['data_parser'].batching, batching_mode=batching_mode)
        self.setup_model(hyperparameters, laundering_values_test)
        return self._vertical_train_loop(laundering_values_test, batching=self.args['data_parser'].batching)

    def _iter_batches(self, mode, batching, precomputed_batch_data=None):
        """Yield (batch_key, batch_banks, batch_data) for any batching mode.

        Handles lazy (LinkNeighborLoader per batch), pre-computed batching,
        and non-batching uniformly so training and eval loops stay clean.
        """
        if hasattr(self, 'loaders') and mode in self.loaders:
            mode_parties = self.get_parties_for_mode(mode)
            for batch in self.loaders[mode]:
                process_lazy_batch(self, mode, batch, mode_parties)
                batch_banks = self.ctx[mode][LAZY_BATCH_KEY]['batch_parties']
                batch_data = self.get_batch_data(mode, LAZY_BATCH_KEY, batch_banks)
                yield LAZY_BATCH_KEY, batch_banks, batch_data
        elif batching:
            for batch_num in range(self.ctx[mode]['num_batches']):
                batch_banks = self.ctx[mode][batch_num]['batch_parties']
                batch_data = self.get_batch_data(mode, batch_num, batch_banks)
                yield batch_num, batch_banks, batch_data
        else:
            batch_banks = self.ctx[mode][None]['batch_parties']
            yield None, batch_banks, precomputed_batch_data

    def _forward_eval(self, mode, batching, precomputed_batch_data=None):
        """Run a forward pass on vali or test mode and return preds/labels.

        Also stores self._last_eval_global_ids: the ordered list of global
        transaction IDs that were actually evaluated (may be a subset of all
        mode transactions when the mode_party_set filter drops some seeds, e.g.
        in --testing mode with comparable eval).
        """
        all_preds, all_labels = [], []
        all_global_ids = []

        with torch.no_grad():
            for batch_key, batch_banks, batch_data in \
                    self._iter_batches(mode, batching, precomputed_batch_data):
                preds, labels = self.forward_pass(mode, batch_key, batch_banks, batch_data)
                all_preds.append(preds)
                all_labels.append(labels)
                all_global_ids.extend(self.ctx[mode][batch_key]['batch_labels'].index.tolist())

        self._last_eval_global_ids = all_global_ids
        return training_utils.prep_eval_preds_labels(all_labels, all_preds)

    def _vertical_train_loop(self, laundering_values, epochs=None, batching=True):
        """Epoch training loop for vertical FL.

        Called by _train (and by FedAvgSplit._train for Phase 2). Not intended
        to be called directly from main.py — use the GNNMixinManager.train
        outer seed loop instead.

        Args:
            laundering_values: Test laundering values for final evaluation
            epochs: Number of training epochs (uses config default if None)
            batching: Whether to use batching

        Returns:
            Dict with best model state and metrics
        """
        if epochs is None:
            if self.args['data_parser'].testing:
                epochs = 2
            else:
                epochs = self.args['fl_parser'].num_rounds

        profile = getattr(self.args['fl_parser'], 'profile_timing', False)
        _sync = (lambda: torch.cuda.synchronize()) if (profile and torch.cuda.is_available()) else (lambda: None)
        timing_batches: list[dict] = []
        timing_epochs:  list[dict] = []

        best_f1 = -1
        best_model_state = None

        # Pre-generate batch data for non-batching mode
        if not batching:
            batch_data_train = self.get_batch_data('train')
            batch_data_vali = self.get_batch_data('vali')

        for epoch in range(epochs):

            if profile:
                t_epoch = time.perf_counter()

            # Training phase
            self.model.gnn.train()
            train_loss = 0
            all_preds, all_labels = [], []
            n_batches_this_epoch = 0

            for batch_key, batch_banks, batch_data in \
                    self._iter_batches('train', batching, batch_data_train if not batching else None):
                self.optimizer.zero_grad()

                if profile:
                    _sync(); t_fwd = time.perf_counter()
                preds, labels = self.forward_pass('train', batch_key, batch_banks, batch_data)
                if profile:
                    _sync(); dt_fwd = time.perf_counter() - t_fwd

                all_preds.append(preds)
                all_labels.append(labels)
                loss = self.loss_fn(preds, labels)

                if profile:
                    _sync(); t_bwd = time.perf_counter()
                loss.backward()
                if profile:
                    _sync(); dt_bwd = time.perf_counter() - t_bwd
                    t_opt = time.perf_counter()
                self.optimizer.step()
                local_sync = getattr(self, 'local_sync', None)
                if local_sync is not None:   # --sync_every: party Adam steps, FedAvg when due
                    local_sync.step(self.ctx['train'][batch_key]['batch_labels'], batch_banks)
                if profile:
                    _sync(); dt_opt = time.perf_counter() - t_opt
                    timing_batches.append({
                        'epoch': epoch,
                        'n_parties': len(batch_banks),
                        'forward_s':   round(dt_fwd, 6),
                        'backward_s':  round(dt_bwd, 6),
                        'optimizer_s': round(dt_opt, 6),
                    })
                    n_batches_this_epoch += 1

                train_loss += loss.item()

            training_utils.log_train_performance(all_labels, all_preds, train_loss, epoch, epochs)
            if getattr(self, 'local_sync', None) is not None:
                self.local_sync.sync()   # evaluate and save the single global GNN

            # Validation phase (model selection)
            if profile:
                _sync(); t_train_end = time.perf_counter()
            self.model.gnn.eval()
            labels_np, preds_probs, preds_binary = self._forward_eval(
                'vali', batching, batch_data_vali if not batching else None)
            if profile:
                _sync()
                dt_vali = time.perf_counter() - t_train_end
                dt_train = t_train_end - t_epoch
                timing_epochs.append({
                    'epoch':     epoch,
                    'n_batches': n_batches_this_epoch,
                    'train_s':   round(dt_train, 3),
                    'vali_s':    round(dt_vali, 3),
                    'total_s':   round(time.perf_counter() - t_epoch, 3),
                })

            f1_vali = f1_score(labels_np, preds_binary)
            logger.info(f'Vali F1: {f1_vali}')

            best_f1, best_model_state = training_utils.update_best_model(
                f1_vali, best_f1, best_model_state,
                labels_np, preds_probs, self.model, epoch
            )

        # --- Final test evaluation with best model ---
        assert best_model_state is not None, "No best model found — model selection on vali never succeeded!"
        self.model.gnn.load_state_dict(best_model_state['best_model'])
        self.model.gnn.eval()

        if not batching:
            batch_data_test = self.get_batch_data('test')

        labels_np, preds_probs, preds_binary = self._forward_eval(
            'test', batching, batch_data_test if not batching else None)

        final_metrics = training_utils.compute_final_metrics_from_preds(labels_np, preds_probs)
        logger.info(f'Test F1: {final_metrics["f1"]:.4f}')

        eval_ids = getattr(self, '_last_eval_global_ids', None)
        if eval_ids is not None and len(eval_ids) != len(laundering_values):
            # Some test seeds were filtered out by the mode_party_set check (typically
            # only in --testing mode where comparable-eval index filtering is inconsistent
            # with the reset-index subsampled data). On HPC with full data this never fires.
            logger.warning(
                f"Test evaluation covered {len(eval_ids)} of {len(laundering_values)} "
                f"transactions. Restricting laundering_values to covered rows. "
                f"This is expected in --testing mode but should not occur on full data."
            )
            id_to_lv_pos = {gid: pos for pos, gid in enumerate(laundering_values['indices'].values)}
            row_positions = [id_to_lv_pos[gid] for gid in eval_ids if gid in id_to_lv_pos]
            laundering_values = laundering_values.iloc[row_positions].copy()

        laundering_values['true_y'] = labels_np
        laundering_values['pred_probabilities'] = preds_probs
        laundering_values['pred_label'] = preds_binary
        best_model = best_model_state['best_model']

        if profile and timing_batches:
            timing_data = {
                'algo':    self.args['fl_parser'].fl_algo,
                'device':  str(self.device),
                'batches': timing_batches,
                'epochs':  timing_epochs,
            }
            save_dir = getattr(self, 'save_dir', None)
            if save_dir is not None:
                with open(save_dir / 'timing_profile.json', 'w') as f:
                    json.dump(timing_data, f, indent=2)
                logger.info("Timing profile saved to %s/timing_profile.json", save_dir)
            else:
                logger.info("Timing profile (no save_dir): %s", json.dumps(timing_data))

        return {
            'weights': best_model,
            'metrics': final_metrics,
            'laundering_values': laundering_values
        }



class FLGNNManagerSplitFed(FLGNNManagerFedGraph):
    """SplitFed FL manager with no per-layer embedding exchange.

    Each party runs all GNN layers locally on its own graph and provides
    only final per-edge embeddings. The manager concatenates the from-bank
    and to-bank embeddings per transaction and classifies via mlp_vert.

    Simpler and cheaper than FLGNNManagerFedGraph (O(1) communication rounds
    per epoch vs O(num_gnn_layers)), at the cost of no cross-bank context
    during message passing.
    """

    def setup(self, batching=True, batching_mode='simple'):
        """Set up SplitFed training structures (no intersection tracking)."""
        simple_setup.setup_splitfed(self, batching=batching, batching_mode=batching_mode)

    def setup_model(self, hyperparameters, laundering_values):
        """With --sync_every, parties train their own GNN copies between syncs: the
        optimizer then only updates the manager's mlp_vert."""
        hyperparameters = super().setup_model(hyperparameters, laundering_values)
        sync_every = getattr(self.args['fl_parser'], 'sync_every', None)
        self.local_sync = None
        if sync_every:
            lr = hyperparameters.get('learning_rate')
            self.local_sync = LocalPartySync(
                self.model.gnn, self.get_parties_for_mode('train').keys(), lr, sync_every)
            self.optimizer = torch.optim.Adam(self.model.gnn.mlp_vert.parameters(), lr=lr)
        return hyperparameters

    def forward_pass(self, mode, batch_num, batch_banks, batch_data):
        """Run full local GNN per party, collect and concatenate final embeddings."""
        # In non-batching mode each party's full local graph is passed — assembling
        # all 630 full graphs into one Batch would risk OOM, so fall back to sequential.
        use_batched = self.args['data_parser'].batching
        return simple_forward.forward_pass_splitfed(
            self, mode, batch_num, batch_banks, batch_data, use_batched=use_batched)

    def _iter_batches(self, mode, batching, precomputed_batch_data=None):
        """Same as parent but uses process_lazy_batch_splitfed for lazy mode."""
        if hasattr(self, 'loaders') and mode in self.loaders:
            mode_parties = self.get_parties_for_mode(mode)
            for batch in self.loaders[mode]:
                process_lazy_batch_splitfed(self, mode, batch, mode_parties)
                batch_banks = self.ctx[mode][LAZY_BATCH_KEY]['batch_parties']
                batch_data = self.get_batch_data(mode, LAZY_BATCH_KEY, batch_banks)
                yield LAZY_BATCH_KEY, batch_banks, batch_data
        elif batching:
            for batch_num in range(self.ctx[mode]['num_batches']):
                batch_banks = self.ctx[mode][batch_num]['batch_parties']
                batch_data = self.get_batch_data(mode, batch_num, batch_banks)
                yield batch_num, batch_banks, batch_data
        else:
            batch_banks = self.ctx[mode][None]['batch_parties']
            yield None, batch_banks, precomputed_batch_data


class FLGNNManagerHorizontal(GNNCommunicationMixin, GNNMixinManager):
    """Horizontal Federated Learning Manager (FedAvg / FedProx).

    Each party trains locally on its own bank's graph and contributes weight
    updates to a global model via weighted averaging each round.
    """

    def setup_parties(self, df, parsers, scaler_encoders, laundering_values, analysis: bool = False) -> dict:

        if parsers['data_parser'].eval_mode == 'comparable':
            train_banks = load_relevant_banks(parsers['data_parser']).get('individual').get('banks')
            vali_banks, test_banks = [], []
        else:
            fedavg_banks = load_relevant_banks(parsers['data_parser']).get('FedAvg')
            train_banks = fedavg_banks['train_banks']
            vali_banks = fedavg_banks['vali_banks']
            test_banks = fedavg_banks['test_banks']

        self._removed_banks = []
        self._removed_banks_data = None
        if parsers['data_parser'].bank_filter:
            original_train_banks = list(train_banks)
            train_banks = apply_bank_filter(
                train_banks, df, parsers['data_parser'].bank_filter)
            self._removed_banks = sorted(set(original_train_banks) - set(train_banks))
            if self._removed_banks:
                self._removed_banks_data = (df, parsers, scaler_encoders)

        if parsers['data_parser'].testing:
            train_banks = train_banks[0:5]
            vali_banks = vali_banks[0:5]
            test_banks = test_banks[0:5]

        if analysis:
            for banks, bank_type in zip([train_banks], ['train']):
                if banks:
                    utils.add_banks_to_manager(parsers, banks, self, df, scaler_encoders, bank_type=bank_type, superset_merge=False)

            tuned_hp, _ = self.tuning(laundering_values)

            return tuned_hp          

        for banks, bank_type in zip([train_banks, vali_banks, test_banks], ['train', 'vali', 'test']):
            if banks:
                utils.add_banks_to_manager(parsers, banks, self, df, scaler_encoders, bank_type=bank_type, superset_merge=False)
        
        if torch.cuda.is_available() and torch.cuda.device_count() > 1:
            self.assign_device_to_party()

        tuned_hp, _ = self.tuning(laundering_values)

        return tuned_hp

    def _eval_removed_parties(self, laundering_values_test):
        """Run test inference for removed (bank-filtered) parties and return their predictions.

        Called after training with the best global model already set. Removed parties are
        added as test-only, given the global weights, and their predictions are collected
        into a fresh copy of laundering_values_test (pred_label=0 baseline). In analysis,
        this can be OR-aggregated with the main laundering_values to get the combined eval.
        """
        if not self._removed_banks or self._removed_banks_data is None:
            return None

        df, parsers, scaler_encoders = self._removed_banks_data

        for bank_id in self._removed_banks:
            self._add_party(bank_id, df, parsers, copy.deepcopy(scaler_encoders), bank_type='test')
            party = self.test_parties[bank_id]
            party.mode = 'training'
            party.prep_data()

        self.send_global_weights(condition=lambda bid: bid in set(self._removed_banks))

        for bank_id in self._removed_banks:
            self.test_parties[bank_id]._setup_eval_loader(mode='test')

        lv_removed = laundering_values_test.copy()
        for col in ['pred_label', 'pred_probabilities', 'num_prob', 'avg_prob', 'max_prob']:
            lv_removed[col] = 0

        for bank_id in self._removed_banks:
            flin.update_laundering_values(self.test_parties[bank_id], lv_removed, mode='test')

        logger.info("Removed parties eval — %d banks, combined F1: %.4f",
                    len(self._removed_banks),
                    metrics(y_true=lv_removed['true_y'],
                            y_pred_probabilities=lv_removed['avg_prob'],
                            y_pred_binary=lv_removed['pred_label'])['f1'])
        return lv_removed

    def tuning(self, laundering_values) -> tuple[dict, dict | None]:
        """Run HP tuning or return IBM defaults if --ibm_hp is set.

        Special case: --ibm_hp + --optimizer sgd runs a LR-only search so that
        all IBM architectural HPs are reused but the Adam-tuned LR is replaced
        with one appropriate for SGD.
        """
        if self.args['data_parser'].ibm_hp:
            if getattr(self.args['fl_parser'], 'optimizer', 'adam') == 'sgd':
                lr_override = getattr(self.args['fl_parser'], 'lr_override', None)
                if lr_override is not None:
                    logger.info("SGD fixed LR=%.5f (--lr_override; skipping grid search)", lr_override)
                    return {**ibm_gnn, 'learning_rate': lr_override}, None
                self.set_mode('tuning')
                for bank_id, party in self.iter_parties(include_test=False):
                    party.prep_data()
                return self._gnn_tuning_lr_only(laundering_values)
            return ibm_gnn, None

        self.set_mode('tuning')

        for bank_id, party in self.iter_parties(include_test=False):
            party.prep_data()

        return self._gnn_tuning(laundering_values)

    def _prep_parties_data(self):
        for _, party in self.iter_parties(include_test=True):
            party.prep_data()

    def tuning_loop(self, hyperparameters_tuning, laundering_values):

        best_f1 = -1
        best_hyperparameters = None
        scores = []

        for hyperparams in hyperparameters_tuning:

            self.init_models(hyperparams)
            self.get_global_weights()
            self.send_global_weights_params()

            results = self.fl_training(laundering_values)

            if results['metrics']['f1'] > best_f1:
                best_hyperparameters = hyperparams
                best_f1 = results['metrics']['f1']

            scores.append(results['metrics']['f1'])

        return best_hyperparameters, scores, best_f1

    def _train(self, hyperparameters, laundering_values_vali, laundering_values_test):

        self.init_models(hyperparameters)

        self.get_global_weights()
        self.send_global_weights_params()

        return self.fl_training(laundering_values_vali, laundering_values_test)

    def _compute_party_weights(self, selected_parties, weighting):
        """Compute aggregation weights for selected parties.

        Args:
            selected_parties: Dict of {bank_id: party} for this round's participants.
            weighting: 'proportional' or 'uniform'.

        Returns:
            Dict mapping bank_id -> float weight (sums to 1.0).
        """
        if weighting == 'uniform':
            n = len(selected_parties)
            return {bank_id: 1.0 / n for bank_id in selected_parties}

        # Proportional: w_k = n_k / sum(n_j for j in selected)
        dataset_sizes = {bank_id: self._party_sizes[bank_id] for bank_id in selected_parties}

        total = sum(dataset_sizes.values())
        return {bank_id: n_k / total for bank_id, n_k in dataset_sizes.items()}

    def fl_training(self, laundering_values_vali, laundering_values_test=None, max_workers=None):

        best_weights = None
        best_f1 = -1
        no_improve_count = 0

        epochs = 20 if self.args['data_parser'].testing else self.args['fl_parser'].num_rounds
        patience = getattr(self.args['fl_parser'], 'patience', None)

        # Read FL config
        fl_parser = self.args['fl_parser']
        if max_workers is None:
            max_workers = getattr(fl_parser, 'max_workers', 1)
        client_fraction = getattr(fl_parser, 'client_fraction', 1.0)
        num_local_epochs = getattr(fl_parser, 'num_local_epochs', 1)
        weighting = getattr(fl_parser, 'weighting', 'proportional')
        mu = getattr(fl_parser, 'mu', 0.0)
        validate_every = getattr(fl_parser, 'validate_every', 1)

        # Party sampling setup
        all_bank_ids = list(self.parties.keys())
        num_total = len(all_bank_ids)
        num_sampled = max(1, int(client_fraction * num_total))

        # Cache dataset sizes once for proportional weighting
        self._party_sizes = {bid: p.procs_data['train_data']['df'].num_edges
                             for bid, p in self.parties.items()}

        # Setup loaders for train and vali parties (after model init)
        for bank_id, party in self.parties.items():
            party._setup_train_loader()
        for bank_id, party in self.iter_parties(include_test=False):
            party._setup_eval_loader(mode='vali')

        logger.info("FL training: %d total parties, sampling %d per round, "
                    "%d local epochs, weighting=%s, mu=%.4f",
                    num_total, num_sampled, num_local_epochs, weighting, mu)

        # --- Epoch loop: train, validate on vali for model selection ---
        for epoch in range(epochs):

            # Party sampling
            if num_sampled < num_total:
                sampled_bank_ids = random.sample(all_bank_ids, num_sampled)
            else:
                sampled_bank_ids = all_bank_ids

            selected_parties = {bid: self.parties[bid] for bid in sampled_bank_ids}

            # Clear parties_weights — only sampled parties contribute this round
            self.parties_weights = {}

            def _train_party(_bank_id, party):
                if mu > 0:
                    party._set_global_weight_reference()
                party.update_local_weights(num_local_epochs=num_local_epochs)
                party.send_local_weights(self)

            parallel_party_execute(selected_parties, _train_party, max_workers=max_workers)

            # Weighted aggregation and broadcast
            party_weights_map = self._compute_party_weights(selected_parties, weighting)
            self.update_global_weights(party_weights_map)
            self.send_global_weights()

            # Validate every N rounds and always on the final round
            if (epoch + 1) % validate_every == 0 or epoch == epochs - 1:
                for col in ['pred_label', 'pred_probabilities', 'num_prob', 'avg_prob', 'max_prob']:
                    laundering_values_vali[col] = 0

                # Parallel predictions, sequential DataFrame updates
                vali_parties = dict(self.iter_parties(include_test=False))
                vali_preds = parallel_party_execute(
                    vali_parties, lambda _, p: p.get_predictions(mode='vali'), max_workers=max_workers)
                for bank_id, party in vali_parties.items():
                    flin.update_laundering_values(party, laundering_values_vali,
                                                  pred_probabilities=vali_preds[bank_id], mode='vali')

                f1_vali = f1_score(laundering_values_vali['true_y'], laundering_values_vali['pred_label'])

                if f1_vali > best_f1:
                    best_weights = copy.deepcopy(self.global_weights)
                    best_f1 = f1_vali
                    no_improve_count = 0
                else:
                    no_improve_count += 1
                    if patience is not None and no_improve_count >= patience:
                        logger.info("Epoch %d/%d - Vali F1: %.4f — early stopping (patience=%d)",
                                    epoch + 1, epochs, f1_vali, patience)
                        break

                logger.info("Epoch %d/%d - Vali F1: %.4f", epoch + 1, epochs, f1_vali)
            else:
                logger.info("Epoch %d/%d - (skipping validation)", epoch + 1, epochs)

        # --- Final test evaluation with best weights ---
        assert best_weights is not None, "No best weights found — model selection on vali never succeeded!"
        self.global_weights = best_weights
        self.send_global_weights()

        # Tuning mode: no test data — return vali F1 so tuning_loop can compare candidates
        if laundering_values_test is None:
            return {'weights': best_weights, 'metrics': {'f1': best_f1}, 'best_vali_f1': best_f1,
                    'party_performance': {}, 'removed_parties_laundering_values': None}

        for bank_id, party in self.iter_parties(include_test=True):
            party._setup_eval_loader(mode='test')

        for col in ['pred_label', 'pred_probabilities', 'num_prob', 'avg_prob', 'max_prob']:
            laundering_values_test[col] = 0

        for bank_id, party in self.iter_parties(include_test=True):
            flin.update_laundering_values(party, laundering_values_test, mode='test')

        best_metrics = metrics(y_true=laundering_values_test['true_y'],
                               y_pred_probabilities=laundering_values_test['avg_prob'],
                               y_pred_binary=laundering_values_test['pred_label'])

        # Per-party test metrics (global model evaluated on each bank's local test data)
        party_performance = {}
        for bank_id, party in self.iter_parties(include_test=True):
            pred_probs = party.get_predictions(mode='test')
            party_indices = party.get_test_indices()
            mask = laundering_values_test['indices'].isin(party_indices)
            true_y = laundering_values_test.loc[mask, 'true_y']
            if true_y.sum() > 0:
                party_performance[bank_id] = metrics(
                    y_true=true_y, y_pred_probabilities=pred_probs)

        logger.info("Test F1: %.4f", best_metrics['f1'])

        if best_metrics['f1'] < 0.1:
            logger.warning("Very low F1 score: %.4f - Check data and model configuration", best_metrics['f1'])
        if (best_metrics['precision'] == 0 or best_metrics['recall'] == 0):
            logger.warning("Zero precision or recall - Model may not be learning properly")

        removed_lv = self._eval_removed_parties(laundering_values_test)

        return {'weights': best_weights, 'metrics': best_metrics, 'laundering_values': laundering_values_test,
                'best_vali_f1': best_f1, 'party_performance': party_performance,
                'removed_parties_laundering_values': removed_lv}


class FLGNNManagerFedAvgSplit(FLGNNManagerSplitFed):
    """Two-phase FedAvgSplit: FedAvg trains shared GNN weights; SplitFed-style MLP trains on frozen embeddings.

    Phase 1: All parties train locally (FedAvg) — separate per-party models, best global
    weights selected on vali F1.
    Phase 2: One shared model with GNN frozen; manager trains mlp_vert on concatenated
    From/To final embeddings via SplitFed forward pass.

    This lets the GNN learn from distributed local graphs (FedAvg) and then the
    classification head specialise on the cross-bank view (SplitFed), without
    requiring parties to share raw data or intermediate embeddings during Phase 1.
    """

    # Borrow FedAvg round machinery from horizontal manager
    fl_training = FLGNNManagerHorizontal.fl_training
    _compute_party_weights = FLGNNManagerHorizontal._compute_party_weights
    _eval_removed_parties = FLGNNManagerHorizontal._eval_removed_parties

    def setup_parties(self, df, parsers, scaler_encoders, laundering_values, analysis=False):
        # Phase 2 uses the vertical forward pass which reads global IDs from
        # procs_data[...]['df'].edge_attr[:, 0].  Those IDs must be present in the
        # raw party data (party.data) at construction time, so add_arange_ids must
        # be called here — before _add_party — exactly as FLGNNManagerFedGraph does.
        # Setting edge_feat_start=1 now ensures parties inherit the correct value
        # so that feature_engi_graph_data keeps col 0 as the global ID.
        self.edge_feat_start = 1
        add_arange_ids([df['graph_data']['train_data']['df'],
                        df['graph_data']['vali_data']['df'],
                        df['graph_data']['test_data']['df']])

        if parsers['data_parser'].eval_mode == 'comparable':
            train_banks = load_relevant_banks(parsers['data_parser']).get('individual').get('banks')
            vali_banks, test_banks = [], []
        else:
            fedavg_banks = load_relevant_banks(parsers['data_parser']).get('FedAvg')
            train_banks = fedavg_banks['train_banks']
            vali_banks = fedavg_banks['vali_banks']
            test_banks = fedavg_banks['test_banks']

        self._removed_banks = []
        self._removed_banks_data = None

        if parsers['data_parser'].testing:
            train_banks = train_banks[:5]
            vali_banks = vali_banks[:5] if vali_banks else []
            test_banks = test_banks[:5] if test_banks else []

        # Use superset_merge=True so test_parties accumulates all banks — required for
        # Phase 2's vertical forward pass which iterates over the full test_parties dict.
        for banks, bank_type in zip([train_banks, vali_banks, test_banks], ['train', 'vali', 'test']):
            utils.add_banks_to_manager(parsers, banks, self, df, scaler_encoders,
                                       bank_type=bank_type, superset_merge=True)

        self._stored_df = df

        if torch.cuda.is_available() and torch.cuda.device_count() > 1:
            self.assign_device_to_party()

        tuned_hp, _ = self.tuning(laundering_values)
        return tuned_hp

    def tuning(self, laundering_values):
        """Return IBM defaults; full HP tuning is not supported for two-phase training."""
        return ibm_gnn, None

    def _prep_parties_data(self):
        for _, party in self.iter_parties(include_test=True):
            party.prep_data()

    def _train(self, hyperparameters, laundering_values_vali, laundering_values_test):

        # --- Phase 1: FedAvg — each party gets its own model, trains locally ---
        logger.info("FedAvgSplit Phase 1: FedAvg GNN training")
        self.init_models(hyperparameters)
        self.get_global_weights()
        self.send_global_weights_params()
        # Pass a copy so fl_training's test-eval writes don't pollute laundering_values_test
        self.fl_training(laundering_values_vali, copy.deepcopy(laundering_values_test))
        # After fl_training: self.global_weights = best FedAvg weights, sent to all parties

        # PyG's Data.to(device) is in-place — small parties that fall below the batching
        # threshold train without a loader and the no-batching path passes procs_data['df']
        # directly to update_weights_no_batching(), which calls gd.to(self.device) and
        # permanently moves those tensors to CUDA. Phase 2's process_lazy_batch_splitfed
        # reads from procs_data and expects CPU tensors. Reset everything to CPU here.
        for _, party in self.iter_parties(include_test=True):
            for split_key in ('train_data', 'vali_data', 'test_data'):
                df = party.procs_data.get(split_key, {}).get('df')
                if df is not None:
                    df.to('cpu')

        # --- Transition: share best FedAvg model across all parties ---
        logger.info("FedAvgSplit: sharing best FedAvg model across all parties for Phase 2")
        # Use self.parties (FedAvg train participants) — they are explicitly guaranteed to have
        # received send_global_weights(). With superset_merge, self.parties[bank_id] is the same
        # object as self.test_parties[bank_id], so assigning shared_model covers all parties.
        first_party = next(iter(self.parties.values()))
        shared_model = first_party.model
        for party in self.test_parties.values():
            party.model = shared_model
        self.model = shared_model

        # Phase 2 is CPU-bound: lazy subgraph extraction dominates and the GPU sits
        # idle at ~1% utilisation. Running Phase 2 on CPU eliminates the CPU→GPU
        # transfer overhead and lets computation flow continuously.
        # Phase 1 (FedAvg) already finished on GPU, so nothing is lost here.
        self.device = torch.device("cpu")
        self.model.gnn.to(self.device)

        # Freeze all GNN parameters, then unfreeze only the vertical classification head
        for param in self.model.gnn.parameters():
            param.requires_grad = False
        for param in self.model.gnn.mlp_vert.parameters():
            param.requires_grad = True

        self.optimizer = torch.optim.Adam(
            self.model.gnn.mlp_vert.parameters(),
            lr=hyperparameters.get('learning_rate')
        )
        self.loss_fn = torch.nn.CrossEntropyLoss(
            weight=torch.FloatTensor([
                hyperparameters.get('w_ce1'),
                hyperparameters.get('w_ce2')
            ]).to(self.device)
        )

        # --- Phase 2: set up vertical batching context and train mlp_vert ---
        phase2_rounds = getattr(self.args['fl_parser'], 'num_phase2_rounds', None) or self.args['fl_parser'].num_rounds
        logger.info("FedAvgSplit Phase 2: training mlp_vert on frozen GNN embeddings (%d rounds)", phase2_rounds)
        self.set_manager_data(self._stored_df['regular_data'], 'training')
        batching_mode = getattr(self.args['data_parser'], 'batching_mode', 'lazy_link_neighbor')
        self.setup(batching=self.args['data_parser'].batching, batching_mode=batching_mode)

        return self._vertical_train_loop(laundering_values_test, batching=self.args['data_parser'].batching,
                                         epochs=phase2_rounds)


class FLGNNManagerRestrictedMerge(FLGNNManagerSplitFed):
    """RestrictedMerge FL manager.

    Uses the same per-party restricted subgraph as SplitFed (lazy batching,
    same party filtering) but merges each (From Bank, To Bank) pair's subgraphs
    into a single graph and runs ONE shared GNN with cross-party message passing.
    Classification uses the standard single-view mlp head, not mlp_vert.

    Experiment design
    -----------------
    SplitFed:           2 independent GNNs + mlp_vert (2× embed concatenation)
    RestrictedMerge:    1 GNN on merged subgraph + mlp (standard embed)
    full_info:          1 GNN on full global graph + mlp

    Comparing RestrictedMerge vs SplitFed isolates the architectural difference
    (mlp_vert concatenation) from the information difference (restricted views).
    """

    def setup_parties(self, df, parsers, scaler_encoders, laundering_values):
        # Needs global edge IDs in edge_attr[:, 0] — same as SplitFed / FedGraph.
        self.edge_feat_start = 1
        return super().setup_parties(df, parsers, scaler_encoders, laundering_values)

    def forward_pass(self, mode, batch_num, batch_banks, batch_data):
        """Merged-pair GNN forward pass with standard mlp classification."""
        return rm_forward.forward_pass_restricted_merge(
            self, mode, batch_num, batch_banks, batch_data
        )
