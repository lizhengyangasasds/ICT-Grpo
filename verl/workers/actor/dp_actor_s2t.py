# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
DataParallel PPO Actor with S2T (Silencing Spurious Tokens) Mask Mechanism.

S2T identifies and silences spurious tokens during PPO training based on three
conditions:
1. Low probability: p(t|s) < tau_p
2. Low entropy: H(t|s) < tau_H
3. Positive advantage: A(t|s) > 0

Tokens satisfying ALL three conditions are marked as spurious and their gradient
is set to 0, preventing the model from overfitting to noisy/uninformative tokens.

Reference: STaPO - Selective Token Policy Optimization
"""

import itertools
from typing import Tuple

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from verl import DataProto
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.s2t_mask import apply_s2t_to_policy_loss
from verl.workers.actor import BasePPOActor
from verl.utils.py_functional import append_to_dict
from verl.utils.torch_functional import logprobs_from_logits, masked_mean
from verl.utils.ulysses import ulysses_pad_and_slice_inputs, gather_outpus_and_unpad
from verl.utils.seqlen_balancing import rearrange_micro_batches, get_reverse_idx
import verl.utils.torch_functional as verl_F

# from flash_attn.bert_padding import pad_input, unpad_input, rearrange, index_first_axis
try:
    from flash_attn.bert_padding import pad_input, unpad_input, rearrange, index_first_axis
except ImportError:
    # Dummy functions for V100 compatibility (flash_attn not available)
    # These are only called when use_remove_padding=True, which is False on V100
    def pad_input(hidden_states, indices, batch_size, seqlen): return hidden_states
    def unpad_input(hidden_states, indices): return hidden_states
    def rearrange(*args, **kwargs): return args[0] if args else None
    def index_first_axis(t, indices): return t
    print("V100 compatibility mode: dummy functions for flash_attn.bert_padding loaded.")

__all__ = ['DataParallelPPOActorS2T']


class DataParallelPPOActorS2T(BasePPOActor):

    def __init__(
        self,
        config,
        actor_module: nn.Module,
        actor_optimizer: torch.optim.Optimizer = None,
    ):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        self.use_remove_padding = self.config.get('use_remove_padding', False)
        print(f'[S2T Actor] use_remove_padding={self.use_remove_padding}')
        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        self.compute_entropy_from_logits = torch.compile(verl_F.entropy_from_logits, dynamic=True)

        # Parse S2T config from entropy_mask section
        s2t_cfg = getattr(self.config, 'entropy_mask', None) or getattr(self.config, 's2t', None)
        if s2t_cfg is not None and s2t_cfg.get('enable', False):
            self.s2t_enabled = True
            self.s2t_prob_threshold = float(s2t_cfg.get('prob_threshold', 0.1))
            self.s2t_entropy_threshold = float(s2t_cfg.get('entropy_threshold', 1.0))
            self.s2t_renormalize = s2t_cfg.get('renormalize', True)
            print(f'[S2T Actor] S2T mask ENABLED: prob_threshold={self.s2t_prob_threshold}, '
                  f'entropy_threshold={self.s2t_entropy_threshold}, renormalize={self.s2t_renormalize}')
        else:
            self.s2t_enabled = False
            print('[S2T Actor] S2T mask DISABLED (running as standard GRPO)')

    def _forward_micro_batch(self, micro_batch, temperature) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the actor module.

        Returns:
            entropy: (bs, response_len)
            log_probs: (bs, response_len)
        """
        response_length = micro_batch['responses'].size(-1)
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            input_ids = micro_batch['input_ids']
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch['attention_mask']
            position_ids = micro_batch['position_ids']

            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1),
                                                           attention_mask)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)

                position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."),
                                                      indices).transpose(0, 1)

                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)

                if self.use_ulysses_sp:
                    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad, position_ids_rmpad, sp_size=self.ulysses_sequence_parallel_size)
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled, None, self.ulysses_sequence_parallel_size)

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)

                output = self.actor_module(input_ids=input_ids_rmpad,
                                           attention_mask=None,
                                           position_ids=position_ids_rmpad,
                                           use_cache=False)
                logits_rmpad = output.logits.squeeze(0)

                logits_rmpad.div_(temperature)

                entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)

                log_probs = logprobs_from_logits(logits=logits_rmpad, labels=input_ids_rmpad_rolled)

                if self.use_ulysses_sp:
                    log_probs = gather_outpus_and_unpad(log_probs, gather_dim=0, unpad_dim=0, padding_size=pad_size)
                    entropy_rmpad = gather_outpus_and_unpad(entropy_rmpad,
                                                             gather_dim=0,
                                                             unpad_dim=0,
                                                             padding_size=pad_size)

                full_entropy = pad_input(hidden_states=entropy_rmpad.unsqueeze(-1),
                                         indices=indices,
                                         batch=batch_size,
                                         seqlen=seqlen)
                full_log_probs = pad_input(hidden_states=log_probs.unsqueeze(-1),
                                           indices=indices,
                                           batch=batch_size,
                                           seqlen=seqlen)

                entropy = full_entropy.squeeze(-1)[:, -response_length - 1:-1]
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1:-1]

            else:
                output = self.actor_module(input_ids=input_ids,
                                           attention_mask=attention_mask,
                                           position_ids=position_ids,
                                           use_cache=False)
                logits = output.logits
                logits.div_(temperature)
                logits = logits[:, -response_length - 1:-1]
                log_probs = logprobs_from_logits(logits, micro_batch['responses'])
                entropy = verl_F.entropy_from_logits(logits)

            return entropy, log_probs

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        self.actor_optimizer.step()
        return grad_norm

    def compute_log_prob(self, data: DataProto) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids"""
        self.actor_module.eval()

        micro_batch_size = 2
        temperature = data.meta_info['temperature']
        use_dynamic_bsz = data.meta_info['use_dynamic_bsz']

        select_keys = ['responses', 'input_ids', 'attention_mask', 'position_ids']
        batch = data.select(batch_keys=select_keys).batch

        if use_dynamic_bsz:
            max_token_len = data.meta_info['max_token_len'] * self.ulysses_sequence_parallel_size
            micro_batches, indices = rearrange_micro_batches(batch=batch, max_token_len=max_token_len)
        else:
            micro_batches = batch.split(micro_batch_size)

        log_probs_lst = []
        for micro_batch in micro_batches:
            with torch.no_grad():
                _, log_probs = self._forward_micro_batch(micro_batch, temperature=temperature)
            log_probs_lst.append(log_probs)
        log_probs = torch.concat(log_probs_lst, dim=0)

        if use_dynamic_bsz:
            indices = list(itertools.chain.from_iterable(indices))
            assert len(indices) == log_probs.size(0), f"{len(indices)} vs. {log_probs.size()}"
            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
            log_probs = log_probs[revert_indices]

        return log_probs

    def update_policy(self, data: DataProto):
        self.actor_module.train()

        self.config.ppo_mini_batch_size = 16
        self.config.ppo_micro_batch_size = 4
        self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size
        temperature = data.meta_info['temperature']

        select_keys = ['responses', 'input_ids', 'attention_mask', 'position_ids', 'old_log_probs', 'advantages']
        if self.config.use_kl_loss:
            select_keys.append('ref_log_prob')

        _data_proto = data
        batch_all = _data_proto.select(batch_keys=select_keys).batch
        dataloader = batch_all.split(self.config.ppo_mini_batch_size)

        metrics = {}
        for batch_idx, batch_data in enumerate(dataloader):
            micro_batches = batch_data.split(self.config.ppo_micro_batch_size)
            self.actor_optimizer.zero_grad()

            for data in micro_batches:
                data = data.cuda()
                responses = data['responses']
                response_length = responses.size(1)
                attention_mask = data['attention_mask']
                response_mask = attention_mask[:, -response_length:]
                old_log_prob = data['old_log_probs']
                advantages = data['advantages']

                entropy, log_prob = self._forward_micro_batch(micro_batch=data, temperature=temperature)

                # ===== S2T Mask: silence spurious tokens =====
                if self.s2t_enabled:
                    # Compute per-token PPO loss manually (same logic as core_algos.compute_policy_loss)
                    negative_approx_kl = log_prob - old_log_prob
                    ratio = torch.exp(negative_approx_kl)
                    ppo_kl = verl_F.masked_mean(-negative_approx_kl, response_mask)

                    pg_losses = -advantages * ratio
                    pg_losses2 = -advantages * torch.clamp(ratio, 1.0 - self.config.clip_ratio, 1.0 + self.config.clip_ratio)
                    pg_losses_per_token = torch.max(pg_losses, pg_losses2)

                    # Convert old_log_prob to probs: p = exp(log_prob)
                    probs = torch.exp(old_log_prob).clamp(min=1e-8)

                    # Apply S2T masking and renormalization
                    masked_pg_loss, s2t_stats = apply_s2t_to_policy_loss(
                        pg_losses=pg_losses_per_token,
                        probs=probs,
                        entropys=entropy,
                        advantages=advantages,
                        response_mask=response_mask,
                        prob_threshold=self.s2t_prob_threshold,
                        entropy_threshold=self.s2t_entropy_threshold,
                        renormalize=self.s2t_renormalize,
                    )

                    # Compute mean of masked policy loss
                    pg_loss = masked_pg_loss.sum() / (response_mask.sum() + 1e-8)
                    pg_clipfrac = verl_F.masked_mean(torch.gt(pg_losses2, pg_losses).float(), response_mask)

                    # Log S2T statistics
                    append_to_dict(metrics, s2t_stats)
                else:
                    # Standard GRPO: no S2T masking
                    pg_loss, pg_clipfrac, ppo_kl = core_algos.compute_policy_loss(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=advantages,
                        eos_mask=response_mask,
                        cliprange=self.config.clip_ratio
                    )

                # Compute entropy loss (always use response_mask for entropy measurement)
                entropy_loss = verl_F.masked_mean(entropy, response_mask)
                policy_loss = pg_loss - entropy_loss * self.config.entropy_coeff

                if self.config.use_kl_loss:
                    ref_log_prob = data['ref_log_prob']
                    kld = core_algos.kl_penalty(log_prob, ref_log_prob, self.config.kl_loss_type)
                    kl_loss = verl_F.masked_mean(kld, response_mask)
                    policy_loss -= kl_loss * self.config.kl_loss_coef
                    metrics['actor/kl_loss'] = kl_loss.detach().item()

                (policy_loss / self.gradient_accumulation).backward()

                # --- Metrics recording ---
                metrics_record = {
                    'actor/entropy_loss': entropy_loss.detach().item(),
                    'actor/pg_loss': pg_loss.detach().item(),
                    'actor/ppo_kl': ppo_kl.detach().item(),
                    'actor/entropy_all': verl_F.masked_mean(entropy, response_mask).detach().item(),
                    'actor/s2t_enabled': float(self.s2t_enabled),
                }
                append_to_dict(metrics, metrics_record)

            grad_norm = self._optimizer_step()
            append_to_dict(metrics, {'actor/grad_norm': grad_norm.detach().item()})
            self.actor_optimizer.zero_grad()

        return metrics
