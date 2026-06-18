"""
DataParallel PPO Actor with JS Divergence Mask Mechanism.

This module implements the Actor with JS divergence based token selection
for GRPO training.

Algorithm:
1. For each prompt, sample G rollouts (trajectories)
2. Compute rewards/advantages for each rollout
3. Pre-warmup phase: all tokens participate in normal GRPO update
4. After warmup:
   a. At each step t: compute group average distribution P_avg
   b. For each token: compute JS(current_dist || P_avg) → uniqueness score
   c. Select top-k% tokens with highest uniqueness → generate mask M
   d. Only compute loss and backprop for M=1 tokens
"""

import itertools
from typing import Tuple, Dict, Optional

import numpy as np
import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from verl import DataProto
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.js_divergence_mask import JSDivergenceMask, apply_js_mask_to_policy_loss
from verl.workers.actor import BasePPOActor
from verl.utils.py_functional import append_to_dict
from verl.utils.torch_functional import logprobs_from_logits, masked_mean
from verl.utils.ulysses import ulysses_pad_and_slice_inputs, gather_outpus_and_unpad
from verl.utils.seqlen_balancing import rearrange_micro_batches, get_reverse_idx
import verl.utils.torch_functional as verl_F

try:
    from flash_attn.bert_padding import pad_input, unpad_input, rearrange, index_first_axis
except ImportError:
    def pad_input(hidden_states, indices, batch_size, seqlen): return hidden_states
    def unpad_input(hidden_states, indices): return hidden_states
    def rearrange(*args, **kwargs): return args[0] if args else None
    def index_first_axis(t, indices): return t
    print("V100 compatibility mode: dummy functions for flash_attn.bert_padding loaded.")

__all__ = ['DataParallelPPOActorJS']


class DataParallelPPOActorJS(BasePPOActor):
    """
    DataParallel PPO Actor with JS Divergence Mask support.
    
    This Actor extends the standard DataParallelPPOActor with JS divergence
    based token selection mechanism.
    """

    def __init__(
        self,
        config,
        actor_module: nn.Module,
        actor_optimizer: torch.optim.Optimizer = None,
    ):
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        self.use_remove_padding = self.config.get('use_remove_padding', False)
        print(f'[JS-Actor] use_remove_padding={self.use_remove_padding}')
        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        self.compute_entropy_from_logits = torch.compile(verl_F.entropy_from_logits, dynamic=True)

        # ========== JS Divergence Mask 配置 ==========
        js_mask_config = self.config.get('js_mask', {})
        self.js_mask_enable = js_mask_config.get('enable', False)
        
        if self.js_mask_enable:
            self.js_mask = JSDivergenceMask(
                enabled=True,
                warmup_steps=js_mask_config.get('warmup_steps', 100),
                select_ratio=js_mask_config.get('select_ratio', 0.1),
                select_mode=js_mask_config.get('select_mode', 'high'),
                temperature=js_mask_config.get('temperature', 1.0),
                renormalize=js_mask_config.get('renormalize', True),
            )
            print(f'[JS-Actor] JS Divergence Mask ENABLED: '
                  f'warmup_steps={self.js_mask.warmup_steps}, '
                  f'select_ratio={self.js_mask.select_ratio}, '
                  f'select_mode={self.js_mask.select_mode}')
        else:
            self.js_mask = None
            print('[JS-Actor] JS Divergence Mask DISABLED')
        
        # ========== 原有Entropy Mask配置（保留兼容性） ==========
        entropy_mask_config = self.config.get('entropy_mask', {})
        self.entropy_mask_enable = entropy_mask_config.get('enable', False)
        self.entropy_mask_mode = entropy_mask_config.get('mode', 'high')
        self.entropy_mask_ratio = entropy_mask_config.get('ratio', 0.2)
        self.entropy_mask_min_tokens = entropy_mask_config.get('min_tokens', 1)
        
        # 如果JS Mask启用，优先使用JS Mask
        if self.js_mask_enable:
            self.entropy_mask_enable = False
        
        if self.entropy_mask_enable:
            print(f'[JS-Actor] Entropy Mask enabled: mode={self.entropy_mask_mode}, ratio={self.entropy_mask_ratio}')

    def _forward_micro_batch(
        self, 
        micro_batch, 
        temperature,
        return_logits: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through the actor module.
        
        Args:
            micro_batch: Input batch
            temperature: Sampling temperature
            return_logits: If True, also return raw logits for JS mask computation
        
        Returns:
            entropy: (bs, response_len)
            log_probs: (bs, response_len)
            logits: (bs, response_len, vocab_size) - only if return_logits=True
        """
        response_length = micro_batch['responses'].size(-1)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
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

                full_logits = pad_input(hidden_states=logits_rmpad.unsqueeze(-1),
                                        indices=indices,
                                        batch=batch_size,
                                        seqlen=seqlen)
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
                
                if return_logits:
                    logits = full_logits.squeeze(-1)[:, -response_length - 1:-1]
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

            if return_logits:
                return entropy, log_probs, logits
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
        """Compute the log probability of the responses."""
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
        """
        Update policy with optional JS Divergence Mask.
        
        The update process:
        1. If JS mask is active: compute JS-based mask, apply to loss
        2. Else if entropy mask is active: use entropy-based mask
        3. Else: use standard GRPO update
        """
        self.actor_module.train()

        # PPO batch size configuration
        ppo_mini_batch_size = self.config.ppo_mini_batch_size
        ppo_micro_batch_size = self.config.ppo_micro_batch_size

        if ppo_micro_batch_size <= 0:
            ppo_micro_batch_size = 2
        if ppo_mini_batch_size <= 0:
            ppo_mini_batch_size = 8

        if ppo_mini_batch_size % ppo_micro_batch_size != 0:
            ppo_mini_batch_size = ppo_micro_batch_size * 4

        print(f"[JS-Actor] ppo_mini_batch_size={ppo_mini_batch_size}, ppo_micro_batch_size={ppo_micro_batch_size}")

        self.gradient_accumulation = ppo_mini_batch_size // ppo_micro_batch_size
        temperature = data.meta_info['temperature']

        # Select keys for training
        select_keys = ['responses', 'input_ids', 'attention_mask', 'position_ids', 'old_log_probs', 'advantages']
        # Only request ref_log_prob if both: use_kl_loss is True AND ref_log_prob exists in batch
        if self.config.use_kl_loss and 'ref_log_prob' in data.batch:
            select_keys.append('ref_log_prob')
        
        # Get group_index from non_tensor_batch for JS mask
        full_group_index = None
        if self.js_mask_enable and 'group_index' in data.non_tensor_batch:
            group_index_arr = data.non_tensor_batch['group_index']
            # Convert numpy array (dtype=object) to torch tensor with explicit int conversion
            # Handle both numpy arrays and lists
            if isinstance(group_index_arr, np.ndarray):
                int_values = [int(x) for x in group_index_arr.flatten()]
            else:
                int_values = [int(x) for x in group_index_arr]
            full_group_index = torch.tensor(int_values, dtype=torch.long, device=self.actor_module.device)
        
        batch = data.select(batch_keys=select_keys).batch
        dataloader = batch.split(ppo_mini_batch_size)

        metrics = {}
        for batch_idx, data in enumerate(dataloader):
            mini_batch = data
            
            # 获取mini_batch级别的group_index
            if full_group_index is not None:
                # 计算当前mini_batch在完整batch中的偏移量
                batch_offset = batch_idx * ppo_mini_batch_size
                mini_batch_group_index = full_group_index[batch_offset:batch_offset + ppo_mini_batch_size]
            else:
                mini_batch_group_index = None
            
            if self.config.use_dynamic_bsz:
                max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                micro_batches, micro_mb_indices = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
            else:
                micro_batches = mini_batch.split(ppo_micro_batch_size)
                micro_mb_indices = None

            self.actor_optimizer.zero_grad()

            for micro_idx, data in enumerate(micro_batches):
                data = data.cuda()
                responses = data['responses']
                response_length = responses.size(1)
                attention_mask = data['attention_mask']
                response_mask = attention_mask[:, -response_length:]
                old_log_prob = data['old_log_probs']
                advantages = data['advantages']

                clip_ratio = self.config.clip_ratio
                entropy_coeff = self.config.entropy_coeff

                # Forward pass - get logits for JS mask computation
                if self.js_mask_enable:
                    entropy, log_prob, logits = self._forward_micro_batch(
                        micro_batch=data, 
                        temperature=temperature,
                        return_logits=True
                    )
                else:
                    entropy, log_prob = self._forward_micro_batch(
                        micro_batch=data, 
                        temperature=temperature
                    )
                    logits = None

                # ========== JS Divergence Mask ==========
                if self.js_mask_enable and logits is not None:
                    # 检查 warmup: 在 warmup 期间跳过 JS mask
                    if self.js_mask is not None and not self.js_mask.is_active():
                        # Warmup 期间使用标准 GRPO (所有 token 都参与)
                        pg_loss, pg_clipfrac, ppo_kl = core_algos.compute_policy_loss(
                            old_log_prob=old_log_prob,
                            log_prob=log_prob,
                            advantages=advantages,
                            eos_mask=response_mask,
                            cliprange=clip_ratio
                        )
                        # 记录 warmup 状态（不记录 selected_ratio，因为 warmup 期间没有 JS mask）
                        append_to_dict(metrics, {
                            'js_mask/active': 0.0,
                            'js_mask/warmup': 1.0,
                        })
                    else:
                        # JS mask active: 应用 JS divergence mask
                        micro_batch_size = data['responses'].size(0)

                        if mini_batch_group_index is not None:
                            if micro_mb_indices is not None:
                                # Dynamic batch size: use the actual indices from rearrange_micro_batches
                                micro_group_index = mini_batch_group_index[micro_mb_indices[micro_idx]]
                            else:
                                # Static batch size: use offset-based slicing
                                micro_batch_offset = micro_idx * ppo_micro_batch_size
                                micro_group_index = mini_batch_group_index[micro_batch_offset:micro_batch_offset + micro_batch_size]
                        else:
                            micro_group_index = torch.arange(micro_batch_size, device='cuda')
                        
                        # 计算PPO loss per token
                        negative_approx_kl = log_prob - old_log_prob
                        ratio = torch.exp(negative_approx_kl)
                        ppo_kl = verl_F.masked_mean(-negative_approx_kl, response_mask)
                        
                        pg_losses = -advantages * ratio
                        pg_losses2 = -advantages * torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio)
                        pg_losses_per_token = torch.max(pg_losses, pg_losses2)
                        
                        # 应用JS掩码
                        masked_pg_loss, js_stats = apply_js_mask_to_policy_loss(
                            pg_losses=pg_losses_per_token,
                            logits=logits,
                            group_index=micro_group_index,
                            response_mask=response_mask,
                            temperature=temperature,
                            select_ratio=self.js_mask.select_ratio,
                            select_mode=self.js_mask.select_mode,
                            renormalize=self.js_mask.renormalize
                        )
                        
                        # 计算平均损失
                        pg_loss = masked_pg_loss.sum() / (response_mask.sum() + 1e-8)
                        pg_clipfrac = verl_F.masked_mean(
                            torch.gt(pg_losses2, pg_losses).float(), response_mask
                        )
                        
                        # 记录JS掩码统计
                        js_stats['js_mask/active'] = 1.0
                        append_to_dict(metrics, js_stats)

                # ========== Entropy Mask (fallback) ==========
                elif self.entropy_mask_enable:
                    mask_train = response_mask.clone()
                    B, L = entropy.shape
                    num_mask = max(int(L * self.entropy_mask_ratio), self.entropy_mask_min_tokens)
                    if num_mask < L:
                        if self.entropy_mask_mode == 'high':
                            entropy_sorted_idx = torch.argsort(entropy, dim=-1, descending=True)
                        else:
                            entropy_sorted_idx = torch.argsort(entropy, dim=-1, descending=False)
                        mask_idx = entropy_sorted_idx[:, :num_mask]
                        mask_train.scatter_(dim=1, index=mask_idx, src=torch.zeros_like(mask_idx, dtype=mask_train.dtype))
                    
                    pg_loss, pg_clipfrac, ppo_kl = core_algos.compute_policy_loss(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=advantages,
                        eos_mask=mask_train,
                        cliprange=clip_ratio
                    )
                
                # ========== Standard GRPO (no mask) ==========
                else:
                    pg_loss, pg_clipfrac, ppo_kl = core_algos.compute_policy_loss(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=advantages,
                        eos_mask=response_mask,
                        cliprange=clip_ratio
                    )

                # Entropy regularization (always on response_mask)
                entropy_loss = verl_F.masked_mean(entropy, response_mask)
                policy_loss = pg_loss - entropy_loss * entropy_coeff

                if self.config.use_kl_loss and 'ref_log_prob' in data.batch:
                    ref_log_prob = data['ref_log_prob']
                    kld = core_algos.kl_penalty(
                        logprob=log_prob,
                        ref_logprob=ref_log_prob,
                        kl_penalty=self.config.kl_loss_type
                    )
                    kl_loss = masked_mean(kld, response_mask)
                    policy_loss = policy_loss - kl_loss * self.config.kl_loss_coef
                    metrics['actor/kl_loss'] = kl_loss.detach().item()
                    metrics['actor/kl_coef'] = self.config.kl_loss_coef

                (policy_loss / self.gradient_accumulation).backward()

                metrics_record = {
                    'actor/entropy_loss': entropy_loss.detach().item(),
                    'actor/pg_loss': pg_loss.detach().item(),
                    'actor/pg_clipfrac': pg_clipfrac.detach().item(),
                    'actor/ppo_kl': ppo_kl.detach().item(),
                    'actor/entropy_all': verl_F.masked_mean(entropy, response_mask).detach().item(),
                }
                
                # Note: Do NOT add mask type string to metrics - it breaks reduce_metrics()
                # which uses np.mean() and cannot handle string values
                append_to_dict(metrics, metrics_record)

            grad_norm = self._optimizer_step()
            append_to_dict(metrics, {'actor/grad_norm': grad_norm.detach().item()})
            self.actor_optimizer.zero_grad()

        # Increment JS mask step counter after each update
        if self.js_mask is not None:
            self.js_mask.step()

        return metrics
