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
S2T (Silencing Spurious Tokens) Mask Mechanism

This module implements the S2T mechanism to identify and silence spurious tokens
during PPO training based on three conditions:
1. Low probability: p(t|s) < τp
2. Low entropy: H(t|s) < τH
3. Positive advantage: A(t|s) > 0

Tokens satisfying all three conditions are marked as spurious and silenced (gradient set to 0).
"""

import torch
from verl.utils.torch_functional import masked_mean


def compute_s2t_mask(
    probs: torch.Tensor,
    entropys: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    prob_threshold: float = 0.1,
    entropy_threshold: float = 1.0,
) -> torch.Tensor:
    """
    Compute S2T (Silencing Spurious Tokens) mask.
    
    A token is marked as spurious (mask=0) if ALL three conditions are met:
    1. p(t|s) < prob_threshold (low probability)
    2. H(t|s) < entropy_threshold (low entropy)
    3. A(t|s) > 0 (positive advantage)
    
    Args:
        probs (torch.Tensor): 
            Token probabilities from the old policy, shape (batch_size, response_length)
        entropys (torch.Tensor):
            Token-level entropy, shape (batch_size, response_length)
        advantages (torch.Tensor):
            Advantage estimates, shape (batch_size, response_length)
        response_mask (torch.Tensor):
            Response mask indicating valid tokens, shape (batch_size, response_length)
        prob_threshold (float, optional):
            Threshold τp for low probability detection. Defaults to 0.1.
        entropy_threshold (float, optional):
            Threshold τH for low entropy detection. Defaults to 1.0.
    
    Returns:
        s2t_mask (torch.Tensor):
            S2T mask where 1=keep (normal token), 0=silence (spurious token),
            shape (batch_size, response_length)
        spurious_stats (dict):
            Statistics about spurious tokens for logging
    """
    # Condition 1: Low probability - p(t|s) < τp
    low_prob = probs < prob_threshold
    
    # Condition 2: Low entropy - H(t|s) < τH
    low_entropy = entropys < entropy_threshold
    
    # Condition 3: Positive advantage - A(t|s) > 0
    positive_adv = advantages > 0
    
    # A token is spurious if ALL three conditions are satisfied
    spurious_mask = low_prob & low_entropy & positive_adv
    
    # Invert to get S2T mask: 1=keep (normal), 0=silence (spurious)
    # Also apply response_mask to ensure we only consider valid response tokens
    s2t_mask = (~spurious_mask).to(response_mask.dtype) * response_mask
    
    # Compute statistics for logging
    with torch.no_grad():
        total_valid_tokens = response_mask.sum().item()
        spurious_count = spurious_mask.sum().item()
        spurious_ratio = spurious_count / max(total_valid_tokens, 1)
        
        # Compute statistics per condition
        low_prob_count = (low_prob & response_mask.bool()).sum().item()
        low_entropy_count = (low_entropy & response_mask.bool()).sum().item()
        positive_adv_count = (positive_adv & response_mask.bool()).sum().item()
        
        spurious_stats = {
            "s2t/total_valid_tokens": total_valid_tokens,
            "s2t/spurious_count": spurious_count,
            "s2t/spurious_ratio": spurious_ratio,
            "s2t/low_prob_count": low_prob_count,
            "s2t/low_entropy_count": low_entropy_count,
            "s2t/positive_adv_count": positive_adv_count,
            "s2t/kept_tokens": total_valid_tokens - spurious_count,
            "s2t/kept_ratio": 1.0 - spurious_ratio,
        }
    
    return s2t_mask, spurious_stats


def apply_s2t_to_policy_loss(
    pg_losses: torch.Tensor,
    probs: torch.Tensor,
    entropys: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    prob_threshold: float = 0.1,
    entropy_threshold: float = 1.0,
    renormalize: bool = True,
) -> tuple[torch.Tensor, dict]:
    """
    Apply S2T mask to policy loss and optionally renormalize.
    
    Args:
        pg_losses (torch.Tensor):
            Per-token policy losses, shape (batch_size, response_length)
        probs (torch.Tensor):
            Token probabilities from old policy, shape (batch_size, response_length)
        entropys (torch.Tensor):
            Token-level entropy, shape (batch_size, response_length)
        advantages (torch.Tensor):
            Advantage estimates, shape (batch_size, response_length)
        response_mask (torch.Tensor):
            Response mask, shape (batch_size, response_length)
        prob_threshold (float, optional):
            Probability threshold τp. Defaults to 0.1.
        entropy_threshold (float, optional):
            Entropy threshold τH. Defaults to 1.0.
        renormalize (bool, optional):
            If True, renormalize the loss to preserve total update magnitude.
            Defaults to True.
    
    Returns:
        masked_pg_losses (torch.Tensor):
            Policy losses with S2T mask applied
        s2t_stats (dict):
            Statistics for logging
    """
    # Compute S2T mask
    s2t_mask, s2t_stats = compute_s2t_mask(
        probs, entropys, advantages, response_mask,
        prob_threshold, entropy_threshold
    )
    
    # Apply S2T mask to policy losses (silence spurious tokens)
    masked_pg_losses = pg_losses * s2t_mask
    
    # Renormalize to preserve total update magnitude
    if renormalize and s2t_stats["s2t/kept_tokens"] > 0:
        # Compute normalization factor: total_valid / kept_tokens
        normalization_factor = s2t_stats["s2t/total_valid_tokens"] / max(
            s2t_stats["s2t/kept_tokens"], 1
        )
        masked_pg_losses = masked_pg_losses * normalization_factor
        s2t_stats["s2t/normalization_factor"] = normalization_factor
    else:
        s2t_stats["s2t/normalization_factor"] = 1.0
    
    return masked_pg_losses, s2t_stats


def compute_s2t_entropy_mask(
    logits: torch.Tensor,
    probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    entropy_threshold: float = 1.0,
    prob_threshold: float = 0.1,
) -> tuple[torch.Tensor, dict]:
    """
    Alternative S2T mask computation using logits for more accurate entropy calculation.
    
    Args:
        logits (torch.Tensor):
            Logits from the model, shape (batch_size, response_length, vocab_size)
        probs (torch.Tensor):
            Token probabilities, shape (batch_size, response_length)
        advantages (torch.Tensor):
            Advantage estimates, shape (batch_size, response_length)
        response_mask (torch.Tensor):
            Response mask, shape (batch_size, response_length)
        entropy_threshold (float, optional):
            Entropy threshold τH. Defaults to 1.0.
        prob_threshold (float, optional):
            Probability threshold τp. Defaults to 0.1.
    
    Returns:
        s2t_mask (torch.Tensor):
            S2T mask where 1=keep, 0=silence
        s2t_stats (dict):
            Statistics for logging
    """
    # Compute per-token entropy from logits
    # Entropy H = -sum(p * log(p)) over vocab dimension
    log_probs = torch.log_softmax(logits, dim=-1)  # (bs, seq_len, vocab)
    probs_full = torch.softmax(logits, dim=-1)  # (bs, seq_len, vocab)
    token_entropy = -(probs_full * log_probs).sum(dim=-1)  # (bs, seq_len)
    
    # Use pre-computed entropy if provided, otherwise compute from logits
    if entropys is not None:
        token_entropy = entropys
    
    # Compute S2T mask using the three conditions
    s2t_mask, s2t_stats = compute_s2t_mask(
        probs, token_entropy, advantages, response_mask,
        prob_threshold, entropy_threshold
    )
    
    return s2t_mask, s2t_stats
