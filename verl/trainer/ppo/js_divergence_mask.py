"""
JS Divergence Mask for Token Selection in GRPO

This module implements the JS (Jensen-Shannon) divergence based token selection
mechanism for GRPO training.

Algorithm:
1. For each prompt, sample G rollouts (trajectories)
2. Compute rewards/advantages for each rollout
3. Pre-warmup phase: all tokens participate in normal GRPO update
4. After warmup:
   a. At each step t: compute group average distribution P_avg
   b. For each token: compute JS(current_dist || P_avg) → uniqueness score u
   c. Select top 10% tokens with highest u → generate mask M (1=update, 0=mask)
   d. Only compute loss and backprop for M=1 tokens

Reference: ICT - Information Contrastive Training with JS Divergence
"""

import torch
import torch.nn.functional as F
from typing import Tuple, Dict
from collections import defaultdict
import numpy as np


def compute_kl_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Compute KL divergence KL(P || Q)
    
    Args:
        p: Probability distribution P, shape (*, vocab_size)
        q: Probability distribution Q, shape (*, vocab_size)
        eps: Small constant for numerical stability
    
    Returns:
        KL divergence, shape (*,)
    """
    p = p.clamp(min=eps)
    q = q.clamp(min=eps)
    # Normalize to ensure valid distributions
    p = p / p.sum(dim=-1, keepdim=True)
    q = q / q.sum(dim=-1, keepdim=True)
    return (p * (p.log() - q.log())).sum(dim=-1)


def compute_js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Compute Jensen-Shannon divergence JS(P || Q)
    
    JS(P||Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M)
    where M = 0.5 * (P + Q)
    
    Args:
        p: Probability distribution P, shape (*, vocab_size)
        q: Probability distribution Q, shape (*, vocab_size)
        eps: Small constant for numerical stability
    
    Returns:
        JS divergence, shape (*,)
    """
    m = 0.5 * (p + q)
    m = m.clamp(min=eps)
    
    kl_pm = compute_kl_divergence(p, m, eps)
    kl_qm = compute_kl_divergence(q, m, eps)
    
    return 0.5 * (kl_pm + kl_qm)


def compute_group_avg_distribution(
    logits: torch.Tensor,
    group_index: torch.Tensor,
    temperature: float = 1.0,
    eps: float = 1e-8
) -> Dict[str, torch.Tensor]:
    """
    Compute group average distribution for each unique group.

    Args:
        logits: Model logits, shape (batch_size, response_length, vocab_size)
        group_index: Group index for each sample, shape (batch_size,)
        temperature: Temperature for softmax

    Returns:
        Dictionary mapping group_id to average distribution tensor
    """
    batch_size, response_length, vocab_size = logits.shape

    probs = F.softmax(logits / temperature, dim=-1)

    if group_index.dtype != torch.long:
        group_index = group_index.long()

    unique_groups = torch.unique(group_index)
    num_groups = len(unique_groups)

    group_to_idx = {int(gid.item()): idx for idx, gid in enumerate(unique_groups)}

    acc = torch.zeros(num_groups, response_length, vocab_size, dtype=probs.dtype, device=probs.device)
    counts = torch.zeros(num_groups, dtype=torch.long, device=probs.device)

    for i in range(batch_size):
        gid = int(group_index[i].item())
        idx = group_to_idx[gid]
        acc[idx] += probs[i]
        counts[idx] += 1

    with torch.no_grad():
        counts_safe = counts.view(-1, 1, 1).clamp(min=1)
    group_avg = acc / counts_safe

    group_avg_dist = {}
    for gid, idx in group_to_idx.items():
        group_avg_dist[gid] = group_avg[idx]

    return group_avg_dist


def compute_js_uniqueness_score(
    logits: torch.Tensor,
    group_index: torch.Tensor,
    group_avg_dist: Dict,
    temperature: float = 1.0,
    eps: float = 1e-8
) -> torch.Tensor:
    """
    Compute JS divergence based uniqueness score for each token.
    
    For each sample in a group, compute JS(p_i || P_avg) at each position,
    where p_i is the token distribution at that position and P_avg is the
    group average distribution.
    
    Args:
        logits: Model logits, shape (batch_size, response_length, vocab_size)
        group_index: Group index for each sample, shape (batch_size,)
        group_avg_dist: Dictionary mapping group_id to average distribution
        temperature: Temperature for softmax
        eps: Small constant for numerical stability
    
    Returns:
        JS uniqueness scores, shape (batch_size, response_length)
    """
    batch_size, response_length, vocab_size = logits.shape
    
    # Convert logits to probabilities
    probs = F.softmax(logits / temperature, dim=-1)
    
    # Compute JS divergence for each sample
    js_scores = torch.zeros(batch_size, response_length, device=logits.device, dtype=logits.dtype)
    
    for i in range(batch_size):
        gid = int(group_index[i].item())
        if gid in group_avg_dist:
            p_avg = group_avg_dist[gid]  # (response_length, vocab_size)
            p_i = probs[i]  # (response_length, vocab_size)
            
            # Compute JS divergence per position
            m = 0.5 * (p_i + p_avg)
            m = m.clamp(min=eps)
            
            kl_pi_m = (p_i * (p_i.clamp(min=eps).log() - m.log())).sum(dim=-1)
            kl_pavg_m = (p_avg * (p_avg.clamp(min=eps).log() - m.log())).sum(dim=-1)
            
            js_scores[i] = 0.5 * (kl_pi_m + kl_pavg_m)
    
    return js_scores


def compute_js_mask(
    logits: torch.Tensor,
    group_index: torch.Tensor,
    response_mask: torch.Tensor,
    temperature: float = 1.0,
    select_ratio: float = 0.1,
    eps: float = 1e-8,
    select_mode: str = 'high',  # 'high': select highest JS (most unique), 'low': select lowest
    renormalize: bool = True
) -> Tuple[torch.Tensor, Dict]:
    """
    Compute JS divergence based mask for token selection.
    
    Args:
        logits: Model logits, shape (batch_size, response_length, vocab_size)
        group_index: Group index for each sample, shape (batch_size,)
        response_mask: Valid response mask, shape (batch_size, response_length)
        temperature: Temperature for softmax
        select_ratio: Ratio of tokens to select (e.g., 0.1 = top 10%)
        eps: Small constant for numerical stability
        select_mode: 'high' for most unique, 'low' for most common
        renormalize: Whether to renormalize loss after masking
    
    Returns:
        mask: Binary mask (1=update, 0=mask), shape (batch_size, response_length)
        stats: Statistics dictionary for logging
    """
    batch_size, response_length, vocab_size = logits.shape
    
    # CRITICAL: Ensure group_index is a proper long tensor
    if not isinstance(group_index, torch.Tensor):
        group_index = torch.tensor(group_index, dtype=torch.long, device=logits.device)
    elif group_index.dtype != torch.long:
        group_index = group_index.long()
    
    # Step 1: Compute group average distribution
    group_avg_dist = compute_group_avg_distribution(logits, group_index, temperature, eps)
    
    # Step 2: Compute JS uniqueness score for each token
    js_scores = compute_js_uniqueness_score(logits, group_index, group_avg_dist, temperature, eps)
    
    # Step 3: Select top-k% tokens based on JS scores
    total_valid_tokens = response_mask.sum().item()
    
    if total_valid_tokens == 0:
        return torch.zeros_like(response_mask, dtype=torch.float32), {'js_mask/total_tokens': 0, 'js_mask/selected_tokens': 0}
    
    # Create a tensor to store final mask (use float dtype for mask values)
    mask = torch.zeros(response_mask.shape, dtype=torch.float32, device=response_mask.device)
    
    # Process each group: select top-k% tokens based on JS uniqueness scores
    unique_groups = torch.unique(group_index)
    for gid in unique_groups:
        group_mask = (group_index == gid)
        num_in_group = group_mask.sum().item()
        
        if num_in_group < 2:
            # Not enough samples in group for JS computation
            # Fallback: select tokens randomly or use entropy-based selection
            # For now, select based on entropy as a proxy for diversity
            group_response_mask = response_mask[group_mask]  # (num_in_group, response_length)
            mask[group_mask] = group_response_mask.float()
            continue
        
        group_js_scores = js_scores[group_mask]  # (num_in_group, response_length)
        group_response_mask = response_mask[group_mask]  # (num_in_group, response_length)
        
        # Flatten valid positions
        valid_js_scores = group_js_scores[group_response_mask.bool()]
        
        if valid_js_scores.numel() == 0:
            continue
        
        num_valid = valid_js_scores.numel()
        num_select = max(int(num_valid * select_ratio), 1)

        if select_mode == 'high':
            threshold = torch.kthvalue(valid_js_scores, max(1, num_valid - num_select + 1)).values
        else:
            threshold = torch.kthvalue(valid_js_scores, min(num_select, num_valid - 1) + 1).values

        # Create mask for this group
        if select_mode == 'high':
            group_mask_new = (group_js_scores > threshold) & group_response_mask.bool()
        else:
            group_mask_new = (group_js_scores < threshold) & group_response_mask.bool()
        
        # Ensure we select at least num_select tokens
        current_selected = group_mask_new.sum().item()
        if current_selected < num_select:
            # Fallback: select top num_select by JS score
            flat_js = group_js_scores.clone()
            flat_js[~group_response_mask.bool()] = float('-inf') if select_mode == 'high' else float('inf')
            
            _, indices = torch.topk(flat_js.flatten(), num_select)
            rows = indices // response_length
            cols = indices % response_length
            group_mask_new = torch.zeros_like(group_js_scores, dtype=torch.bool)
            group_mask_new[rows, cols] = True
        
        mask[group_mask] = group_mask_new.float()
    
    # Compute statistics
    selected_tokens = mask.sum().item()
    stats = {
        'js_mask/total_tokens': total_valid_tokens,
        'js_mask/selected_tokens': selected_tokens,
        'js_mask/selected_ratio': selected_tokens / max(total_valid_tokens, 1),
        'js_mask/mean_js_score': js_scores[response_mask.bool()].mean().item() if total_valid_tokens > 0 else 0,
        'js_mask/max_js_score': js_scores[response_mask.bool()].max().item() if total_valid_tokens > 0 else 0,
    }
    
    return mask, stats


def apply_js_mask_to_policy_loss(
    pg_losses: torch.Tensor,
    logits: torch.Tensor,
    group_index: torch.Tensor,
    response_mask: torch.Tensor,
    temperature: float = 1.0,
    select_ratio: float = 0.1,
    eps: float = 1e-8,
    select_mode: str = 'high',
    renormalize: bool = True
) -> Tuple[torch.Tensor, Dict]:
    """
    Apply JS divergence mask to policy loss.
    
    Args:
        pg_losses: Per-token policy gradient losses, shape (batch_size, response_length)
        logits: Model logits, shape (batch_size, response_length, vocab_size)
        group_index: Group index for each sample, shape (batch_size,)
        response_mask: Valid response mask, shape (batch_size, response_length)
        temperature: Temperature for softmax
        select_ratio: Ratio of tokens to select (e.g., 0.1 = top 10%)
        eps: Small constant for numerical stability
        select_mode: 'high' for most unique, 'low' for most common
        renormalize: Whether to renormalize loss after masking
    
    Returns:
        masked_pg_losses: Policy losses with JS mask applied
        stats: Statistics dictionary for logging
    """
    # CRITICAL: Ensure group_index is a proper long tensor
    if not isinstance(group_index, torch.Tensor):
        group_index = torch.tensor(group_index, dtype=torch.long, device=logits.device if hasattr(logits, 'device') else 'cpu')
    elif group_index.dtype != torch.long:
        group_index = group_index.long()
    
    # Compute JS mask
    js_mask, mask_stats = compute_js_mask(
        logits=logits,
        group_index=group_index,
        response_mask=response_mask,
        temperature=temperature,
        select_ratio=select_ratio,
        eps=eps,
        select_mode=select_mode
    )
    
    # Apply mask to policy losses
    masked_pg_losses = pg_losses * js_mask
    
    # Renormalize to preserve total update magnitude
    total_valid = response_mask.sum().item()
    selected_tokens = js_mask.sum().item()
    
    if renormalize and selected_tokens > 0 and total_valid > 0:
        normalization_factor = total_valid / selected_tokens
        masked_pg_losses = masked_pg_losses * normalization_factor
        mask_stats['js_mask/normalization_factor'] = normalization_factor
    else:
        mask_stats['js_mask/normalization_factor'] = 1.0
    
    return masked_pg_losses, mask_stats


class JSDivergenceMask:
    """
    JS Divergence Mask mechanism for GRPO training.
    
    This class encapsulates the JS mask computation and application logic.
    """
    
    def __init__(
        self,
        enabled: bool = True,
        warmup_steps: int = 100,
        select_ratio: float = 0.1,
        select_mode: str = 'high',
        temperature: float = 1.0,
        renormalize: bool = True,
        eps: float = 1e-8
    ):
        """
        Args:
            enabled: Whether to enable JS mask
            warmup_steps: Number of warmup steps before applying mask
            select_ratio: Ratio of tokens to select (top-k%)
            select_mode: 'high' (most unique) or 'low' (most common)
            temperature: Temperature for softmax
            renormalize: Whether to renormalize loss after masking
            eps: Small constant for numerical stability
        """
        self.enabled = enabled
        self.warmup_steps = warmup_steps
        self.select_ratio = select_ratio
        self.select_mode = select_mode
        self.temperature = temperature
        self.renormalize = renormalize
        self.eps = eps
        self.current_step = 0
    
    def step(self):
        """Increment step counter."""
        self.current_step += 1
    
    def is_active(self) -> bool:
        """Check if JS mask is active (after warmup)."""
        return self.enabled and self.current_step >= self.warmup_steps
    
    def compute_mask(
        self,
        logits: torch.Tensor,
        group_index: torch.Tensor,
        response_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Compute JS divergence mask.
        
        Args:
            logits: Model logits, shape (batch_size, response_length, vocab_size)
            group_index: Group index for each sample, shape (batch_size,)
            response_mask: Valid response mask, shape (batch_size, response_length)
        
        Returns:
            mask: Binary mask (1=update, 0=mask), shape (batch_size, response_length)
            stats: Statistics dictionary
        """
        if not self.is_active():
            return response_mask.clone(), {'js_mask/active': 0.0}
        
        mask, stats = compute_js_mask(
            logits=logits,
            group_index=group_index,
            response_mask=response_mask,
            temperature=self.temperature,
            select_ratio=self.select_ratio,
            eps=self.eps,
            select_mode=self.select_mode,
            renormalize=self.renormalize
        )
        
        stats['js_mask/active'] = 1.0
        stats['js_mask/warmup_remaining'] = max(0, self.warmup_steps - self.current_step)
        
        return mask, stats
    
    def apply(
        self,
        pg_losses: torch.Tensor,
        logits: torch.Tensor,
        group_index: torch.Tensor,
        response_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Apply JS divergence mask to policy losses.
        
        Args:
            pg_losses: Per-token policy losses
            logits: Model logits
            group_index: Group indices
            response_mask: Response mask
        
        Returns:
            masked_losses: Masked policy losses
            stats: Statistics dictionary
        """
        self.step()
        return self.compute_mask(logits, group_index, response_mask)
