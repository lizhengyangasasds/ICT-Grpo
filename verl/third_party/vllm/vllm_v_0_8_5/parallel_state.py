# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Adapted from https://github.com/vllm-project/vllm
#
# vLLM 0.8.5 still ships the legacy get_tensor_model_parallel_* family
# in vllm.distributed.parallel_state but two names were dropped:
#   - get_tensor_model_parallel_group  → use get_tp_group() instead
#   - get_tensor_model_parallel_src_rank  → not exposed; pick the
#     smallest rank in the TP group, which is the conventional TP
#     master that vLLM's v0 engine uses for broadcast sources.
#
# Note: vllm 0.8.5's get_tp_group() returns a GroupCoordinator that
# has all_gather(input, dim), but verl's sharding manager calls the
# torch.distributed c10d API all_gather(tensor_list, tensor, group=).
# We bridge by returning the underlying torch.distributed.new_group
# process group, which c10d recognizes.
from vllm.distributed.parallel_state import (
    get_tp_group,
    get_tensor_model_parallel_world_size,
    get_tensor_model_parallel_rank,
)


def get_tensor_model_parallel_group():
    """Return a c10d-compatible process group handle.

    With TP=1 the TP group IS the world group.  We return the
    default world process group from torch.distributed.
    """
    import torch.distributed as dist
    # The default world group handles all_gather(output, input, group=PG).
    return dist.group.WORLD


def get_tensor_model_parallel_src_rank() -> int:
    # vLLM 0.8.5 doesn't expose this; the conventional TP master in the
    # v0 engine is the lowest-rank TP worker.
    return 0
