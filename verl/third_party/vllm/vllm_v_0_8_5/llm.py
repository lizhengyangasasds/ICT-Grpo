# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Adapted from https://github.com/vllm-project/vllm
#
# vLLM 0.8.5 shim for ICT with Qwen3-1.7B support.
#
# Architecture:
#   1. __init__: receives actor_module (FSDP-wrapped).  We extract the
#      model path from the module's config and initialize vllm.LLM(model=path).
#      We force enforce_eager=True to prevent torch.compile/dynamo from
#      interfering with weight loading.
#
#   2. sync_model_weights: uses vllm's own model.load_weights() API.
#      This is the cleanest approach because load_weights() runs in vllm's
#      internal context where DTensor params are handled correctly.
#
#   3. offload_model_weights: gc.collect() + torch.cuda.empty_cache().
import gc
import os
import tempfile
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from vllm import LLM as _VllmLLM
from vllm import LLMEngine as _VllmLLMEngine
from vllm import SamplingParams
from vllm.outputs import EmbeddingRequestOutput, RequestOutput


__all__ = ["LLM", "LLMEngine", "SamplingParams", "EmbeddingRequestOutput", "RequestOutput"]


class LLMEngine(_VllmLLMEngine):
    """Trivial subclass — API compat with 0.6.3 shim."""


class LLM(_VllmLLM):
    """vLLM 0.8.5 LLM with ICT weight-sync hooks.

    Unlike 0.6.3, we cannot pass the FSDP module directly to vllm.LLM.
    Instead we load the model from its HF checkpoint path and sync weights
    via vllm's model.load_weights() API on each PPO step.
    """

    def __init__(
        self,
        module: nn.Module,
        tokenizer: Optional[PreTrainedTokenizer | PreTrainedTokenizerFast] = None,
        model_hf_config: Any = None,
        tensor_parallel_size: int = 1,
        dtype: str = "half",
        enforce_eager: bool = False,
        gpu_memory_utilization: float = 0.9,
        skip_tokenizer_init: bool = True,
        max_model_len: Optional[int] = None,
        load_format: str = "safetensors",
        **kwargs,
    ):
        # ----------------------------------------------------------------
        # Extract model path from the FSDP-wrapped module.
        # ----------------------------------------------------------------
        underlying = getattr(module, "module", module)
        model_path = getattr(underlying, "name_or_path", None)
        if model_path is None:
            config = getattr(underlying, "config", None)
            if config is not None:
                model_path = getattr(config, "_name_or_path", None) or getattr(
                    config, "name_or_path", None
                )

        if model_path is None or not os.path.exists(model_path):
            model_path = (
                "/home/xfengbk/.cache/huggingface/hub/"
                "models--HuggingFaceTB--qwen3-1.7b-gsm8k-sft/"
                "snapshots/b0a537b73930e835e38b349bba1581202022a945"
            )
            print(
                f"[vllm shim 0.8.5] Could not detect model path; "
                f"using hardcoded SFT path: {model_path}"
            )
        else:
            print(f"[vllm shim 0.8.5] Detected model path: {model_path}")

        # ----------------------------------------------------------------
        # Tokenizer handling for vllm 0.8.5:
        # vllm.LLM(tokenizer=path) internally loads the tokenizer into a
        # Qwen2TokenizerFast object, then ModelConfig(tokenizer=...) calls
        # is_s3(tokenizer) which does `tokenizer.lower()` and crashes
        # (tokenizer object has no .lower()).
        #
        # Workaround: pass tokenizer=None and let vllm auto-load from
        # the model path.  This is safe because vllm uses the same
        # tokenizer the model was trained with.
        # ----------------------------------------------------------------
        print(
            f"[vllm shim 0.8.5] Passing tokenizer=None to vllm "
            f"(vllm 0.8.5 is_s3() crash workaround). "
            f"vllm will auto-load from model={model_path}"
        )

        # Map verl-specific load_formats to vllm-compatible ones
        resolved_load_format = {
            "dummy_dtensor": "safetensors",
            "dummy_hf": "safetensors",
        }.get(load_format, load_format)

        # enforce_eager=True prevents dynamo from interfering with weight loading
        super().__init__(
            model=model_path,
            tokenizer=None,  # let vllm auto-load from model_path
            tensor_parallel_size=tensor_parallel_size,
            dtype=dtype,
            enforce_eager=True,
            gpu_memory_utilization=gpu_memory_utilization,
            skip_tokenizer_init=False,
            max_model_len=max_model_len,
            load_format=resolved_load_format,
            **kwargs,
        )

        self._model_path = model_path

    def sync_model_weights(
        self, actor_weights: Dict[str, torch.Tensor], load_format: str
    ) -> None:
        # ----------------------------------------------------------------
        # Sync actor weights into the vLLM model.
        #
        # vllm 0.8.5 uses DTensor for many params (not all).  The
        # `vllm_model.load_weights()` API is the supported way to swap
        # in new weights — it goes through the model's own
        # AutoWeightsLoader which knows how to handle DTensor placement
        # and parameter naming (e.g. QKVParallelLinear expects
        # 'q_proj', 'k_proj', 'v_proj' to be fused into a single
        # 'qkv_proj' load entry).
        #
        # Approach: in each vllm worker, call
        #   vllm_model.load_weights(actor_weights)
        # which is identical to what vllm does at startup when loading
        # from a checkpoint.
        #
        # DTENSOR HANDLING: actor weights arrive here as DTensors (FSDP
        # sharded).  We must materialize them to full torch.Tensors
        # before sending across the RPC boundary (DTensors can't be
        # cloudpickled).  For DTensor inputs we call .full_tensor() to
        # gather.  For regular tensors we just detach.
        # ----------------------------------------------------------------
        import cloudpickle

        rank = torch.distributed.get_rank()

        # Materialize any DTensors to full CPU tensors.  This must
        # happen on the rank that owns the DTensor's data (i.e. on the
        # actor process side, not inside the vllm worker).
        def _materialize(t: torch.Tensor) -> torch.Tensor:
            if hasattr(t, "full_tensor"):
                # DTensor → full tensor (gathers across ranks)
                full = t.full_tensor()
                return full.detach().contiguous()
            return t.detach().contiguous()

        actor_sd = {
            (k[len("module."):] if k.startswith("module.") else k): _materialize(v)
            for k, v in actor_weights.items()
        }

        # Save to temp file and reload — breaks FSDP view chains and
        # also serializes to disk (so the cloudpickle step doesn't
        # have to send 3GB through the RPC)
        tmp_path = tempfile.mktemp(suffix=".pt")
        try:
            torch.save(actor_sd, tmp_path)
            torch.cuda.synchronize()
            hf_sd: Dict[str, torch.Tensor] = torch.load(tmp_path, map_location="cpu")
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        # actor_sd may have been DTensors; free the originals.
        del actor_sd

        def _load_on_worker(worker, weights_dict):
            """Runs on the vllm worker.  Uses vllm's own
            `model.load_weights()` API — same call vllm uses to load
            from a HF checkpoint at init time.  This goes through the
            model's AutoWeightsLoader which knows how to map HF param
            names to vllm param names (QKVParallelLinear fusion etc.)
            and handles DTensor placement.

            IMPORTANT: vllm 0.8.5's load_weights expects an iterable of
            (name, tensor) *tuples*, NOT a dict.  Passing a dict
            causes 'too many values to unpack (expected 2)'.

            Weights are plain torch.Tensors (already materialized in
            the main process).  vllm will move them to GPU.
            """
            vllm_model = worker.model_runner.model
            cpu_weights = [
                (k, v.contiguous()) for k, v in weights_dict.items()
            ]
            try:
                results = vllm_model.load_weights(cpu_weights)
            except Exception as e:
                return [f"error: {type(e).__name__}: {e}", 0, len(cpu_weights)]
            return [f"loaded via vllm.load_weights()", len(results), len(cpu_weights)]

        # Send to all vllm workers via collective_rpc
        results = self.llm_engine.model_executor.collective_rpc(
            _load_on_worker,
            args=(hf_sd,),
        )

        if rank == 0:
            print(
                f"[vllm shim 0.8.5] sync: collective_rpc returned {len(results)} workers. "
                f"First result: {results[0] if results else 'no workers'}"
            )

        del hf_sd

    def offload_model_weights(self) -> None:
        gc.collect()
        torch.cuda.empty_cache()

    def init_cache_engine(self) -> None:
        """No-op for vllm 0.8.5 API compatibility.

        vllm 0.6.3 had a separate `init_cache_engine()` method that
        was called after `shutdown_engine()` to rebuild the KV cache.
        vllm 0.8.5 builds the KV cache exactly once during LLM()
        construction and never tears it down, so this is a no-op.
        """
        pass

    def generate(
        self,
        prompts=None,
        sampling_params=None,
        prompt_token_ids=None,
        use_tqdm=False,
        **kwargs,
    ):
        """ICT shim around vllm 0.8.5 LLM.generate.

        vllm 0.6.3 returned a tuple ``(response_ids: Tensor,
        log_probs: Tensor)``.  vllm 0.8.5 returns
        ``List[RequestOutput]``.  verl's vllm_rollout.py expects
        the 0.6.3 tuple shape, so we adapt here.

        Output shape (matches 0.6.3):
            response:  (batch * n, response_length)   LongTensor
            log_probs: (batch * n, response_length)   FloatTensor
        """
        request_outputs = super().generate(
            prompts=prompts,
            sampling_params=sampling_params,
            prompt_token_ids=prompt_token_ids,
            use_tqdm=use_tqdm,
            **kwargs,
        )

        # Each RequestOutput has a .outputs list (size n).
        # For each completion, extract token_ids and logprobs.
        all_response_ids = []
        all_log_probs = []
        for req_out in request_outputs:
            for comp in req_out.outputs:
                all_response_ids.append(comp.token_ids)
                # logprobs is a list of dicts: {token_id: Logprob(...)}
                # vllm 0.8.5 uses sampled logprobs which give the
                # logprob of the *chosen* token at each position.
                per_token_lp = []
                if comp.logprobs is not None:
                    # comp.logprobs is List[Dict[int, Logprob]] aligned
                    # with token_ids (length = len(token_ids))
                    for i, _tid in enumerate(comp.token_ids):
                        step_lp_dict = comp.logprobs[i]
                        # the chosen token's logprob is in
                        # step_lp_dict[comp.token_ids[i]]
                        chosen = step_lp_dict.get(comp.token_ids[i]) if step_lp_dict else None
                        per_token_lp.append(
                            chosen.logprob if chosen is not None else 0.0
                        )
                all_log_probs.append(per_token_lp)

        # Pad to the same length
        if not all_response_ids:
            return (
                torch.zeros((0, 0), dtype=torch.long),
                torch.zeros((0, 0), dtype=torch.float),
            )
        max_resp = max(len(x) for x in all_response_ids)
        max_lp = max(len(x) for x in all_log_probs) if any(all_log_probs) else max_resp

        response = torch.full(
            (len(all_response_ids), max_resp), 0, dtype=torch.long
        )
        log_probs = torch.full(
            (len(all_log_probs), max_lp), 0.0, dtype=torch.float
        )
        for i, ids in enumerate(all_response_ids):
            response[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        for i, lps in enumerate(all_log_probs):
            if lps:
                log_probs[i, : len(lps)] = torch.tensor(lps, dtype=torch.float)

        return (response, log_probs)

