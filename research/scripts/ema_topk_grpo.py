"""EMA-anchor Top-K KL extension for TRL AsyncGRPOTrainer (trl==1.21.0).

Embedded into the generated async GRPO script by build_remote.py.
Keeps an exponential moving average anchor model (theta_ema <- alpha * theta_ema + (1 - alpha) * theta)
and adds a proper non-negative Top-K + tail reverse KL penalty using TRL's native
fused_lm_head `score_ids` path so no full [T, V] logits tensor is materialized.
"""
import contextlib
import copy
import math


def compute_topk_kl_from_logprobs(pol_top_logp, ref_top_logp, eps=1e-7):
    """Exact reverse KL on the (K+1)-outcome coarse-grained distribution (Top-K + tail).

    Args:
        pol_top_logp: Tensor[N, K] policy log-probs at the K anchor-selected token IDs (with grad).
        ref_top_logp: Tensor[N, K] EMA anchor log-probs at the same K token IDs (detached).
    Returns:
        Tensor[N] non-negative per-token KL divergence in nats.
    """
    import torch

    pol_lp = pol_top_logp.float()
    ref_lp = ref_top_logp.float().detach()
    p_top = pol_lp.exp()
    q_top = ref_lp.exp()
    p_tail = (1.0 - p_top.sum(dim=-1)).clamp(min=eps)
    q_tail = (1.0 - q_top.sum(dim=-1)).clamp(min=eps)
    kl_top = (p_top * (pol_lp - ref_lp)).sum(dim=-1)
    kl_tail = p_tail * (p_tail.log() - q_tail.log())
    return (kl_top + kl_tail).clamp(min=0.0)


def extract_ema_topk(ema_model, input_ids, position_ids, tree_kwargs, token_index, top_k=32, chunk_size=512):
    """Run EMA anchor backbone (bf16 autocast on CUDA for FlashAttention) + chunked LM-head projection on `token_index`."""
    import torch
    import torch.nn.functional as F

    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if input_ids.is_cuda
        else contextlib.nullcontext()
    )
    with torch.no_grad():
        with autocast_ctx:
            backbone = getattr(ema_model, "base_model", ema_model)
            backbone_out = backbone(
                input_ids=input_ids,
                position_ids=position_ids,
                use_cache=False,
                **tree_kwargs,
            )
            h_sel = backbone_out.last_hidden_state[0, token_index]
        lm_head = ema_model.get_output_embeddings()
        n_sel = h_sel.size(0)
        if n_sel == 0:
            empty_idx = torch.empty((0, top_k), dtype=torch.long, device=input_ids.device)
            empty_lp = torch.empty((0, top_k), dtype=torch.float32, device=input_ids.device)
            return empty_idx, empty_lp

        head_dtype = lm_head.weight.dtype
        idx_chunks, lp_chunks = [], []
        for start in range(0, n_sel, chunk_size):
            h_chunk = h_sel[start : start + chunk_size].to(dtype=head_dtype)
            logits = lm_head(h_chunk).float()
            log_probs = F.log_softmax(logits, dim=-1)
            k = min(int(top_k), log_probs.size(-1))
            top_lp, top_idx = torch.topk(log_probs, k=k, dim=-1)
            idx_chunks.append(top_idx)
            lp_chunks.append(top_lp)
        return torch.cat(idx_chunks, dim=0), torch.cat(lp_chunks, dim=0)


def update_ema_anchor(ema_model, policy_model, alpha=0.99):
    """In-place exponential moving average update: theta_ema <- alpha * theta_ema + (1 - alpha) * theta."""
    import torch

    src = getattr(policy_model, "module", policy_model)
    with torch.no_grad():
        for ema_p, pol_p in zip(ema_model.parameters(), src.parameters()):
            ema_p.data.mul_(alpha).add_(pol_p.data.to(device=ema_p.device, dtype=ema_p.dtype), alpha=1.0 - alpha)


def make_ema_topk_trainer_class(base_trainer_cls):
    """Create an AsyncGRPOTrainer subclass with EMA anchor + Top-K KL regularization."""
    import torch
    from transformers import TrainerCallback

    class _EMAAnchorCallback(TrainerCallback):
        def __init__(self, trainer_ref):
            self._trainer_ref = trainer_ref

        def on_step_end(self, args, state, control, **kwargs):
            tr = self._trainer_ref
            if tr.ema_model is not None and tr.kl_beta > 0.0:
                update_ema_anchor(tr.ema_model, tr.model, alpha=tr.ema_alpha)
                tr._ema_updates += 1
                mean_kl = (
                    sum(tr._step_kl_values) / len(tr._step_kl_values)
                    if tr._step_kl_values
                    else 0.0
                )
                tr._step_kl_values.clear()
                print(
                    f"[ema-kl] step={state.global_step} kl_top{tr.kl_top_k}={mean_kl:.6f} "
                    f"beta={tr.kl_beta} ema_alpha={tr.ema_alpha} updates={tr._ema_updates}",
                    flush=True,
                )

    class EMATopKAsyncGRPOTrainer(base_trainer_cls):
        def __init__(self, *args, kl_beta=0.0, ema_alpha=0.99, kl_top_k=32, kl_chunk_size=512, **kwargs):
            self.kl_beta = float(kl_beta)
            self.ema_alpha = float(ema_alpha)
            self.kl_top_k = int(kl_top_k)
            self.kl_chunk_size = int(kl_chunk_size)
            self.ema_model = None
            self._ema_updates = 0
            self._step_kl_values = []
            super().__init__(*args, **kwargs)
            if self.kl_beta > 0.0:
                if not (0.0 < self.ema_alpha < 1.0):
                    raise ValueError(f"ema_alpha must be in (0, 1), got {self.ema_alpha}")
                if self.kl_top_k < 1:
                    raise ValueError(f"kl_top_k must be >= 1, got {self.kl_top_k}")
                src = getattr(self.model, "module", self.model)
                self.ema_model = copy.deepcopy(src)
                self.ema_model.eval()
                for p in self.ema_model.parameters():
                    p.requires_grad_(False)
                self.add_callback(_EMAAnchorCallback(self))
                print(
                    f"[ema-kl] initialized EMA anchor (alpha={self.ema_alpha}, top_k={self.kl_top_k}, "
                    f"beta={self.kl_beta}, chunk={self.kl_chunk_size})",
                    flush=True,
                )

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if self.kl_beta <= 0.0 or self.ema_model is None:
                return super().compute_loss(
                    model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
                )

            from trl.trainer.async_grpo_trainer import unpad_tree

            mask_bool = inputs["attention_mask"].bool()
            selected = inputs["token_index"] >= 0
            input_ids = inputs["input_ids"][mask_bool].unsqueeze(0)
            position_ids = inputs["position_ids"][mask_bool].unsqueeze(0)
            shift_labels = inputs["shift_labels"][mask_bool].unsqueeze(0)
            token_index = inputs["token_index"][selected]
            old_log_probs = inputs["old_log_probs"][selected]
            advantages = inputs["advantages"][selected]
            counts = inputs["sampling_mask_counts"][mask_bool]
            width = int(counts.max())
            sampling_mask = None
            if width:
                candidates = inputs["sampling_mask"][inputs["sampling_mask"] >= 0]
                row = torch.repeat_interleave(torch.arange(len(counts), device=counts.device), counts)
                col = torch.arange(len(candidates), device=counts.device) - torch.repeat_interleave(
                    counts.cumsum(0) - counts, counts
                )
                sampling_mask = candidates.new_full((len(counts), width), -1)
                sampling_mask[row, col] = candidates
                sampling_mask = sampling_mask.unsqueeze(0)

            tree_kwargs = unpad_tree(inputs)
            top_idx, ref_top_logp = extract_ema_topk(
                self.ema_model,
                input_ids,
                position_ids,
                tree_kwargs,
                token_index,
                top_k=self.kl_top_k,
                chunk_size=self.kl_chunk_size,
            )
            ema_score_ids = torch.full(
                (1, input_ids.size(1), top_idx.size(-1)),
                -1,
                dtype=torch.long,
                device=input_ids.device,
            )
            if token_index.numel() > 0:
                ema_score_ids[0, token_index] = top_idx

            sampler_ids = inputs["sampler_ids"][mask_bool].unsqueeze(0) if self.args.score_centering else None
            if sampler_ids is not None:
                k_sampler = sampler_ids.size(-1)
                score_ids = torch.cat([sampler_ids, ema_score_ids], dim=-1)
            else:
                k_sampler = 0
                score_ids = ema_score_ids

            forward_start = time.time()
            router_kwargs = {"output_router_logits": True} if self.aux_loss_enabled else {}
            outputs = model(
                input_ids=input_ids,
                position_ids=position_ids,
                shift_labels=shift_labels,
                support_ids=sampling_mask,
                score_ids=score_ids,
                fused_lm_head=True,
                use_cache=False,
                **router_kwargs,
                **tree_kwargs,
            )
            log_probs = outputs.log_probs.flatten()[token_index]
            entropy = outputs.entropy.flatten()[token_index]
            self._last_forward_time_s = time.time() - forward_start

            log_ratio = log_probs - old_log_probs
            low, high = self.args.vllm_importance_sampling_clip_min, self.args.vllm_importance_sampling_clip_max
            max_log = math.log(torch.finfo(torch.float32).max) - 20
            metric_ratio = torch.exp(log_ratio.detach().float().clamp(max=max_log))
            is_masked = (metric_ratio < low) | (metric_ratio > high)
            coef_1 = torch.exp(log_ratio.masked_fill(is_masked, 0.0))

            all_score_log_probs = outputs.score_log_probs[0][token_index]
            if self.args.score_centering:
                score_log_probs = all_score_log_probs[:, :k_sampler]
                pol_top_logp = all_score_log_probs[:, k_sampler:]
                sampler_log_probs = inputs["sampler_log_probs"][mask_bool][token_index]
                with torch.no_grad():
                    q = sampler_log_probs.exp()
                    p = score_log_probs.exp() * (q > 0)
                    head = torch.where((p >= low * q) & (p <= high * q), p, 0.0)
                    tail_ratio = (1 - p.sum(-1)).clamp(min=0.0) / (1 - q.sum(-1)).clamp(
                        min=torch.finfo(q.dtype).tiny
                    )
                    tail = ((tail_ratio >= low) & (tail_ratio <= high)).float()
                    residual = head - tail.unsqueeze(-1) * p
                    weight = torch.where(is_masked, 0.0, coef_1)
                correction = (residual * score_log_probs).sum(-1)
                per_token_grpo = -advantages * (weight * log_probs - correction)
            else:
                pol_top_logp = all_score_log_probs
                coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
                per_token_loss1 = coef_1 * advantages
                per_token_loss2 = coef_2 * advantages
                per_token_grpo = -torch.min(per_token_loss1, per_token_loss2) * ~is_masked

            if token_index.numel() > 0:
                per_token_kl = compute_topk_kl_from_logprobs(pol_top_logp, ref_top_logp)
                per_token_loss = per_token_grpo + self.kl_beta * per_token_kl
                self._step_kl_values.append(float(per_token_kl.detach().mean().item()))
            else:
                per_token_loss = per_token_grpo

            if num_items_in_batch is None:
                num_items_in_batch = inputs["global_n_tokens"][0]
            normalizer = num_items_in_batch.clamp(min=1.0) / self.accelerator.num_processes
            loss = per_token_loss.sum() / normalizer

            if self.aux_loss_enabled:
                loss = loss + self.router_aux_loss_coef * outputs.aux_loss / self.current_gradient_accumulation_steps

            with torch.no_grad():
                local_ratio_sum = metric_ratio.sum()
                local_count = torch.full_like(local_ratio_sum, float(log_probs.numel()))
                local_logp_diff_sum = log_ratio.abs().sum()
                local_entropy_sum = entropy.sum()
                is_low_clipped = (metric_ratio < 1 - self.epsilon_low) & (advantages < 0)
                is_high_clipped = (metric_ratio > 1 + self.epsilon_high) & (advantages > 0)
                is_region_clipped = is_low_clipped | is_high_clipped
                stats = torch.stack([
                    local_ratio_sum,
                    local_logp_diff_sum,
                    local_entropy_sum,
                    is_low_clipped.float().sum(),
                    is_high_clipped.float().sum(),
                    is_region_clipped.float().sum(),
                    is_masked.float().sum(),
                    torch.zeros_like(local_count),
                    local_count,
                ])
                stats = self.accelerator.reduce(stats, reduction="sum")
                (
                    global_ratio_sum,
                    global_logp_diff_sum,
                    global_entropy_sum,
                    global_low_clip_sum,
                    global_high_clip_sum,
                    global_region_clip_sum,
                    global_masked_sum,
                    _global_sampler_mass_sum,
                    global_count,
                ) = stats.unbind()
                denom = global_count.clamp(min=1.0)
                self._metrics["train"]["sampling/importance_sampling_ratio/mean"].append(
                    (global_ratio_sum / denom).item()
                )
                self._metrics["train"]["sampling/sampling_logp_difference/mean"].append(
                    (global_logp_diff_sum / denom).item()
                )
                self._metrics["train"]["entropy"].append((global_entropy_sum / denom).item())
                self._metrics["train"]["clip_ratio/low_mean"].append((global_low_clip_sum / denom).item())
                self._metrics["train"]["clip_ratio/high_mean"].append((global_high_clip_sum / denom).item())
                self._metrics["train"]["clip_ratio/region_mean"].append((global_region_clip_sum / denom).item())
                self._metrics["train"]["sampling/masked_mean"].append((global_masked_sum / denom).item())
                if self._step_kl_values:
                    self._metrics["train"][f"kl_top{self.kl_top_k}"].append(self._step_kl_values[-1])

            return (loss, outputs) if return_outputs else loss

    return EMATopKAsyncGRPOTrainer
