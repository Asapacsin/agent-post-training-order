"""Offline unit tests for EMA-anchor Top-K KL Async GRPO extension."""
from pathlib import Path
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "scripts"))

import build_remote
import ema_topk_grpo
import launch

try:
    import torch
except ImportError:
    torch = None

needs_torch = pytest.mark.skipif(torch is None, reason="torch not installed in local CPU venv")


@needs_torch
def test_topk_kl_zero_when_identical():
    logits = torch.randn(16, 64)
    log_p = torch.log_softmax(logits, dim=-1)
    top_lp, _ = torch.topk(log_p, k=32, dim=-1)
    kl = ema_topk_grpo.compute_topk_kl_from_logprobs(top_lp, top_lp)
    assert kl.shape == (16,)
    assert torch.allclose(kl, torch.zeros_like(kl), atol=1e-6)


@needs_torch
def test_topk_kl_positive_and_has_finite_gradients():
    ref_logits = torch.randn(8, 64)
    pol_logits = (ref_logits + 0.3 * torch.randn(8, 64)).requires_grad_(True)
    ref_lp = torch.log_softmax(ref_logits, dim=-1)
    pol_lp = torch.log_softmax(pol_logits, dim=-1)
    ref_top_lp, top_idx = torch.topk(ref_lp, k=32, dim=-1)
    pol_top_lp = pol_lp.gather(-1, top_idx)

    kl = ema_topk_grpo.compute_topk_kl_from_logprobs(pol_top_lp, ref_top_lp)
    assert (kl > 0).all()
    assert torch.isfinite(kl).all()

    loss = kl.mean()
    loss.backward()
    assert pol_logits.grad is not None
    assert torch.isfinite(pol_logits.grad).all()
    assert pol_logits.grad.abs().sum().item() > 0


@needs_torch
def test_topk_kl_matches_exact_coarse_grained_kl():
    # 4-token vocab with K=2 -> 3-outcome distribution (top1, top2, tail)
    p = torch.tensor([[0.5, 0.3, 0.15, 0.05]], dtype=torch.float32)
    q = torch.tensor([[0.25, 0.25, 0.25, 0.25]], dtype=torch.float32)
    expected = (
        0.5 * torch.log(torch.tensor(0.5 / 0.25))
        + 0.3 * torch.log(torch.tensor(0.3 / 0.25))
        + 0.2 * torch.log(torch.tensor(0.2 / 0.5))
    )
    got = ema_topk_grpo.compute_topk_kl_from_logprobs(p[:, :2].log(), q[:, :2].log())
    assert torch.allclose(got[0], expected, atol=1e-6)


@needs_torch
def test_topk_kl_stable_when_mass_near_one():
    # Nearly deterministic distribution where tail mass is ~0
    logits = torch.zeros(4, 32)
    logits[:, 0] = 30.0
    lp = torch.log_softmax(logits, dim=-1)
    kl = ema_topk_grpo.compute_topk_kl_from_logprobs(lp, lp)
    assert torch.isfinite(kl).all()
    assert (kl >= 0).all()


@needs_torch
def test_update_ema_anchor_exact_formula():
    ema = torch.nn.Linear(4, 2, bias=False)
    pol = torch.nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        ema.weight.fill_(1.0)
        pol.weight.fill_(3.0)
    ema_topk_grpo.update_ema_anchor(ema, pol, alpha=0.99)
    # 0.99 * 1.0 + 0.01 * 3.0 = 1.02
    assert torch.allclose(ema.weight, torch.full_like(ema.weight, 1.02), atol=1e-6)


@needs_torch
def test_extract_ema_topk_chunked_matches_full():
    torch.manual_seed(0)
    vocab, hidden, seq_len = 50, 8, 12
    lm_head = torch.nn.Linear(hidden, vocab, bias=False)
    h_full = torch.randn(1, seq_len, hidden)

    class DummyBackbone:
        def __call__(self, input_ids, position_ids, use_cache=False, **kwargs):
            return types.SimpleNamespace(last_hidden_state=h_full)

    class DummyModel:
        base_model = DummyBackbone()

        def get_output_embeddings(self):
            return lm_head

    token_index = torch.tensor([1, 2, 4, 5, 6, 9, 11], dtype=torch.long)
    idx, lp = ema_topk_grpo.extract_ema_topk(
        DummyModel(),
        input_ids=torch.zeros(1, seq_len, dtype=torch.long),
        position_ids=torch.arange(seq_len).unsqueeze(0),
        tree_kwargs={},
        token_index=token_index,
        top_k=32,
        chunk_size=3,
    )
    assert idx.shape == (7, 32)
    assert lp.shape == (7, 32)
    full_lp = torch.log_softmax(lm_head(h_full[0, token_index]).float(), dim=-1)
    ref_lp, ref_idx = torch.topk(full_lp, k=32, dim=-1)
    assert torch.equal(idx, ref_idx)
    assert torch.allclose(lp, ref_lp, atol=1e-6)


def test_build_async_and_plan_d_ema():
    script_path = build_remote.build("async")
    src = script_path.read_text(encoding="utf-8")
    assert "--kl-beta" in src
    assert "--ema-alpha" in src
    assert "--kl-top-k" in src
    assert "make_ema_topk_trainer_class" in src

    opts = types.SimpleNamespace(
        action="group",
        group="D_ema",
        username="Asapacsin",
        seed=42,
        launch=False,
        smoke=False,
        timeout=None,
    )
    spec = launch.plan(opts)
    assert spec["output_repo"] == "Asapacsin/qwen3.5-2b-order-d-ema-s42"
    cmd = spec["command"]
    assert "--kl-beta" in cmd and cmd[cmd.index("--kl-beta") + 1] == "0.001"
    assert "--ema-alpha" in cmd and cmd[cmd.index("--ema-alpha") + 1] == "0.99"
    assert "--kl-top-k" in cmd and cmd[cmd.index("--kl-top-k") + 1] == "32"
    assert any("/models/start:ro" in c for c in cmd)
    assert any("/data/filtered:ro" in c for c in cmd)
