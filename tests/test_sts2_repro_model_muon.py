from dataclasses import replace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from opensts.algos.muon import Muon, PartitionedOptimizer, select
from opensts.models.sts2_entity_transformer import STS2EntityTransformer, STS2ModelConfig, STS2ModelOutput


def reference_direction(gradient, steps=5):
    x = gradient.bfloat16()
    tall = x.shape[-2] > x.shape[-1]
    if tall:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        gram = x @ x.mT
        x = 3.4445 * x + (-4.775 * gram + (2.0315 * gram) @ gram) @ x
    return x.mT if tall else x


@pytest.mark.parametrize("shape", ((5, 3), (3, 5), (4, 4)))
@pytest.mark.parametrize("nesterov", (True, False))
def test_moonlight_scale_and_momentum(shape, nesterov):
    random = torch.Generator().manual_seed(17)
    param = nn.Parameter(torch.randn(shape, generator=random))
    optim = Muon([param], lr=0.04, nesterov=nesterov)
    group, = optim.param_groups
    assert (group["momentum"], group["ns_steps"], group["rms"], group["weight_decay"]) == (0.95, 5, 0.2, 0.0)
    momentum = torch.zeros_like(param)
    expected = param.detach().clone()
    for _ in range(3):
        gradient = torch.randn(shape, generator=random)
        param.grad = gradient
        momentum.lerp_(gradient, 1 - 0.95)
        update = gradient.lerp(momentum, 0.95) if nesterov else momentum
        expected -= reference_direction(update).float() * (0.04 * 0.2 * max(shape) ** 0.5)
        optim.step()
        torch.testing.assert_close(param, expected, rtol=0, atol=0)
        torch.testing.assert_close(optim.state[param]["momentum_buffer"], momentum, rtol=0, atol=0)


@pytest.mark.parametrize("name, explicit", (("block.qkv.weight", None), ("in_proj_weight", None),
                                            ("projection.weight", {"projection.weight"})))
def test_qkv_split_matches_individual_block_updates(name, explicit):
    generator = torch.Generator().manual_seed(9)
    param = nn.Parameter(torch.zeros(18, 4))
    grad = torch.randn((18, 4), generator=generator) * torch.arange(1, 19)[:, None]
    param.grad = grad
    optim = Muon([(name, param)], lr=0.1, qkv_split_names=explicit)
    optim.step()
    direction = grad.lerp(grad * (1 - 0.95), 0.95)
    expected = torch.cat([reference_direction(part) for part in direction.chunk(3)]).float() * (-0.1 * 0.2 * 6 ** 0.5)
    torch.testing.assert_close(param, expected, rtol=0, atol=0)
    assert not torch.allclose(param, reference_direction(direction).float() * (-0.1 * 0.2 * 18 ** 0.5))


def test_tensor_step_guard_preserves_parameter_and_momentum():
    param = nn.Parameter(torch.arange(12).float().reshape(4, 3))
    optim = Muon([param], weight_decay=0.1)
    param.grad = torch.ones_like(param)
    optim.step(ok=torch.tensor(True))
    previous = param.detach().clone()
    momentum = optim.state[param]["momentum_buffer"].clone()
    param.grad[0, 0] = torch.nan
    optim.step(ok=torch.tensor(False))
    torch.testing.assert_close(param, previous, rtol=0, atol=0)
    torch.testing.assert_close(optim.state[param]["momentum_buffer"], momentum, rtol=0, atol=0)


def test_partition_exclusions_and_linear_warmup_with_resume():
    network = nn.ModuleDict({
        "stem": nn.Linear(80, 64), "narrow": nn.Linear(63, 64), "embed": nn.Embedding(64, 64),
        "norm": nn.LayerNorm(64), "attention": nn.MultiheadAttention(64, 2),
        "scores": nn.Sequential(nn.Linear(64, 80), nn.GELU(), nn.Linear(80, 64), nn.Identity()),
        "aux": nn.ModuleDict({"fh_pred": nn.Linear(64, 64)}), "value_head": nn.Linear(64, 64),
    })
    expected = {"stem.weight": 1, "attention.in_proj_weight": 3,
                "attention.out_proj.weight": 1, "scores.0.weight": 1}
    assert {name: split for name, _, split in select(network)} == expected
    optimizer = PartitionedOptimizer(network, adam_lr=0.01, muon_lr=0.02, fh_lr=0.03, opt_warmup=50)
    muon = optimizer.optimizers["muon"].param_groups[0]
    adam, future = optimizer.optimizers["adamw"].param_groups
    names = {param: name for name, param in network.named_parameters()}
    assert {names[p] for p in muon["params"]} == expected.keys()
    assert {names[p] for p in future["params"]} == {"aux.fh_pred.weight", "aux.fh_pred.bias"}
    assert set(adam["params"]) == set(names) - set(muon["params"]) - set(future["params"])
    optimizer.set_lr_scale(0.5)
    assert [group["lr"] for group in (muon, adam, future)] == [0.01, 0.005, 0.015]
    optimizer.step()
    assert [group["lr"] for group in (muon, adam, future)] == pytest.approx(
        [lr * (0.1 + 0.9 / 50) for lr in (0.01, 0.005, 0.015)])
    restored = PartitionedOptimizer(network, adam_lr=0.01, muon_lr=0.02, fh_lr=0.03, opt_warmup=50)
    restored.load_state_dict(optimizer.state_dict())
    restored.step()
    assert restored.optimizers["muon"].param_groups[0]["lr"] == pytest.approx(0.01 * (0.1 + 0.9 * 2 / 50))
    for _ in range(49):
        restored.step()
    assert restored.optimizers["muon"].param_groups[0]["lr"] == 0.01
    only_small = nn.ModuleDict({"entity_body": nn.Linear(32, 32)})
    assert PartitionedOptimizer(only_small, min_dim=64).optimizers.keys() == {"adamw"}


def test_legacy_optimizer_checkpoint_keeps_original_parameter_order():
    network = nn.ModuleDict({
        "projection": nn.Linear(64, 64), "entity_body": nn.Linear(64, 64), "output": nn.Linear(64, 4),
    })
    body = network["entity_body"]
    old_muon = Muon([body.weight], lr=0.02, momentum=0.9, weight_decay=0.01)
    old_adam = torch.optim.AdamW([p for p in network.parameters() if p is not body.weight])
    for i, param in enumerate(network.parameters(), 1):
        param.grad = torch.full_like(param, i)
    old_muon.step()
    old_adam.step()
    old_state = {"muon": old_muon.state_dict(), "adamw": old_adam.state_dict()}
    for key in ("nesterov", "rms"):
        del old_state["muon"]["param_groups"][0][key]

    restored = PartitionedOptimizer(network)
    assert len(restored.optimizers["muon"].param_groups[0]["params"]) == 2
    restored.load_state_dict(old_state)
    muon, adam = restored.optimizers.values()
    assert muon.param_groups[0]["params"][0] is body.weight
    torch.testing.assert_close(muon.state[body.weight], old_muon.state[body.weight])
    for param in old_adam.state:
        torch.testing.assert_close(adam.state[param], old_adam.state[param])
    resumed = PartitionedOptimizer(network)
    resumed.load_state_dict(restored.state_dict())
    torch.testing.assert_close(resumed.state_dict(), restored.state_dict())


def small_reproduction(**options):
    return STS2ModelConfig.reproduction(**(dict(vocab_size=64, d_model=64, n_layers=1, n_heads=2,
                                                max_tokens=7, max_actions=4) | options))


def observations(config, device="cpu"):
    batch = 3
    gen = torch.Generator().manual_seed(21)
    header = torch.tensor([[19, 1, 6, 3, 0, 0, 1, 5, 25, 50, 26, 1, 1, 12, 0, 0,
                            3, 4, 2, 1, 0, 8, 9, 0, 0, 1, 1, 5, 2, 120, 1, 5, 2, 6]] * batch)
    header[1, 1], header[1:, 11] = 11, 0
    tok_ints = torch.tensor([[1, 2, 0, -1, 0], [2, 3, 1, -1, 0], [4, 6, 4, -1, 8], [3, 7, 1, 1, 0],
                             [9, 10, 0, -1, 0], [17, 10, 0, -1, 0], [0, 0, 0, 0, 0]])
    tok_ints = tok_ints.expand(batch, -1, -1).clone()
    tok_feats = torch.randn(batch, config.max_tokens, 20, generator=gen).abs()
    tok_mask = torch.arange(config.max_tokens)[None, :] < torch.tensor([[6], [6], [0]])
    cand_ints = torch.tensor([[2, 1, 2, 4, 0], [1, -1, -1, 5, 0], [14, 4, -1, 6, 0], [0, 0, 0, 0, 0]])
    cand_ints = cand_ints.expand(batch, -1, -1).clone()
    cand_feats = torch.randn(batch, config.max_actions, 12, generator=gen)
    cand_mask = torch.arange(config.max_actions)[None, :] < torch.tensor([[3], [3], [0]])
    return tuple(t.to(device) for t in (header, tok_ints, tok_feats, tok_mask, cand_ints, cand_feats, cand_mask))


def test_reference_preset_and_default_checkpoint_compatibility():
    cfg = STS2ModelConfig.reproduction()
    assert (cfg.vocab_size, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.ff_mult) == (4096, 256, 6, 8, 2)
    assert (cfg.n_kinds, cfg.n_zones, cfg.n_actions, cfg.n_decisions, cfg.n_modes, cfg.fh_dims) == (16, 19, 32, 16, 4, 5)
    assert all((cfg.obs_v16, cfg.obs_v17, cfg.obs_v18, cfg.obs_v19, cfg.future_content,
                cfg.dual_value_heads, cfg.macro_attend, cfg.future_head))
    assert not cfg.fh_detach
    legacy = STS2ModelConfig(vocab_size=64, d_model=16, n_layers=1, n_heads=2, max_tokens=7, max_actions=4)
    inputs = observations(legacy)
    model = STS2EntityTransformer(legacy)
    restored = STS2EntityTransformer(legacy)
    restored.load_state_dict(model.state_dict(), strict=True)
    assert len(model.state_dict()) == 33
    with torch.no_grad():
        result = restored(*inputs)
        torch.testing.assert_close(result, model(*inputs), rtol=0, atol=0)
    assert isinstance(result, STS2ModelOutput)
    assert result.logits.shape == (3, 4) and result.value.shape == (3,)
    assert result.value_logits is result.value_macro is result.fh_pred is None


def test_future_residual_initialization_routing_and_gradient_boundaries():
    cfg = small_reproduction()
    inputs = observations(cfg)
    torch.manual_seed(7)
    model = STS2EntityTransformer(cfg)
    torch.manual_seed(7)
    baseline = STS2EntityTransformer(replace(cfg, future_head=False))
    result = model(*inputs)
    baseline_result = baseline(*inputs)
    assert result.logits.shape == (3, 4)
    assert result.value.shape == result.value_macro.shape == (3,)
    assert result.value_logits is None and result.fh_pred.shape == (3, 4, 5)
    torch.testing.assert_close(result.logits, baseline_result.logits, rtol=0, atol=0)
    assert model.fh_res[-1].weight.count_nonzero() == model.fh_res[-1].bias.count_nonzero() == 0
    assert torch.isfinite(result.logits.softmax(-1)).all()
    assert result.logits.softmax(-1)[2, 0] == 1
    result.logits[:2, :3].sum().backward()
    assert all(p.grad is None for p in model.fh_pred.parameters())
    assert model.fh_res[-1].weight.grad.count_nonzero() > 0
    assert model.fh_res[0].weight.grad.count_nonzero() == 0

    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.fh_res[-1].weight.fill_(0.02)
    result = model(*inputs)
    loss = (result.logits[:2, :3].square().mean() + result.value[:2].square().mean()
            + result.fh_pred[:2, :3].square().mean())
    loss.backward()
    for head in (model.cand_mlp, model.cand_mlp_macro, model.macro_attention,
                 model.value_mlp, model.value_mlp_macro, model.fh_pred, model.fh_res):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.count_nonzero() > 0
                   for p in head.parameters())
    torch.testing.assert_close(result.logits[1:], baseline_result.logits[1:], rtol=0, atol=0)
    assert not torch.equal(result.logits[0, :3], baseline_result.logits[0, :3])

    with torch.no_grad():
        for head, bias in ((model.cand_mlp, 2), (model.cand_mlp_macro, -3),
                           (model.value_mlp, 4), (model.value_mlp_macro, -5), (model.fh_res, 1)):
            head[-1].weight.zero_()
            head[-1].bias.fill_(bias)
        result = model(*inputs)
        torch.testing.assert_close(result.logits[:2, :3], torch.tensor([[3.] * 3, [-3.] * 3]))
        torch.testing.assert_close(result.value, torch.tensor([4., -5., -5.]))
        torch.testing.assert_close(result.value_macro, torch.full((3,), -5.))
        inputs[0][:, 11].logical_not_()
        flipped = model(*inputs)
        torch.testing.assert_close(flipped.logits[:2, :3], torch.tensor([[-3.] * 3, [3.] * 3]))
        torch.testing.assert_close(flipped.value, torch.tensor([-5., 4., 4.]))


def test_current_and_older_header_features_and_value_privacy():
    cfg = small_reproduction(value_bins=5)
    model = STS2EntityTransformer(cfg)
    inputs = observations(cfg)
    with torch.no_grad():
        for layer in (model.hist_lin, model.stage_lin, model.draw_lin, model.shop_lin, model.v18_lin, model.v19_lin):
            layer.weight.fill_(1)
        header, tokens, _, mask, *_ = inputs
        features = model._reference_header(header, tokens[..., 0], tokens[..., 2], mask)
        raw = header[0].float()
        expected = (raw[18:21].log1p().sum() + raw[24:26].sum() + raw[26] + raw[27] / 10
                    + raw[28] / 5 + raw[29] / 300 + raw[30] / 3 + raw[31] / 10 + raw[32:34].sum() / 10)
        torch.testing.assert_close(features[0], expected.expand_as(features[0]))
        older = header.clone()
        older[:, 0] = 15
        features = model._reference_header(older, tokens[..., 0], tokens[..., 2], mask)
        expected = raw[18:21].log1p().sum() + raw[24:26].sum() + 1 + 1
        torch.testing.assert_close(features[0], expected.expand_as(features[0]))
        model.fut_out.weight.copy_(torch.eye(cfg.d_model))
        first = model(*inputs)
        inputs[1][:, 5, 1] += 1
        changed = model(*inputs)
        torch.testing.assert_close(first.logits, changed.logits, rtol=0, atol=0)
        assert first.value_logits.shape == (3, 5)
        assert not torch.equal(first.value[:2], changed.value[:2])
        torch.testing.assert_close(first.value, (first.value_logits.softmax(-1) * model.value_centers).sum(-1))
        assert not torch.equal(first.logits[:2, :3], model(*inputs, mode=torch.tensor([1, 1, 0])).logits[:2, :3])


def test_native_attention_and_fullgraph_forward_backward(monkeypatch):
    cfg = small_reproduction()
    inputs = observations(cfg)
    model = STS2EntityTransformer(cfg)
    sdpa, dimensions = F.scaled_dot_product_attention, []

    def record(q, k, v, **kwargs):
        dimensions.append((q.shape[-1], k.shape[-1], v.shape[-1]))
        return sdpa(q, k, v, **kwargs)

    with monkeypatch.context() as patch, torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        patch.setattr(F, "scaled_dot_product_attention", record)
        model(*inputs)
    assert dimensions == [(32, 32, 32), (32, 32, 32)]

    from torch._dynamo.testing import CompileCounterWithBackend

    compiled_backend = CompileCounterWithBackend("aot_eager")
    compiled = torch.compile(model, backend=compiled_backend, dynamic=False, fullgraph=True)
    for _ in range(2):
        expected = model(*inputs)
        actual = compiled(*inputs)
        torch.testing.assert_close(actual, expected)
        (actual.logits[:2, :3].sum() + actual.value.sum() + actual.fh_pred.square().mean()).backward()
        inputs[0][:, 11].logical_not_()
    assert compiled_backend.frame_count == 1
    deck = model.deck_score(*inputs[:5], inputs[-1])
    assert deck.shape == (3,)
    deck.square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="CUDA BF16 is required")
def test_cuda_muon_batches_qkv_with_matching_hidden_weights(monkeypatch):
    gen = torch.Generator().manual_seed(5)
    qkv = nn.Parameter(torch.zeros(192, 64, device="cuda"))
    hidden = nn.Parameter(torch.zeros(64, 64, device="cuda"))
    for param in (qkv, hidden):
        param.grad = torch.randn(param.shape, generator=gen).cuda()
    original, batches = torch.bmm, []

    def record(a, b):
        batches.append((a.shape, a.dtype))
        return original(a, b)

    optim = Muon([("attn.qkv.weight", qkv), ("hidden.weight", hidden)], lr=0.01)
    with monkeypatch.context() as patch:
        patch.setattr(torch, "bmm", record)
        optim.step()
    assert batches == [(torch.Size((4, 64, 64)), torch.bfloat16)] * 15
    direction = torch.cat((qkv.grad, hidden.grad)).reshape(4, 64, 64)
    direction = direction.lerp(direction * (1 - 0.95), 0.95)
    expected = reference_direction(direction).flatten(0, 1).float() * (-0.01 * 0.2 * 64 ** 0.5)
    torch.testing.assert_close(torch.cat((qkv, hidden)), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="CUDA BF16 is required")
def test_cuda_bf16_fullgraph_and_cuda_graph_replay():
    cfg = small_reproduction()
    model = STS2EntityTransformer(cfg).cuda().eval()
    inputs = observations(cfg, "cuda")
    compiled = torch.compile(model, dynamic=False, fullgraph=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        with torch.cuda.stream(stream):
            expected = model(*inputs)
            torch.testing.assert_close(compiled(*inputs), expected, rtol=0.03, atol=0.02)
            model(*inputs)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = model(*inputs)
        for _ in range(2):
            inputs[0][:, 11].logical_not_()
            expected = model(*inputs)
            graph.replay()
            torch.testing.assert_close(captured, expected, rtol=0.03, atol=0.02)
