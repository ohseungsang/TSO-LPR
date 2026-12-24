"""Checks that the fast paths compute the same as the original code. Needs a GPU; the kernel tests need `make -C accel/kernels`.

    python -m pytest tests -q
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import model.mambairv2 as mambairv2
from accel import trainer
from accel.kernels import block as kernels
from model.tso_lpr import TSO_LPR

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
needs_kernels = pytest.mark.skipif(not kernels.is_built(), reason="needs `make -C accel/kernels`")

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def error(x, reference):
    x, reference = x.double(), reference.double()
    return ((x - reference).norm() / reference.norm().clamp_min(1e-30)).item()


def arguments(**changes):
    args = dict(device="cuda:0", fd_layer=5, K=7, alphabet=ALPHABET, sr=1, ocr=25, fd=0.1, od=0.1, kl_T=2, cma="True",
                pw=0.25, ph=0.25, batch_size=2, num_workers=0, fast=True, cuda_kernels=False, lr_only=False)
    return SimpleNamespace(**{**args, **changes})


# ------------------------------------------------------------------------------------------------ changes in model/
def test_index_reverse():
    index = torch.stack([torch.randperm(768) for _ in range(5)]).cuda()
    inverse = mambairv2.index_reverse(index)
    assert torch.equal(index.gather(1, inverse), torch.arange(768).cuda().expand_as(index))


@pytest.mark.parametrize("shifted", [False, True])
def test_window_attention(shifted):
    """Against the previous implementation, written out."""
    torch.manual_seed(0)
    net = mambairv2.MambaIRv2(depths=(1,), num_heads=(6,)).cuda()
    attention = net.layers[0].residual_group.layers[0].win_mhsa.double()
    rpi = net.relative_position_index_SA
    mask = net.calculate_mask([16, 48]).cuda().double() if shifted else None
    qkv = torch.randn(6, 256, 3 * 174, device="cuda", dtype=torch.float64, requires_grad=True)

    q, k, v = qkv.reshape(6, 256, 3, 6, 29).permute(2, 0, 3, 1, 4).unbind(0)
    bias = attention.relative_position_bias_table[rpi.view(-1)].view(256, 256, 6).permute(2, 0, 1)
    scores = (q * attention.scale) @ k.transpose(-2, -1) + bias
    if shifted:
        scores = (scores.view(2, 3, 6, 256, 256) + mask[None, :, None]).view(6, 6, 256, 256)
    expected = attention.proj((scores.softmax(-1) @ v).transpose(1, 2).reshape(6, 256, 174))
    result = attention(qkv, rpi, mask)
    assert error(result, expected) < 1e-12

    inputs, g = (qkv, attention.relative_position_bias_table), torch.randn_like(expected)
    for x, y in zip(torch.autograd.grad(result, inputs, g), torch.autograd.grad(expected, inputs, g)):
        assert error(x, y) < 1e-12


# ------------------------------------------------------------------------------------------------ CUDA kernels
@needs_kernels
@pytest.mark.parametrize("k, out, bias, transposed", [
    (174, 522, 1, 0), (174, 174, 0, 0), (174, 348, 0, 0), (174, 58, 1, 0), (58, 128, 0, 0), (22, 348, 0, 0),
    (174, 348, 0, 1), (348, 174, 0, 1), (54, 348, 0, 1), (58, 174, 0, 1)])
@pytest.mark.parametrize("n", [768, 768 * 40])
def test_matmul(n, k, out, bias, transposed):
    kernels._load()
    torch.manual_seed(0)
    x = torch.randn(n, k, device="cuda").bfloat16()
    w = torch.randn((k, out) if transposed else (out, k), device="cuda") * 0.05
    b = torch.randn(out, device="cuda") if bias else None
    expected = x.double() @ (w if transposed else w.t()).bfloat16().double()
    if bias:
        expected = expected + b.bfloat16().double()
    assert error(kernels.matmul(x, w, b, bool(transposed)), expected) < 2.5e-3  # rounding the output to bf16


@needs_kernels
def test_attention_layout():
    """The attention kernel computes the bias index and the mask by itself: they have to be the ones of the network."""
    net = mambairv2.MambaIRv2(depths=(1,), num_heads=(6,))
    y, x = (t.flatten() for t in torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij"))
    assert torch.equal(net.relative_position_index_SA, (y[:, None] - y + 15) * 31 + x[:, None] - x + 15)
    mask = torch.zeros(3, 256, 256)
    cut_y, cut_x = ((y[:, None] ^ y) & 8) > 0, ((x[:, None] ^ x) & 8) > 0
    for window in range(3):
        mask[window][cut_y | (cut_x & (window == 2))] = -100
    assert torch.equal(net.calculate_mask([16, 48]), mask)


def routing_noise(seeds, n):
    """The noise of route_forward (block.cu): Philox 4x32-10 on (token, thread) with the seed of the layer."""
    u = np.uint64
    low, half = u(0xFFFFFFFF), u(32)
    noise = []
    for k0, k1 in seeds.cpu().numpy().astype(np.uint64):
        c0 = np.repeat(np.arange(n, dtype=np.uint64)[:, None], 32, 1)
        c1 = np.repeat(np.arange(32, dtype=np.uint64)[None], n, 0)
        c2, c3 = np.zeros_like(c0), np.zeros_like(c0)
        for _ in range(10):
            a, b = u(0xD2511F53) * c0, u(0xCD9E8D57) * c2
            c0, c1, c2, c3 = (b >> half) ^ c1 ^ k0, b & low, (a >> half) ^ c3 ^ k1, a & low
            k0, k1 = (k0 + u(0x9E3779B9)) & low, (k1 + u(0xBB67AE85)) & low
        uniform = ((np.stack((c0, c1, c2, c3), 1).reshape(n, 128) >> u(9)).astype(np.float64) + 0.5) / 2 ** 23
        noise.append(torch.from_numpy(-np.log(-np.log1p(-uniform))).float().cuda())
    return noise


@needs_kernels
def test_block(monkeypatch):
    """A whole BasicBlock with the same routing noise in three versions. Taking fp32 as the reference, the kernels must be
    as accurate as the original code in bf16, in the output and in the gradient of the input and of every parameter."""
    torch.manual_seed(0)
    net = TSO_LPR(arguments()).cuda()
    if "TSO_CHECKPOINT" in os.environ:  # optional: trained weights instead of the initial ones
        net.load_state_dict(torch.load(os.environ["TSO_CHECKPOINT"], map_location="cuda", weights_only=True)["model"])
    net = net.SR_module
    block = net.layers[2].residual_group
    original = mambairv2.BasicBlock.forward
    kernels.install(mambairv2)
    fast = mambairv2.BasicBlock.forward
    params = dict(attn_mask=net.calculate_mask([16, 48]).cuda(), rpi_sa=net.relative_position_index_SA)
    batch, state = 2, {}

    def gumbel(logits, **_):
        y = (logits.float() + state["noise"][state["layer"]].view(logits.shape)).softmax(-1)
        state["layer"] += 1
        return torch.zeros_like(y).scatter_(-1, y.argmax(-1, keepdim=True), 1.0) - y.detach() + y

    def run(forward, bf16):
        block.zero_grad(set_to_none=True)
        state["layer"] = 0
        x = x0.clone().requires_grad_()
        with torch.autocast("cuda", torch.bfloat16, enabled=bf16):
            y = forward(block, x, (16, 48), params)
        y.backward(g0)
        return {"output": y.detach().double() - x0.double(), "input": x.grad.double() - g0.double(),
                **{name: p.grad for name, p in block.named_parameters()}}

    errors = {}
    try:
        for seed in range(3):
            torch.manual_seed(seed)
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                image = torch.rand(batch, 3, 16, 48, device="cuda")
                x0 = net.conv_first(image).flatten(2).transpose(1, 2).contiguous()
            g0 = torch.randn_like(x0) * 1e-3
            seeds = torch.randint(0, 2 ** 32, (6, 2), device="cuda")
            state["noise"] = routing_noise(seeds, batch * 768)
            with monkeypatch.context() as patch:
                patch.setattr(F, "gumbel_softmax", gumbel)
                patch.setattr(torch, "randint", lambda *a, **k: seeds)
                reference, torch16, fast16 = run(original, False), run(original, True), run(fast, True)
            for name, value in reference.items():
                family = name.split(".", 2)[-1]
                errors.setdefault(family, []).append((error(torch16[name], value), error(fast16[name], value)))
    finally:
        kernels.uninstall(mambairv2)

    mean = {family: np.mean(e, 0) for family, e in errors.items()}
    for family, (a, b) in sorted(mean.items(), key=lambda kv: -kv[1][1] / kv[1][0])[:5]:
        print(f"{family:40s} original bf16 {a:.2e}   kernels {b:.2e}")
    a, b = np.mean(list(mean.values()), 0)
    print(f"{'mean of ' + str(len(mean)) + ' families':40s} original bf16 {a:.2e}   kernels {b:.2e}")
    assert b < 1.1 * a
    assert all(b < 1.5 * a + 1e-3 for a, b in mean.values())


@needs_kernels
def test_fallback():
    """Outside bf16 autocast the original code runs."""
    torch.manual_seed(0)
    block = mambairv2.MambaIRv2(depths=(2,), num_heads=(6,)).cuda().layers[0].residual_group
    x = torch.randn(1, 256, 174, device="cuda")
    kernels.install(mambairv2)
    try:
        assert not kernels.supported(block, x, (16, 16))
        with torch.autocast("cuda", torch.bfloat16):
            assert kernels.supported(block, x, (16, 16)) and not kernels.supported(block, x, (32, 8))
    finally:
        kernels.uninstall(mambairv2)


# ------------------------------------------------------------------------------------------------ training step
class FakeDataset(torch.utils.data.Dataset):
    cma = "True"

    def __len__(self):
        return 32

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        image = lambda h, w: torch.randint(0, 256, (3, h, w), generator=g).float() / 255
        lr, down_hr = image(16, 48), image(16, 48)
        return lr, down_hr.clone(), down_hr, image(32, 96), torch.randint(0, 36, (7,), generator=g)


def test_mask():
    x = trainer.mask(torch.ones(512, 3, 16, 48, device="cuda"), arguments())
    rows, columns = (x[:, 0] == 0).all(2).sum(1), (x[:, 0] == 0).all(1)
    assert (rows == 4).all() and not columns[:, :8].any() and not columns[:, 40:].any()
    assert columns.sum(1).max() <= 8 and columns[:, 8:40].any(0).all()


@pytest.mark.parametrize("cuda_kernels", [False, pytest.param(True, marks=needs_kernels)])
@pytest.mark.parametrize("main_stage", [True, False])
def test_recorded_step(main_stage, cuda_kernels):
    """From the same weights and seed, replaying the recorded step gives the gradient of a normal step."""
    if not trainer.can_record():
        pytest.skip("this version of torchvision does not support CUDA graphs")
    args = arguments(cuda_kernels=cuda_kernels)
    torch.manual_seed(0)
    nets = [TSO_LPR(args).cuda() for _ in range(2)]
    for net in nets:  # a smaller network: this is about the loop
        net.SR_module.layers = net.SR_module.layers[:1]
        net.SR_module.layers[0].residual_group.layers = net.SR_module.layers[0].residual_group.layers[:2]
        trainer.prepare(net, args)
    nets[1].requires_grad_(False)
    # The offsets of the deformable convolutions start at zero; move them so that the whole OCR module matters
    with torch.no_grad():
        for name, p in nets[0].OCR_module.named_parameters():
            if "conv_offset_mask" in name:
                p.normal_(std=0.05)
    optimizer = torch.optim.Adam(nets[0].parameters(), lr=0.0, fused=True, capturable=True)  # the weights stay still
    run = trainer.FastTrainer(nets[0], nets[1] if main_stage else None, SimpleNamespace(dataset=FakeDataset()), optimizer, args)
    nets[0].train(), nets[1].eval()

    def gradient(step, seed):
        run.index.copy_(torch.tensor([seed, seed + 7], device="cuda"))
        run.loss_sum.zero_()
        torch.manual_seed(seed)
        step()
        return torch.cat([p.grad.flatten() for p in nets[0].parameters() if p.grad is not None]).clone(), run.loss_sum.item()

    try:
        for _ in range(2):
            run._step()
        normal = [gradient(run._step, seed) for seed in range(4)]
        repeated = [gradient(run._step, seed) for seed in range(4)]
        run._record()
        recorded = [gradient(run.graph.replay, seed) for seed in range(4)]
        run.close()
    finally:
        kernels.uninstall(mambairv2)
    noise = max(error(a[0], b[0]) for a, b in zip(repeated, normal))
    difference = max(error(a[0], b[0]) for a, b in zip(recorded, normal))
    other_seed = min(error(normal[i][0], normal[i - 1][0]) for i in range(4))
    print(f"gradient: repeated {noise:.4f}, recorded {difference:.4f}, another seed {other_seed:.4f}")
    assert difference < 2 * noise + 0.02 < other_seed
    assert all(abs(a[1] / b[1] - 1) < 1e-3 for a, b in zip(recorded, normal))
