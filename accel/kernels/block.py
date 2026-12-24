# SPDX-License-Identifier: Apache-2.0
"""The layers of a MambaIRv2 BasicBlock as a single autograd function, with hand-written forward and backward passes.

Between matrix products, custom kernels (*.cu) do in one pass over memory what PyTorch does in several: norm + residuals
+ scale, activation + depthwise convolution, routing, window attention and the selective scan. Parameter names, the
initialization and the checkpoints do not change.

    install(model.mambairv2)      # patches BasicBlock.forward; call it before training

Blocks that the kernels do not support (other sizes, or outside bf16 autocast) keep using the original code.
Double backward is not supported.
"""
import ctypes
import os
from types import SimpleNamespace

import torch
import torch.nn.functional as F

BF16, FP32 = torch.bfloat16, torch.float32
LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libtso_kernels.so")

# name: (pointers, integers, floats). Every function also takes the CUDA stream as its last argument.
_SIGNATURES = dict(
    norm_forward=(9, 2, 0), norm_backward=(13, 2, 0), column_sums=(2, 2, 0),
    conv_forward=(6, 5, 0), conv_backward=(10, 5, 0),
    route_forward=(6, 1, 0), route_backward=(9, 1, 0), route_sort=(3, 2, 0),
    build_bc=(5, 3, 0), merge_gp=(5, 3, 0),
    attention_forward=(4, 6, 1), attention_backward=(7, 6, 1),
    scan_forward=(10, 4, 0), scan_backward=(17, 4, 0),
    matmul=(5, 4, 0),
)
_lib = None


def is_built():
    return os.path.exists(LIB_PATH)


def _load():
    global _lib
    if _lib is None:
        if not is_built():
            raise RuntimeError("The CUDA kernels are not built. Run: make -C accel/kernels")
        lib = ctypes.CDLL(LIB_PATH)
        for name, (pointers, integers, floats) in _SIGNATURES.items():
            getattr(lib, "tso_" + name).argtypes = (
                [ctypes.c_void_p] * pointers + [ctypes.c_int] * integers + [ctypes.c_float] * floats + [ctypes.c_void_p])
        _lib = lib
    return _lib


def _call(name, tensors, *numbers):
    pointers = [t.data_ptr() if t is not None else None for t in tensors]
    status = getattr(_lib, "tso_" + name)(*pointers, *numbers, torch.cuda.current_stream().cuda_stream)
    if status != 0:
        raise RuntimeError(f"tso_{name} failed with status {status}")


def _empty(like, *shape, dtype=BF16):
    return torch.empty(shape, dtype=dtype, device=like.device)


# ---------------------------------------------------------------------------------------------------------------------
# Parameters of a layer
# ---------------------------------------------------------------------------------------------------------------------
NAMES = """norm1_w norm1_b qkv_w qkv_b bias_table proj_w proj_b norm2_w norm2_b
           ffn1_in_w ffn1_in_b ffn1_dw_w ffn1_dw_b ffn1_out_w ffn1_out_b scale1 norm3_w norm3_b
           route0_w route0_b route2_w route2_b emb_b emb_a in_w in_b cpe_w cpe_b
           x_proj_w dt_w dt_b a_log d_skip out_norm_w out_norm_b out_w out_b norm4_w norm4_b
           ffn2_in_w ffn2_in_b ffn2_dw_w ffn2_dw_b ffn2_out_w ffn2_out_b scale2""".split()
# Weights used in matrix products: they are converted to bf16 all at once, and their gradient is another product.
PRODUCT = "qkv_w proj_w ffn1_in_w ffn1_out_w route0_w route2_w in_w x_proj_w dt_w out_w ffn2_in_w ffn2_out_w".split()
# The kernels accumulate the gradient of the others, so these need a zeroed buffer.
ACCUMULATED = [n for n in NAMES if n not in PRODUCT and n not in ("emb_b", "emb_a")]


def layer_parameters(layer):
    """Parameters of an AttentiveLayer, in the order of NAMES."""
    attn, assm = layer.win_mhsa, layer.assm
    scan = assm.selectiveScan
    pair = lambda m: (m.weight, m.bias)
    ffn = lambda m: (*pair(m.fc1), *pair(m.dwconv.depthwise_conv[0]), *pair(m.fc2))
    return [
        *pair(layer.norm1), *pair(layer.wqkv), attn.relative_position_bias_table, *pair(attn.proj), *pair(layer.norm2),
        *ffn(layer.convffn1), layer.scale1, *pair(layer.norm3),
        *pair(assm.route[0]), *pair(assm.route[2]), assm.embeddingB.weight, layer.embeddingA.weight,
        *pair(assm.in_proj[0]), *pair(assm.CPE[0]),
        scan.x_proj_weight, scan.dt_projs_weight, scan.dt_projs_bias, scan.A_logs, scan.Ds,
        *pair(assm.out_norm), *pair(assm.out_proj), *pair(layer.norm4), *ffn(layer.convffn2), layer.scale2,
    ]


def _matrix(w):
    """Weight as a 2-D matrix: 1x1 convolutions and the (1, out, in) projections of the scan included."""
    w = w.detach()
    return w.flatten(1) if w.dim() == 4 else w.reshape(w.shape[-2:])


def _pack(tensors, dtype):
    """Uninitialized tensors shaped like the given ones, all inside a single buffer."""
    sizes = [(t.numel() + 63) // 64 * 64 for t in tensors]
    buffer = torch.empty(sum(sizes), dtype=dtype, device=tensors[0].device)
    return [b[:t.numel()].view(t.shape) for b, t in zip(buffer.split(sizes), tensors)]


# ---------------------------------------------------------------------------------------------------------------------
# Wrappers of the kernels. Tokens are always (batch * length, channels)
# ---------------------------------------------------------------------------------------------------------------------
def norm(a, a_bias, b, e, s, w, bias, want_t=True, want_y=True):
    """t = [a + a_bias] + b [+ e * s], in fp32;  y = LayerNorm(t), in bf16."""
    n, c = b.shape
    t = _empty(b, n, c, dtype=FP32) if want_t else None
    y = _empty(b, n, c) if want_y else None
    _call("norm_forward", (a, a_bias, b, e, s, w, bias, t, y), n, c)
    return t, y


def norm_backward(g1, g2, x, w, P, Q, s, gw, gb, gsum, gs, want_fp32=True, want_bf16=True):
    """G = P [+ Q * s] [+ backward of LayerNorm(x) with g1 [+ g2]]. Accumulates gw, gb, gsum = sum G and gs = sum Q * x."""
    ref = x if P is None else P
    n, c = ref.shape
    G = _empty(ref, n, c, dtype=FP32) if want_fp32 else None
    G16 = _empty(ref, n, c) if want_bf16 else None
    _call("norm_backward", (g1, g2, x, w, P, Q, s, G, G16, gw, gb, gsum, gs), n, c)
    return G, G16


def conv(a, bias, w, w_bias, ffn, width, keep):
    """x = a + bias. ffn: u = gelu(x) + gelu(dwconv(gelu(x))); otherwise u = x * sigmoid(dwconv(x)). d: output of dwconv."""
    u = torch.empty_like(a)
    d = torch.empty_like(a) if keep else None
    _call("conv_forward", (a, bias, w, w_bias, u, d), w.shape[-1], ffn, len(a) // (16 * width), width, a.shape[1])
    return u, d


def conv_backward(g1, g2, a, bias, d, w, gw, gw_bias, gbias, ffn, width):
    gx = torch.empty_like(a)
    _call("conv_backward", (g1, g2, a, bias, d, w, gx, gw, gw_bias, gbias),
          w.shape[-1], ffn, len(a) // (16 * width), width, a.shape[1])
    return gx


def matmul(x, w, bias=None, transposed=False):
    """x @ w.T + bias, or x @ w if transposed. x and the result are bf16; w and bias, fp32.

    Faster than cuBLAS when the summed dimension is small (<= 174 here); the larger products use torch.mm."""
    w = _matrix(w)
    out = w.shape[1 if transposed else 0]
    n, k = x.shape
    packed = torch.empty(_lib.tso_matmul_words(k, out), dtype=torch.int32, device=x.device)
    y = _empty(x, n, out)
    _call("matmul", (x.contiguous(), w, bias, packed, y), n, k, out, int(transposed))
    return y


def sort_by_route(route):
    """Stable argsort of every row of `route`."""
    order, inverse = torch.empty_like(route), torch.empty_like(route)
    _call("route_sort", (route, order, inverse), *route.shape)
    return order


# ---------------------------------------------------------------------------------------------------------------------
# Forward and backward passes
# ---------------------------------------------------------------------------------------------------------------------
def _forward(x, width, shifts, seeds, params, keep):
    """Runs the layers on x (batch, length, channels). Returns the output and, if keep, what each backward pass needs."""
    batch, length, channels = x.shape
    n = batch * length
    x = x.contiguous().view(n, channels)
    records = []

    count = len(NAMES)
    products = [_matrix(params[i * count + NAMES.index(name)]) for i in range(len(shifts)) for name in PRODUCT]
    products16 = _pack(products, BF16)
    torch._foreach_copy_(products16, products)
    products16 = iter(products16)

    # Arguments of `norm` that close a layer. They are applied together with the first norm of the next one.
    pending = None
    for i, shift in enumerate(shifts):
        p = SimpleNamespace(**dict(zip(NAMES, params[i * count:(i + 1) * count])))
        w = SimpleNamespace(**{name: next(products16) for name in PRODUCT})
        r = SimpleNamespace(p=p, w=w, shift=shift)
        heads = p.bias_table.shape[1]
        head_dim = channels // heads

        # Window attention
        if pending is None:
            t1 = x
            r.y1 = norm(None, None, x, None, None, p.norm1_w, p.norm1_b, want_t=False)[1]
            r.t1 = None  # the input is kept with save_for_backward
        else:
            t1, r.y1 = norm(*pending, p.norm1_w, p.norm1_b)
            r.t1 = t1
        r.qkv = matmul(r.y1, p.qkv_w, p.qkv_b)
        r.attn = _empty(x, n, channels)
        r.lse = _empty(x, n * heads, dtype=FP32) if keep else None
        _call("attention_forward", (r.qkv, p.bias_table, r.attn, r.lse),
              batch, length // width, width, shift, heads, head_dim, head_dim ** -0.5)
        r.t2, r.y2 = norm(matmul(r.attn, p.proj_w), p.proj_b, t1, None, None, p.norm2_w, p.norm2_b)

        # First ConvFFN
        r.h1 = matmul(r.y2, p.ffn1_in_w)
        r.u1, r.d1 = conv(r.h1, p.ffn1_in_b, p.ffn1_dw_w, p.ffn1_dw_b, 1, width, keep)
        r.t3, r.y3 = norm(torch.mm(r.u1, w.ffn1_out_w.t()), p.ffn1_out_b, r.t2, t1, p.scale1, p.norm3_w, p.norm3_b)

        # Route of each token (hard Gumbel-softmax) and its prompt
        r.r0 = matmul(r.y3, p.route0_w, p.route0_b)
        r.rg = F.gelu(r.r0)
        r.logits = matmul(r.rg, p.route2_w)
        r.table = torch.mm(p.emb_b, p.emb_a)
        r.seed = seeds[i]
        r.route = _empty(x, batch, length, dtype=torch.int64)
        prompt = _empty(x, n, 16, dtype=FP32)
        _call("route_forward", (r.logits, p.route2_b, r.table, r.seed, r.route, prompt), n)
        r.order = sort_by_route(r.route)

        # Selective scan in routing order. The kernel reads and writes in that order, so nothing is gathered or scattered
        r.x1 = matmul(r.y3, p.in_w)
        r.x2, r.d3 = conv(r.x1, p.in_b, p.cpe_w, p.cpe_b, 0, width, keep)
        inner = r.x2.shape[1]
        r.proj = torch.mm(r.x2, w.x_proj_w.t())
        rank = r.proj.shape[1] - 32
        r.delta = matmul(r.proj[:, :rank], p.dt_w)
        r.B, r.C = _empty(x, n, 16, dtype=FP32), _empty(x, n, 16, dtype=FP32)
        _call("build_bc", (r.proj, r.order, prompt, r.B, r.C), n, length, rank)
        r.A = -torch.exp(p.a_log)
        segment = _lib.tso_scan_segment()
        r.states = _empty(x, batch, (length + segment - 1) // segment, inner, 16, dtype=FP32) if keep else None
        r.y = _empty(x, n, inner, dtype=FP32)
        _call("scan_forward", (r.x2, r.delta, r.A, r.B, r.C, p.d_skip, p.dt_b, r.order, r.y, r.states),
              1, batch, inner, length)
        r.yn = norm(None, None, r.y, None, None, p.out_norm_w, p.out_norm_b, want_t=False)[1]

        # Second ConvFFN
        r.t4, r.y4 = norm(torch.mm(r.yn, w.out_w.t()), p.out_b, r.t3, None, None, p.norm4_w, p.norm4_b)
        r.h2 = matmul(r.y4, p.ffn2_in_w)
        r.u2, r.d2 = conv(r.h2, p.ffn2_in_b, p.ffn2_dw_w, p.ffn2_dw_b, 1, width, keep)
        pending = torch.mm(r.u2, w.ffn2_out_w.t()), p.ffn2_out_b, r.t4, r.t3, p.scale2
        if keep:
            records.append(r)

    out = norm(*pending, None, None, want_y=False)[0]
    return out.view(batch, length, channels), records


def _zero_gradients(records, device):
    """One zeroed buffer for all the gradients that the kernels accumulate; r.g holds the views of each layer."""
    shapes = [{**{name: getattr(r.p, name).shape for name in ACCUMULATED}, "table": r.table.shape} for r in records]
    size = lambda shape: (shape.numel() + 63) // 64 * 64
    buffer = torch.zeros(sum(size(s) for layer in shapes for s in layer.values()), device=device)
    start = 0
    for r, layer in zip(records, shapes):
        r.g = SimpleNamespace()
        for name, shape in layer.items():
            setattr(r.g, name, buffer[start:start + shape.numel()].view(shape))
            start += size(shape)


def _backward(G, x, width, records):
    """G: gradient of the output. Returns the gradient of x and, for every layer, those of NAMES."""
    batch, length, channels = G.shape
    n = batch * length
    G = G.contiguous().view(n, channels)
    x = x.contiguous().view(n, channels)
    _zero_gradients(records, G.device)
    layers = [(r.p, r.g) for r in records]

    # Arguments of `norm_backward` for the first norm of the layer above, applied together with the end of this one
    pending = None
    while records:
        r = records.pop()  # activations are freed as soon as they are used
        p, g, w = r.p, r.g, r.w
        t1 = r.t1 if records else x
        inner = r.x2.shape[1]

        # Second ConvFFN
        if pending is None:
            _, G16 = norm_backward(None, None, None, None, G, None, None, None, None, g.ffn2_out_b, None,
                                   want_fp32=False)
        else:
            G, G16 = norm_backward(*pending[:-1], g.ffn2_out_b, pending[-1])
            pending = None
        g.ffn2_out_w = torch.mm(G16.t(), r.u2)
        z = conv_backward(matmul(G16, p.ffn2_out_w, transposed=True), None, r.h2, p.ffn2_in_b, r.d2, p.ffn2_dw_w,
                          g.ffn2_dw_w, g.ffn2_dw_b, g.ffn2_in_b, 1, width)
        r.u2 = r.h2 = r.d2 = None
        g.ffn2_in_w = torch.mm(z.t(), r.y4)
        G_aca, G16 = norm_backward(torch.mm(z, w.ffn2_in_w), None, r.t4, p.norm4_w, G, None, None,
                                   g.norm4_w, g.norm4_b, g.out_b, None)
        r.t4 = r.y4 = None

        # Selective scan
        g.out_w = torch.mm(G16.t(), r.yn)
        gy, _ = norm_backward(matmul(G16, p.out_w, transposed=True), None, r.y, p.out_norm_w, None, None, None,
                              g.out_norm_w, g.out_norm_b, None, None, want_bf16=False)
        r.y = r.yn = None
        gx, gdelta = torch.empty_like(r.x2), torch.empty_like(r.delta)
        gB, gC = torch.zeros(2, n, 16, device=G.device).unbind(0)
        _call("scan_backward", (r.x2, r.delta, r.A, r.B, r.C, p.d_skip, p.dt_b, r.order, gy, r.states,
                                gx, gdelta, g.a_log, gB, gC, g.d_skip, g.dt_b), 1, batch, inner, length)
        r.states = r.delta = gy = None
        g.a_log = g.a_log * r.A
        rank = r.proj.shape[1] - 32
        g.dt_w = torch.mm(gdelta.t(), r.proj[:, :rank])
        gproj = torch.empty_like(r.proj)
        _call("merge_gp", (torch.mm(gdelta, w.dt_w), r.order, gB, gC, gproj), n, length, rank)
        g.x_proj_w = torch.mm(gproj.t(), r.x2)
        z = conv_backward(gx, matmul(gproj, p.x_proj_w, transposed=True), r.x1, p.in_b, r.d3, p.cpe_w,
                          g.cpe_w, g.cpe_b, g.in_b, 0, width)
        r.x2 = r.x1 = r.d3 = gx = gdelta = None
        g.in_w = torch.mm(z.t(), r.y3)
        g_scan = torch.mm(z, w.in_w)

        # Routing: straight-through gradient, which arrives through the prompt added to C
        glogits = torch.empty_like(r.logits)
        _call("route_backward", (r.logits, p.route2_b, r.table, r.seed, r.route, gC, glogits, g.table, g.route2_b), n)
        g.emb_b, g.emb_a = torch.mm(g.table, p.emb_a.t()), torch.mm(p.emb_b.t(), g.table)
        g.route2_w = torch.mm(glogits.t(), r.rg)
        z = torch.ops.aten.gelu_backward(torch.mm(glogits, w.route2_w), r.r0)
        g.route0_w = torch.mm(z.t(), r.y3)
        g.route0_b = z.float().sum(0)
        G3, G16 = norm_backward(g_scan, matmul(z, p.route0_w, transposed=True), r.t3, p.norm3_w, G_aca, G, p.scale2,
                                g.norm3_w, g.norm3_b, g.ffn1_out_b, g.scale2)
        G_aca = G = g_scan = r.t3 = r.y3 = None

        # First ConvFFN
        g.ffn1_out_w = torch.mm(G16.t(), r.u1)
        z = conv_backward(matmul(G16, p.ffn1_out_w, transposed=True), None, r.h1, p.ffn1_in_b, r.d1, p.ffn1_dw_w,
                          g.ffn1_dw_w, g.ffn1_dw_b, g.ffn1_in_b, 1, width)
        r.u1 = r.h1 = r.d1 = None
        g.ffn1_in_w = torch.mm(z.t(), r.y2)
        G_win, G16 = norm_backward(torch.mm(z, w.ffn1_in_w), None, r.t2, p.norm2_w, G3, None, None,
                                   g.norm2_w, g.norm2_b, g.proj_b, None)
        r.t2 = r.y2 = None

        # Window attention
        g.proj_w = torch.mm(G16.t(), r.attn)
        gqkv = torch.empty_like(r.qkv)
        heads = p.bias_table.shape[1]
        head_dim = channels // heads
        _call("attention_backward", (r.qkv, p.bias_table, r.attn, r.lse, matmul(G16, p.proj_w, transposed=True), gqkv,
                                     g.bias_table),
              batch, length // width, width, r.shift, heads, head_dim, head_dim ** -0.5)
        r.qkv = r.lse = r.attn = None
        _call("column_sums", (gqkv, g.qkv_b), n, 3 * channels)
        g.qkv_w = torch.mm(gqkv.t(), r.y1)
        pending = (torch.mm(gqkv, w.qkv_w), None, t1, p.norm1_w, G_win, G3, p.scale1, g.norm1_w, g.norm1_b, g.scale1)
        r.y1 = G_win = G3 = z = G16 = gqkv = None

    G, _ = norm_backward(*pending[:-1], None, pending[-1], want_bf16=False)

    # Gradients of the products: from bf16 to fp32 all at once
    products16 = [getattr(g, name) for _, g in layers for name in PRODUCT]
    products = _pack(products16, FP32)
    torch._foreach_copy_(products, products16)
    products = iter(products)
    for p, g in layers:
        for name in PRODUCT:
            setattr(g, name, next(products).view(getattr(p, name).shape))
    return G.view(batch, length, channels), [getattr(g, name) for _, g in layers for name in NAMES]


class BlockFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, width, shifts, keep, seeds, *params):
        with torch.autocast("cuda", enabled=False):
            out, ctx.records = _forward(x, width, shifts, seeds, params, keep)
        ctx.width = width
        if keep:
            ctx.save_for_backward(x)
        return out

    @staticmethod
    @torch.no_grad()
    def backward(ctx, G):
        gx, grads = _backward(G, ctx.saved_tensors[0], ctx.width, ctx.records)
        return gx, None, None, None, None, *grads


# ---------------------------------------------------------------------------------------------------------------------
def supported(block, x, x_size):
    """Whether the kernels cover this block. They are written for the MambaIRv2-Base used by TSO-LPR, on images 16 high."""
    h, w = x_size
    layer = block.layers[0]
    return (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == BF16
            and x.is_cuda and x.dtype == FP32 and block.downsample is None
            and h == 16 and w % 16 == 0 and h * w <= 1024
            and layer.dim == 174 and layer.num_heads == 6 and layer.mlp_ratio == 2 and layer.window_size == 16
            and layer.num_tokens == 128 and layer.assm.d_state == 16 and layer.convffn_kernel_size == 5)


def install(mambairv2):
    """Makes every BasicBlock of the given module (model.mambairv2) use the kernels when it can."""
    _load()
    if getattr(mambairv2.BasicBlock, "original_forward", None) is not None:
        return
    original = mambairv2.BasicBlock.original_forward = mambairv2.BasicBlock.forward

    def forward(self, x, x_size, params):
        if not supported(self, x, x_size):
            return original(self, x, x_size, params)
        # Seeds of the routing noise: they come from the PyTorch generator, so torch.manual_seed still applies
        seeds = torch.randint(0, 2 ** 32, (len(self.layers), 2), device=x.device)
        return BlockFunction.apply(x, x_size[1], [layer.shift_size for layer in self.layers], torch.is_grad_enabled(),
                                   seeds, *[p for layer in self.layers for p in layer_parameters(layer)])

    mambairv2.BasicBlock.forward = forward


def uninstall(mambairv2):
    original = getattr(mambairv2.BasicBlock, "original_forward", None)
    if original is not None:
        mambairv2.BasicBlock.forward = original
        mambairv2.BasicBlock.original_forward = None
