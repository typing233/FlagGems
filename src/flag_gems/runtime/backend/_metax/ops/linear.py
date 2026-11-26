# Copyright 2026 FlagOS Contributors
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

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit(do_not_specialize=["M"])
def _metax_linear_nt_kernel(
    A,
    W,
    BIAS_PTR,
    C,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_wn: tl.constexpr,
    stride_cm: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    UPGRADE_A: tl.constexpr,
    UPGRADE_W: tl.constexpr,
    UPGRADE_C: tl.constexpr,
    pipeline: tl.constexpr,
    scenario: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if EVEN_M:
        ram = tl.max_contiguous(tl.multiple_of(rm, BLOCK_M), BLOCK_M)
    else:
        ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    if EVEN_N:
        rbn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_N), BLOCK_N)
    else:
        rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)

    rk = tl.arange(0, BLOCK_K)
    if UPGRADE_A:
        a_ptrs = A + (ram[:, None].to(tl.int64) * stride_am + rk[None, :])
    else:
        a_ptrs = A + (ram[:, None] * stride_am + rk[None, :])
    if UPGRADE_W:
        w_ptrs = W + (rk[:, None] + rbn[None, :].to(tl.int64) * stride_wn)
    else:
        w_ptrs = W + (rk[:, None] + rbn[None, :] * stride_wn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            a = tl.load(a_ptrs)
            w = tl.load(w_ptrs)
        else:
            k_rem = K - k * BLOCK_K
            a = tl.load(a_ptrs, mask=rk[None, :] < k_rem, other=0.0)
            w = tl.load(w_ptrs, mask=rk[:, None] < k_rem, other=0.0)
        acc = tl.dot(a, w, acc, out_dtype=tl.float32, allow_tf32=False)
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    if HAS_BIAS:
        bias = tl.load(BIAS_PTR + rn, mask=rn < N, other=0.0).to(tl.float32)
        acc += bias[None, :]

    if UPGRADE_C:
        c_ptrs = C + (rm[:, None].to(tl.int64) * stride_cm + rn[None, :])
    else:
        c_ptrs = C + (rm[:, None] * stride_cm + rn[None, :])

    out = acc.to(C.dtype.element_ty)
    if EVEN_M and EVEN_N:
        tl.store(c_ptrs, out)
    else:
        tl.store(c_ptrs, out, mask=(rm < M)[:, None] & (rn < N)[None, :])


@triton.jit(do_not_specialize=["M"])
def _metax_linear_nt_splitk_partial(
    A,
    W,
    P,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_wn: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    pipeline: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
    grid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // grid_n
    pid_n = pid % grid_n

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if EVEN_M:
        ram = tl.max_contiguous(tl.multiple_of(rm, BLOCK_M), BLOCK_M)
    else:
        ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    if EVEN_N:
        rbn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_N), BLOCK_N)
    else:
        rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)

    total_k_iters = tl.cdiv(K, BLOCK_K)
    k_per_split = tl.cdiv(total_k_iters, SPLIT_K)
    k_start = pid_k * k_per_split
    k_end = min(k_start + k_per_split, total_k_iters)

    rk = tl.arange(0, BLOCK_K)
    k_off = k_start * BLOCK_K + rk
    a_ptrs = A + (ram[:, None] * stride_am + k_off[None, :])
    w_ptrs = W + (k_off[:, None] + rbn[None, :] * stride_wn)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(k_start, k_end):
        if EVEN_K:
            a = tl.load(a_ptrs)
            w = tl.load(w_ptrs)
        else:
            k_rem = K - k * BLOCK_K
            a = tl.load(a_ptrs, mask=rk[None, :] < k_rem, other=0.0)
            w = tl.load(w_ptrs, mask=rk[:, None] < k_rem, other=0.0)
        acc = tl.dot(a, w, acc, out_dtype=tl.float32, allow_tf32=False)
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    p_ptrs = P + (pid_k * M * N + rm[:, None] * N + rn[None, :])
    if EVEN_M and EVEN_N:
        tl.store(p_ptrs, acc)
    else:
        tl.store(p_ptrs, acc, mask=(rm < M)[:, None] & (rn < N)[None, :])


@triton.jit(do_not_specialize=["total_elems"])
def _metax_splitk_reduce_kernel(
    P,
    C,
    BIAS_PTR,
    total_elems,
    N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total_elems
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in range(0, SPLIT_K):
        acc += tl.load(P + s * total_elems + offs, mask=mask, other=0.0)
    if HAS_BIAS:
        col = offs % N
        acc += tl.load(BIAS_PTR + col, mask=mask, other=0.0).to(tl.float32)
    tl.store(C + offs, acc.to(C.dtype.element_ty), mask=mask)


def _select_metax_linear_config(M: int, N: int, K: int):
    """Hardware-tuned cpasync & two-step Split-K selection for MetaX C500 (104 SMs, 64 KiB smem)."""
    if M <= 16:
        if N >= 32768:
            return 16, 128, 64, "cpasync", "", 4, 4, 1
        if N >= 8192:
            return 16, 64, 64, "cpasync", "", 4, 4, 1
        if K >= 4096:
            return 16, 64, 64, "basic", "", 2, 4, 4
        return 16, 64, 64, "basic", "", 2, 4, 2
    if M <= 32:
        if N >= 32768:
            return 32, 128, 64, "cpasync", "", 4, 4, 1
        if N >= 8192:
            return 32, 64, 64, "cpasync", "", 4, 4, 1
        if K >= 4096:
            return 32, 64, 64, "basic", "", 2, 4, 4
        return 32, 64, 64, "cpasync", "", 4, 4, 1
    if M <= 64:
        if N >= 8192:
            return 64, 128, 64, "cpasync", "", 4, 4, 1
        if K >= 4096 and N <= 4096:
            return 64, 64, 64, "basic", "", 2, 4, 4
        return 64, 64, 64, "cpasync", "", 4, 4, 1
    if M <= 256:
        if K >= 4096 and N <= 4096 and M <= 128:
            return 64, 64, 64, "cpasync", "unroll", 4, 4, 1
        return 128, 64, 64, "cpasync", "unroll", 4, 4, 1
    if M >= 8192 and K >= 4096:
        return 256, 256, 32, "basic", "fullstage", 2, 8, 1
    return 128, 128, 64, "cpasync", "unroll", 4, 4, 1


def linear_nt_dispatch(a_2d: torch.Tensor, weight: torch.Tensor, bias=None, out: torch.Tensor = None):
    M, K = a_2d.shape
    N = weight.shape[0]
    if out is None:
        out = torch.empty((M, N), device=a_2d.device, dtype=a_2d.dtype)
    if M == 0 or N == 0:
        return out
    if K == 0:
        if bias is not None:
            out.copy_(bias.unsqueeze(0).expand(M, N))
        else:
            out.zero_()
        return out

    bm, bn, bk, pipe, scen, ns, nw, sk = _select_metax_linear_config(M, N, K)
    if M > 256 and (M % bm) != 0 and out.stride(0) == N and out.stride(1) == 1:
        m_main = (M // bm) * bm
        linear_nt_dispatch(a_2d[:m_main], weight, bias, out[:m_main])
        linear_nt_dispatch(a_2d[m_main:], weight, bias, out[m_main:])
        return out
    has_bias = bias is not None
    bias_ptr = bias if has_bias else weight
    even_m = (M % bm == 0)
    even_n = (N % bn == 0)
    even_k = (K % bk == 0)
    upgrade_a = (M * a_2d.stride(0)) >= (1 << 31)
    upgrade_w = (N * weight.stride(0)) >= (1 << 31)
    upgrade_c = (M * out.stride(0)) >= (1 << 31)

    def _run():
        if sk == 1 or upgrade_a or upgrade_w or upgrade_c:
            grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
            _metax_linear_nt_kernel[grid](
                a_2d,
                weight,
                bias_ptr,
                out,
                M,
                N,
                K,
                a_2d.stride(0),
                weight.stride(0),
                out.stride(0),
                HAS_BIAS=has_bias,
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_K=bk,
                GROUP_M=8,
                EVEN_M=even_m,
                EVEN_N=even_n,
                EVEN_K=even_k,
                UPGRADE_A=upgrade_a,
                UPGRADE_W=upgrade_w,
                UPGRADE_C=upgrade_c,
                pipeline=pipe,
                scenario=scen,
                num_stages=ns,
                num_warps=nw,
            )
        else:
            partials = torch.empty((sk, M, N), device=a_2d.device, dtype=torch.float32)
            grid_p = (triton.cdiv(M, bm) * triton.cdiv(N, bn), sk)
            grid_r = (triton.cdiv(M * N, 512),)
            _metax_linear_nt_splitk_partial[grid_p](
                a_2d,
                weight,
                partials,
                M,
                N,
                K,
                a_2d.stride(0),
                weight.stride(0),
                SPLIT_K=sk,
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_K=bk,
                EVEN_M=even_m,
                EVEN_N=even_n,
                EVEN_K=even_k,
                pipeline=pipe,
                num_stages=ns,
                num_warps=nw,
            )
            _metax_splitk_reduce_kernel[grid_r](
                partials,
                out,
                bias_ptr,
                M * N,
                N,
                SPLIT_K=sk,
                HAS_BIAS=has_bias,
                BLOCK=512,
                num_warps=4,
            )

    if torch.cuda.current_device() != a_2d.device.index:
        with torch_device_fn.device(a_2d.device):
            _run()
    else:
        _run()
    return out


def linear(input: torch.Tensor, weight: torch.Tensor, bias=None) -> torch.Tensor:
    logger.debug("GEMS_METAX LINEAR")
    input_dim = input.dim()
    if input_dim == 1:
        input = input.unsqueeze(0)
        single_1d = True
    else:
        single_1d = False

    batch_dims = input.shape[:-1]
    K = input.shape[-1]
    M = input.numel() // K if K > 0 else 0
    N = weight.shape[0]

    if input.stride(-1) != 1 or (input.ndim > 2 and not input.is_contiguous()):
        input_flat = input.contiguous().view(M, K)
    else:
        input_flat = input.view(M, K)

    if not weight.is_contiguous():
        weight = weight.contiguous()
    if bias is not None and not bias.is_contiguous():
        bias = bias.contiguous()

    if input_flat.dtype != weight.dtype or input_flat.dtype not in (torch.float16, torch.bfloat16):
        from flag_gems.ops.linear import linear as generic_linear
        out = generic_linear(input_flat, weight, bias)
    else:
        out = linear_nt_dispatch(input_flat, weight, bias)

    out = out.view(*batch_dims, N)
    if single_1d:
        out = out.squeeze(0)
    return out
