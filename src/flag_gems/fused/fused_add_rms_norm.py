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
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@triton.jit(do_not_specialize=["eps"])
def _fused_add_rms_norm_fast_kernel(
    out_x_ptr,
    out_r_ptr,
    input_ptr,
    residual_ptr,
    w_ptr,
    N: tl.constexpr,
    eps,
    BLOCK_SIZE: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offset = row * N
    out_x_ptr += offset
    out_r_ptr += offset
    input_ptr += offset
    residual_ptr += offset
    cols = tl.arange(0, BLOCK_SIZE)

    if EVEN_N:
        x = tl.load(input_ptr + cols).to(tl.float32)
        r = tl.load(residual_ptr + cols).to(tl.float32)
        x = x + r
        tl.store(out_r_ptr + cols, x.to(out_r_ptr.dtype.element_ty))
        var = tl.sum(x * x, axis=0) * (1.0 / N)
        rrms = 1.0 / tl.sqrt(var + eps)
        w = tl.load(w_ptr + cols)
        y = (x * rrms).to(input_ptr.dtype.element_ty) * w
        tl.store(out_x_ptr + cols, y)
    else:
        mask = cols < N
        x = tl.load(input_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(residual_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        x = x + r
        tl.store(out_r_ptr + cols, x.to(out_r_ptr.dtype.element_ty), mask=mask)
        var = tl.sum(x * x, axis=0) * (1.0 / N)
        rrms = 1.0 / tl.sqrt(var + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0)
        y = (x * rrms).to(input_ptr.dtype.element_ty) * w
        tl.store(out_x_ptr + cols, y, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["eps"])
def fused_add_rms_norm_loop_kernel(
    input_ptr,
    residual_ptr,
    w_ptr,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    if tl.constexpr(input_ptr.dtype.element_ty == tl.float16) or tl.constexpr(
        input_ptr.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = input_ptr.dtype.element_ty

    pid = ext.program_id(0)
    row_start = pid * N

    var_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    num_steps = tl.cdiv(N, BLOCK_SIZE)

    for step in range(0, num_steps):
        start_n = step * BLOCK_SIZE
        cols = start_n + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(input_ptr + row_start + cols, mask=mask, other=0.0).to(cdtype)
        r = tl.load(residual_ptr + row_start + cols, mask=mask, other=0.0).to(cdtype)
        x = x + r
        tl.store(residual_ptr + row_start + cols, x, mask=mask)
        var_acc += x * x

    var = tl.sum(var_acc) / N
    rrms = 1 / tl.sqrt(var + eps)

    for step in range(0, num_steps):
        start_n = step * BLOCK_SIZE
        cols = start_n + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(residual_ptr + row_start + cols, mask=mask, other=0.0).to(cdtype)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0)
        y = (x * rrms * w).to(cdtype)
        tl.store(input_ptr + row_start + cols, y, mask=mask)


@torch.library.custom_op("flag_gems::_fused_add_rms_norm_op", mutates_args=())
def _fused_add_rms_norm_op(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    N = weight.numel()
    M = x.numel() // N
    out_x = torch.empty_like(x)
    out_r = torch.empty_like(residual)
    if M == 0:
        return out_x, out_r
    BLOCK_SIZE = triton.next_power_of_2(N)
    num_warps = 4 if BLOCK_SIZE <= 2048 else 8
    with torch_device_fn.device(x.device):
        _fused_add_rms_norm_fast_kernel[(M,)](
            out_x,
            out_r,
            x,
            residual,
            weight,
            N,
            eps,
            BLOCK_SIZE=BLOCK_SIZE,
            EVEN_N=(N == BLOCK_SIZE),
            num_warps=num_warps,
        )
    return out_x, out_r


@_fused_add_rms_norm_op.register_fake
def _(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(residual)


def fused_add_rms_norm(x, residual, normalized_shape, weight, eps=1e-5):
    N = normalized_shape[0] if len(normalized_shape) == 1 else math.prod(normalized_shape)
    if not x.is_contiguous():
        x = x.contiguous()
    if not residual.is_contiguous():
        residual = residual.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()

    if N <= 4096:
        if torch.compiler.is_compiling() and not torch.is_grad_enabled():
            return _fused_add_rms_norm_op(x, residual, weight, float(eps))
        M = x.numel() // N
        if M == 0:
            return x, residual
        BLOCK_SIZE = triton.next_power_of_2(N)
        num_warps = 4 if BLOCK_SIZE <= 2048 else 8
        with torch_device_fn.device(x.device):
            _fused_add_rms_norm_fast_kernel[(M,)](
                x,
                residual,
                x,
                residual,
                weight,
                N,
                eps,
                BLOCK_SIZE=BLOCK_SIZE,
                EVEN_N=(N == BLOCK_SIZE),
                num_warps=num_warps,
            )
        return x, residual

    with torch_device_fn.device(x.device):
        BLOCK_SIZE = 1024
        fused_add_rms_norm_loop_kernel[M,](x, residual, weight, N, eps, BLOCK_SIZE)
    return x, residual
