# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging
from pathlib import Path

import torch
import triton
import triton.language as tl

from flag_gems.ops.mm import router_gemm as generic_router_gemm
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner

from flag_gems.utils.libentry import LibTuner

logger = logging.getLogger(__name__)
EXPAND_CONFIG_FILENAME = str(
    Path(__file__).resolve().parent.parent / "router_gemm_mthreads_expand.yaml"
)


def _default_configs():
    return [
        triton.Config(
            dict(BM=bm, BN=bn, BK=bk, GROUP_M=group_m, SIMT=simt, SPLIT_K=split),
            num_warps=4,
            num_stages=stages,
        )
        for bm, bn, bk, group_m, simt, split, stages in (
            (16, 16, 32, 1, False, 1, 2),
            (32, 32, 32, 4, False, 1, 2),
            (64, 32, 32, 4, False, 1, 2),
            (1, 4, 128, 1, True, 1, 1),
            (1, 4, 128, 1, True, 8, 1),
        )
    ]


# Split-K search limits for partition size, workspace, and program count.
_SPLIT_K_CANDIDATES = (1, 2, 4, 8, 16, 32)
_MIN_K_PER_SPLIT = 256
_MAX_SPLIT_K_WORKSPACE_BYTES = 32 * 1024**2
_MAX_SPLIT_K_PROGRAMS_PER_SM = 4


@triton.jit
def _router_simt(
    X,
    W,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SXM: tl.constexpr,
    SXK: tl.constexpr,
    SWN: tl.constexpr,
    SWK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    # Reuse one token across BN expert dot products without copying the weights.
    nm, nn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    pid = tl.program_id(0)
    split = pid // (nm * nn) % SPLIT_K
    iterations = tl.cdiv(K, BK * SPLIT_K)
    ki = tl.arange(0, BK).to(tl.int64) + split * iterations * BK
    mi = (pid // nn % nm).to(tl.int64)
    ni = (pid % nn * BN + tl.arange(0, BN)).to(tl.int64)
    xp = X + mi * SXM
    wp = W + ni[:, None] * SWN
    acc = tl.zeros((BN, BK), tl.float32)
    for i in range(iterations):
        ks = ki + i * BK
        x = tl.load(xp + ks * SXK, ks < K, 0).to(tl.float32)
        w = tl.load(
            wp + ks[None, :] * SWK, (ni[:, None] < N) & (ks[None, :] < K), 0
        ).to(tl.float32)
        acc = tl.fma(x[None, :], w, acc)
    result = tl.sum(acc, 1)
    tl.store(Y + split.to(tl.int64) * M * N + mi * N + ni, result, ni < N)


@triton.jit
def _router_mma(
    X,
    W,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SXM: tl.constexpr,
    SXK: tl.constexpr,
    SWN: tl.constexpr,
    SWK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    nm, nn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    split = tl.program_id(0) // (nm * nn) % SPLIT_K
    pid = tl.program_id(0) % (nm * nn)
    group = pid // (GROUP_M * nn)
    first_m = group * GROUP_M
    group_m = tl.minimum(nm - first_m, GROUP_M)
    local = pid % (GROUP_M * nn)
    mi = (first_m + local % group_m) * BM + tl.arange(0, BM)
    ni = local // group_m * BN + tl.arange(0, BN)
    iterations = tl.cdiv(K, BK * SPLIT_K)
    ki = tl.arange(0, BK) + split * iterations * BK
    mi = tl.max_contiguous(tl.multiple_of(mi, BM), BM)
    ni = tl.max_contiguous(tl.multiple_of(ni, BN), BN)
    ki = tl.max_contiguous(tl.multiple_of(ki, BK), BK)
    xp = X + mi[:, None].to(tl.int64) * SXM + ki[None, :].to(tl.int64) * SXK
    wp = W + ni[None, :].to(tl.int64) * SWN + ki[:, None].to(tl.int64) * SWK
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(iterations):
        if K % (BK * SPLIT_K) == 0:
            if M % BM == 0:
                x = tl.load(xp)
            else:
                x = tl.load(xp, mi[:, None] < M, 0)
            if N % BN == 0:
                w = tl.load(wp)
            else:
                w = tl.load(wp, ni[None, :] < N, 0)
        else:
            x = tl.load(xp, (mi[:, None] < M) & (ki[None, :] + i * BK < K), 0)
            w = tl.load(wp, (ni[None, :] < N) & (ki[:, None] + i * BK < K), 0)
        acc = tl.dot(x, w, acc)
        xp += BK * SXK
        wp += BK * SWK
    tl.store(
        Y + split.to(tl.int64) * M * N + mi[:, None].to(tl.int64) * N + ni[None, :],
        acc,
        (mi[:, None] < M) & (ni[None, :] < N),
    )


@libentry()
@triton.jit
def _router_reduce_kernel(
    P,
    Y,
    SIZE: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), tl.float32)
    for split in tl.static_range(SPLIT_K):
        acc += tl.load(P + split * SIZE + i, i < SIZE, 0)
    tl.store(Y + i, acc, i < SIZE)


def _router_bench_post_hook(args, exception):
    # Autotuning must include the reduction in each split-K candidate's timing.
    if exception is None and args["SPLIT_K"] > 1:
        size = args["M"] * args["N"]
        _router_reduce_kernel[(triton.cdiv(size, 256),)](
            args["P"], args["Y"], size, args["SPLIT_K"], 256, num_warps=4
        )


def _prune_router(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    m, n, k = args["M"], args["N"], args["K"]
    properties = triton.runtime.driver.active.utils.get_device_properties(
        args["X"].device.index
    )
    sm = properties["multiprocessor_count"]
    shared_bytes = properties["max_shared_mem"]
    result = []
    for config in configs:
        meta = config.kwargs
        bm, bn, bk = meta["BM"], meta["BN"], meta["BK"]
        split = meta["SPLIT_K"]
        if meta["SIMT"]:
            if not args["ALLOW_SIMT"]:
                continue
        elif (bm + bn) * bk * 2 * config.num_stages > shared_bytes:
            continue
        tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
        if split > args["MAX_SPLIT"] or (
            split > 1
            and (k < bk * split or tiles * split > _MAX_SPLIT_K_PROGRAMS_PER_SM * sm)
        ):
            continue
        result.append(config)
    return result


class _RouterTuner(LibTuner.get("flagtune")):
    """Include the split-K reduction when measuring a candidate."""

    def _bench(self, *args, config, **meta):
        options = {**meta, **config.all_kwargs()}
        values = {**dict(zip(self.arg_names, args)), **options}

        def launch():
            self.fn.run(*args, **options)
            self.post_hook(values, exception=None)

        try:
            return self.do_bench(launch, quantiles=(0.5, 0.2, 0.8))
        except triton.runtime.errors.OutOfResources:
            return [float("inf")] * 3


# MAX_SPLIT, ALLOW_SIMT and *_ALIGNMENT are host pruning/cache metadata.
# They remain kernel parameters so LibEntry and LibTuner key them correctly.
@libentry()
@libtuner(
    configs=_default_configs(),
    policy=_RouterTuner,
    key=[
        "M",
        "N",
        "K",
        "SXM",
        "SXK",
        "SWN",
        "SWK",
        "MAX_SPLIT",
        "ALLOW_SIMT",
        "X_ALIGNMENT",
        "W_ALIGNMENT",
    ],
    prune_configs_by={"early_config_prune": _prune_router},
    post_hook=_router_bench_post_hook,
    flagtune_op_name="router_gemm",
    flagtune_expand_op_name="router_gemm_mthreads",
    flagtune_op_id="flaggems/router_gemm",
    flagtune_variant="gemm",
    flagtune_dtype_resolver=lambda args: (
        args["X"].dtype, args["W"].dtype, args["Y"].dtype
    ),
    flagtune_yaml_path=EXPAND_CONFIG_FILENAME,
    use_cuda_graph=True,
    rep=20,
)
@triton.jit
def _router_kernel(
    X,
    W,
    Y,
    P,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SXM: tl.constexpr,
    SXK: tl.constexpr,
    SWN: tl.constexpr,
    SWK: tl.constexpr,
    MAX_SPLIT: tl.constexpr,
    ALLOW_SIMT: tl.constexpr,
    X_ALIGNMENT: tl.constexpr,
    W_ALIGNMENT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SIMT: tl.constexpr,
):
    if SPLIT_K > 1:
        Y = P
    if SIMT:
        _router_simt(X, W, Y, M, N, K, SXM, SXK, SWN, SWK, BM, BN, BK, SPLIT_K)
    else:
        _router_mma(X, W, Y, M, N, K, SXM, SXK, SWN, SWK, BM, BN, BK, SPLIT_K, GROUP_M)


def router_gemm(input, weight):
    logger.debug("GEMS MTHREADS ROUTER GEMM")
    if (
        input.ndim != 2
        or weight.ndim != 2
        or input.device != weight.device
        or input.dtype != weight.dtype
        or input.dtype not in (torch.float16, torch.bfloat16)
    ):
        return generic_router_gemm(input, weight)
    m, k = input.shape
    n, weight_k = weight.shape
    if k != weight_k:
        raise ValueError("router_gemm requires matching reduction dimensions")
    if k == 0:
        return torch.zeros((m, n), dtype=torch.float32, device=input.device)
    sxm, sxk = input.stride()
    swn, swk = weight.stride()
    out = torch.empty((m, n), dtype=torch.float32, device=input.device)
    if m == 0 or n == 0:
        return out
    bytes_per_split = m * n * out.element_size()
    split_limit = min(
        _SPLIT_K_CANDIDATES[-1],
        max(1, k // _MIN_K_PER_SPLIT),
        max(1, _MAX_SPLIT_K_WORKSPACE_BYTES // bytes_per_split),
    )
    max_split = max(split for split in _SPLIT_K_CANDIDATES if split <= split_limit)
    allow_simt = (m <= 16 or n <= 8) and sxk == swk == 1
    partial = torch.empty(
        (max_split * m * n if max_split > 1 else 0,),
        device=input.device,
        dtype=torch.float32,
    )
    grid = lambda meta: (
        triton.cdiv(m, meta["BM"]) * triton.cdiv(n, meta["BN"]) * meta["SPLIT_K"],
    )
    with torch_device_fn.device(input.device):
        # SPLIT_K=1 writes out directly; larger splits write FP32 partials.
        _, meta = _router_kernel[grid](
            input,
            weight,
            out,
            partial,
            m,
            n,
            k,
            sxm,
            sxk,
            swn,
            swk,
            max_split,
            allow_simt,
            input.data_ptr() % 16,
            weight.data_ptr() % 16,
        )
        if meta["SPLIT_K"] > 1:
            # The next launch waits for all partials, then sums them in a fixed
            # order without atomic updates to the output.
            _router_reduce_kernel[(triton.cdiv(m * n, 256),)](
                partial, out, m * n, meta["SPLIT_K"], 256, num_warps=4
            )
    return out
