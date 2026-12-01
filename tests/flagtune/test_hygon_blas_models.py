# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

import flag_gems
from flag_gems.flagtune.offline.contracts.operator import load_operator_benchmark_spec
from flag_gems.flagtune.offline.train.config_space import runtime_configs_for_variant
from flag_gems.utils.libentry import find_flagtune_benchmark_target

pytestmark = pytest.mark.skipif(
    flag_gems.runtime.device.vendor_name != "hygon", reason="requires Hygon dispatch"
)


@pytest.mark.parametrize("op", ["addmm", "baddbmm", "bmm", "router_gemm"])
def test_training_and_inference_share_hygon_candidate_space(op):
    pytest.importorskip("triton.flagtune")
    contracts = Path(flag_gems.__file__).parent / "flagtune/offline/contracts/configs"
    spec = load_operator_benchmark_spec(contracts / f"{op}_hygon_flagtune_configs.yaml")
    operator = getattr(flag_gems, op)
    for name, variant in spec.operator_info.variants.items():
        _, tuner = find_flagtune_benchmark_target(operator, spec.op_id, name)
        train = runtime_configs_for_variant(spec.op_id, name, platform="hygon-bw")
        infer, _ = tuner._flagtune_configs_for_mode(
            op, flag_gems.runtime.TuningMode.EXPANDED
        )
        assert train and [c.all_kwargs() for c in train] == [
            c.all_kwargs() for c in infer
        ]
        assert len({tuple(sorted(c.all_kwargs().items())) for c in train}) >= 20
        assert all(variant.param_space.validate(c.all_kwargs()) for c in train)


@pytest.mark.parametrize(
    ("m", "n", "k", "transposed", "variant"),
    [
        (1, 256, 7168, True, "hygon_vector"),
        (8, 128, 4096, False, "hygon_shared_vector"),
        (8, 256, 7168, False, "hygon_narrow_matrix"),
        (8, 256, 7168, True, "hygon_narrow_matrix"),
    ],
)
def test_router_gemm_dispatches_model_with_weight_layout(
    monkeypatch, m, n, k, transposed, variant
):
    pytest.importorskip("triton.flagtune")
    import torch

    monkeypatch.setenv("USE_FLAGTUNE_COST_MODEL", "1")
    monkeypatch.setenv("USE_FLAGTUNE", "1")
    entry, tuner = find_flagtune_benchmark_target(
        flag_gems.router_gemm, "flaggems/router_gemm", variant
    )
    x = torch.empty((m, k), dtype=torch.bfloat16, device=flag_gems.device)
    weight = x.new_empty((k, n)).T if transposed else x.new_empty((n, k))

    class Selected(Exception):
        pass

    def capture(*args, **kwargs):
        assert args[0] is x and args[1] is weight
        if variant == "hygon_narrow_matrix":
            assert "TRANSPOSED_W" in tuner.keys
            assert kwargs["TRANSPOSED_W"] is transposed
        raise Selected

    monkeypatch.setattr(entry, "run", capture)
    with pytest.raises(Selected):
        flag_gems.router_gemm(x, weight)


@pytest.mark.parametrize("variant", ["hygon_small_splitk", "hygon_compact"])
def test_shared_gemm_kernel_keeps_separate_operator_caches(variant):
    tuners = [
        find_flagtune_benchmark_target(
            getattr(flag_gems, op), f"flaggems/{op}", variant
        )[1]
        for op in ("bmm", "baddbmm", "addmm")
    ]
    assert len({t.config_table_name for t in tuners}) == 3
    assert len({t.benchmark_table_name for t in tuners}) == 3
