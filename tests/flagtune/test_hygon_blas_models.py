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
        assert all(variant.param_space.validate(c.all_kwargs()) for c in train)
