# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import time
from functools import cached_property

from flag_gems import runtime
from flag_gems.flagtune.inference import cost_model
from flag_gems.utils.libentry import (
    LibTuner,
    LibTunerRunMode,
    _infer_tensor_dtypes,
    _supports_flagtune_cost_model,
)


class SharedGemmTuner(LibTuner.get("flagtune")):
    """Keep timings and model winners per public op for a shared producer kernel."""

    @cached_property
    def cache_key(self):
        return f"{self._flagtune_op_name}_{self._flagtune_variant}_{super().cache_key}"


# A fixed launch must stay available on machines without a matching model.
# Cache the probe by the same device, operator, variant and dtype as LibTuner.
_model_ready = set()
_retry_after = {}


def use_tuned_path(tuner, **tensor_args):
    if (
        tuner._run_mode is not LibTunerRunMode.NORMAL
        or getattr(tuner, "_benchmark_capture", None) is not None
    ):
        return True
    supported = _supports_flagtune_cost_model(tuner)
    mode = runtime.resolve_tuning_mode(
        tuner._flagtune_op_name, supports_cost_model=supported
    )
    if mode is not runtime.TuningMode.COST_MODEL:
        return mode is runtime.TuningMode.EXPANDED
    if (
        runtime.resolve_cost_model_intent(supports_cost_model=supported)
        is runtime.CostModelIntent.REQUIRED
    ):
        return True
    if not cost_model.available()[0]:
        return False
    key = cost_model.identity_cache_key(tuner, tensor_args, runtime.device.vendor_name)
    if cost_model.is_auto_disabled(*cost_model.failure_key(tuner, tensor_args)):
        return False
    if key in _model_ready:
        return True
    if time.monotonic() < _retry_after.get(key, 0):
        return False
    try:
        with cost_model.cost_model_boundary("preload"):
            loaded = cost_model.load_model(
                tuner, key, tensor_args, _infer_tensor_dtypes
            )
    except cost_model.flagtune_error_types():
        _retry_after[key] = time.monotonic() + cost_model._AUTO_RETRY_SECONDS
        return False
    if loaded is None:
        return False
    _model_ready.add(key)
    _retry_after.pop(key, None)
    return True
