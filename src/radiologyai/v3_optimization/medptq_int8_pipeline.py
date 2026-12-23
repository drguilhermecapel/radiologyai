"""MedPTQ Real INT8 TensorRT Quantization & <15s Clinical SLA Gate (Section 3.2).

Enforces Roadmap Master v3.0 quantization invariants:
- Rejects PyTorch fake quantization for clinical latency claims (must use real TensorRT INT8/QDQ).
- Enforces |delta_mDSC| <= 0.006 vs FP32 baseline (MedPTQ, J. Med. Imaging 2026).
- Enforces single-GPU on-premise hospital latency SLA < 15.0 seconds/study.
"""

from __future__ import annotations

from dataclasses import dataclass

ALLOWED_REAL_INT8_BACKENDS = frozenset({"tensorrt_int8_qdq", "onnx_modelopt_trt_int8"})


@dataclass(frozen=True)
class QuantizationBenchmark:
    model_name: str
    backend: str
    fp32_mdsc: float
    int8_mdsc: float
    fp32_latency_s: float
    int8_latency_s: float
    fp32_size_mb: float
    int8_size_mb: float


@dataclass(frozen=True)
class QuantizationGateResult:
    passed: bool
    delta_mdsc: float
    speedup_ratio: float
    compression_ratio: float
    violations: list[str]


def validate_medptq_int8_release(
    bench: QuantizationBenchmark,
    max_mdsc_drop: float = 0.006,
    max_latency_s: float = 15.0,
    min_speedup: float = 1.5,
) -> QuantizationGateResult:
    """Validate real INT8 TensorRT quantization against MedPTQ and clinical SLA gates."""
    violations: list[str] = []
    sizes = (bench.fp32_size_mb, bench.int8_size_mb)
    times = (bench.fp32_latency_s, bench.int8_latency_s)
    if not all(0 < value < float("inf") for value in sizes + times + (max_latency_s, min_speedup)):
        raise ValueError("Invalid benchmark measurements")
    if not all(0 <= value <= 1 for value in (bench.fp32_mdsc, bench.int8_mdsc, max_mdsc_drop)):
        raise ValueError("Invalid Dice metrics")
    delta_mdsc = abs(bench.fp32_mdsc - bench.int8_mdsc)
    speedup = bench.fp32_latency_s / max(bench.int8_latency_s, 1e-6)
    compression = bench.fp32_size_mb / max(bench.int8_size_mb, 1e-6)

    if bench.backend not in ALLOWED_REAL_INT8_BACKENDS:
        violations.append(
            f"BLOCKED_BACKEND: '{bench.backend}' is not a verified real INT8 TensorRT backend "
            "(PyTorch fake quantization yields zero real latency gain)"
        )
    if delta_mdsc > max_mdsc_drop:
        violations.append(
            f"DICE_DEGRADATION: |delta_mDSC|={delta_mdsc:.4f} > limit {max_mdsc_drop:.4f}"
        )
    if bench.int8_latency_s >= max_latency_s:
        violations.append(
            f"SLA_LATENCY_EXCEEDED: {bench.int8_latency_s:.2f}s >= {max_latency_s:.2f}s SLA"
        )
    if speedup < min_speedup:
        violations.append(
            f"INSUFFICIENT_SPEEDUP: {speedup:.2f}x < {min_speedup:.2f}x minimum speedup"
        )

    return QuantizationGateResult(
        passed=(len(violations) == 0),
        delta_mdsc=delta_mdsc,
        speedup_ratio=speedup,
        compression_ratio=compression,
        violations=violations,
    )
