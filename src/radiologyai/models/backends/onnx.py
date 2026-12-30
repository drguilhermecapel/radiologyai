"""ONNX Runtime inference backend (research use only, not a medical device)."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from radiologyai.models.backends.base import InferenceBackend

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
from radiologyai.models.card import ModelCard


class OnnxSession(Protocol):
    """Minimal protocol for an ONNX Runtime inference session."""

    def get_inputs(self) -> Sequence[Any]:
        """Return input metadata objects with a ``name`` attribute."""
        ...

    def run(
        self,
        output_names: Sequence[str] | None,
        input_feed: dict[str, npt.NDArray[np.float32]],
    ) -> Sequence[Any]:
        """Execute inference and return sequence of output arrays."""
        ...


SessionFactory = Callable[[Path, Sequence[str]], OnnxSession]


class OnnxBackend(InferenceBackend):
    """Fail-closed ONNX Runtime backend for research-only inference."""

    def __init__(
        self,
        card: ModelCard,
        weights_path: str | Path,
        *,
        providers: Sequence[str] = ("CPUExecutionProvider",),
        session_factory: SessionFactory | None = None,
    ) -> None:
        if card.backend != "onnx":
            raise ValueError(f"Expected card.backend == 'onnx', got {card.backend!r}.")

        path = Path(weights_path)
        card.verify_weights(path)

        if session_factory is not None:
            session = session_factory(path, providers)
        else:
            ort = importlib.import_module("onnxruntime")
            session = ort.InferenceSession(str(path), providers=list(providers))

        inputs = session.get_inputs()
        if not inputs:
            raise ValueError("ONNX session reported no input tensors.")

        self._card = card
        self._weights_path = path
        self._providers = tuple(providers)
        self._session = session
        self._input_name: str = str(inputs[0].name)

    @property
    def labels(self) -> tuple[str, ...]:
        return self._card.labels

    def _fit(self, plane: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        """Center-crop and resize a 2D image to the input side declared in the card."""
        height, width = self._card.input_shape[-2:]
        if plane.shape == (height, width):
            return plane
        if height != width:
            raise ValueError(f"Cannot fit image to non-square input {height}x{width}.")
        import numpy as np

        from radiologyai.analysis.adapters.xr_common import (
            XRV_SCALE,
            crop_and_resize,
            require_backend,
        )

        require_backend("skimage", extra="xray")
        # The resize pads borders with 0, which is mid-gray in the [-1024, 1024] scale used
        # for training and evaluation but black in [0, 1]. Resize in the former, as they do.
        scaled = crop_and_resize((2.0 * plane - 1.0) * np.float32(XRV_SCALE), height)
        fitted = np.clip((scaled / np.float32(XRV_SCALE) + 1.0) / 2.0, 0.0, 1.0)
        return np.asarray(fitted, dtype=np.float32)

    def predict(self, image: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        """Probabilities, one per label, for a 2D image in [0, 1].

        The first graph output must already be a probability. Values outside [0, 1]
        (typically logits) are refused: thresholds and reports read them as
        probabilities (REQ-208).
        """
        import numpy as np

        arr = np.asarray(image, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError("Input image contains NaN or Inf values.")

        if arr.ndim == 2:
            batch = self._fit(arr)[np.newaxis, np.newaxis, ...]
        elif arr.ndim == 3:
            batch = np.expand_dims(arr, axis=0)
        else:
            batch = arr
        outputs = self._session.run(None, {self._input_name: batch})
        if not outputs:
            raise RuntimeError("ONNX session returned no outputs.")

        raw = np.asarray(outputs[0], dtype=np.float32)
        if raw.size == 0:
            raise RuntimeError("ONNX session returned an empty output array.")

        probs = raw.reshape(-1)
        if not np.isfinite(probs).all():
            raise ValueError("ONNX model output contains NaN or Inf values.")

        expected = len(self._card.labels)
        if probs.shape != (expected,):
            raise ValueError(f"Expected {expected} outputs, got shape {probs.shape}.")

        low, high = float(probs.min()), float(probs.max())
        if low < 0.0 or high > 1.0:
            raise ValueError(
                f"ONNX model output [{low:g}, {high:g}] is not a probability; "
                "export the graph with the sigmoid included."
            )

        return probs.astype(np.float32, copy=False)

    def describe(self) -> dict[str, Any]:
        return {
            "backend": "onnx",
            "card_id": self._card.card_id,
            "version": self._card.version,
            "weights_sha256": self._card.weights_sha256,
            "providers": list(self._providers),
            "input_name": self._input_name,
            "research_only": True,
        }
