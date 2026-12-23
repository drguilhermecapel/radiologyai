"""Deterministic CPU-only ultrasound burned-in text & border masker (Roadmap v3.0 §3.4).

Eliminates burned-in PHI headers/footers and non-acoustic margins in ultrasound frames
to prevent both LGPD/DICOM PS3.15 privacy leaks and spurious text shortcuts.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class UltrasoundSectorConfig:
    """Normalized border ratios to zero-mask around the ultrasound acoustic sector."""

    top_margin_ratio: float = 0.12
    bottom_margin_ratio: float = 0.08
    left_margin_ratio: float = 0.06
    right_margin_ratio: float = 0.06

    def __post_init__(self) -> None:
        ratios = (
            self.top_margin_ratio,
            self.bottom_margin_ratio,
            self.left_margin_ratio,
            self.right_margin_ratio,
        )
        if any(r < 0.0 or r >= 0.5 for r in ratios):
            msg = "All margin ratios must lie in [0.0, 0.5)."
            raise ValueError(msg)


@dataclass(frozen=True)
class BurnedInMaskReport:
    """Audit report returned after masking a 2D ultrasound grayscale frame."""

    height: int
    width: int
    masked_pixels: int
    preserved_pixels: int
    zero_phi_border_cleared: bool
    research_only: bool = True


def mask_burned_in_regions(
    frame: list[list[int]],
    config: UltrasoundSectorConfig | None = None,
) -> tuple[list[list[int]], BurnedInMaskReport]:
    """Zero-mask burned-in header/footer/side margins on a 2D grayscale frame.

    Pure-Python deterministic implementation (zero GPU / zero external deps) for
    unit-tested on-premise Zero-PHI pre-processing pipelines.
    """
    if not frame or not frame[0]:
        msg = "Input ultrasound frame must be a non-empty 2D grid."
        raise ValueError(msg)
    height = len(frame)
    width = len(frame[0])
    if any(len(row) != width for row in frame):
        msg = "Input ultrasound frame rows must have uniform width."
        raise ValueError(msg)

    cfg = config or UltrasoundSectorConfig()
    top_cut = int(height * cfg.top_margin_ratio)
    bottom_cut = height - int(height * cfg.bottom_margin_ratio)
    left_cut = int(width * cfg.left_margin_ratio)
    right_cut = width - int(width * cfg.right_margin_ratio)

    masked_frame: list[list[int]] = []
    masked_pixels = 0
    preserved_pixels = 0

    for y in range(height):
        new_row: list[int] = []
        in_y = top_cut <= y < bottom_cut
        for x in range(width):
            if in_y and left_cut <= x < right_cut:
                new_row.append(frame[y][x])
                preserved_pixels += 1
            else:
                new_row.append(0)
                masked_pixels += 1
        masked_frame.append(new_row)

    report = BurnedInMaskReport(
        height=height,
        width=width,
        masked_pixels=masked_pixels,
        preserved_pixels=preserved_pixels,
        zero_phi_border_cleared=masked_pixels > 0,
        research_only=True,
    )
    return masked_frame, report
