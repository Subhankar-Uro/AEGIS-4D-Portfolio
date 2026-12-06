
"""Seeded frame source from the original AEGIS-4D replay pipeline."""
from __future__ import annotations
import math
import numpy as np
from aegis.sensors.errors import SourceNotOpenError, SourceValidationError
from aegis.sensors.types import FrameArray, FrameSourceCapabilities, FrameSourceMetadata, SourceFrame, SourceKind, TimestampConfidence, TimestampDerivation


def _positive_finite(value: float) -> bool:
    return math.isfinite(value) and value > 0.0


def _timestamp_from_rate(frame_index: int, fps: float) -> int:
    return round(frame_index * 1_000_000_000 / fps)


class SyntheticFrameSource:
    """Seeded moving-geometric-object source intended for tests and simulation."""

    def __init__(
        self,
        *,
        width: int = 64,
        height: int = 48,
        fps: float = 10.0,
        frame_count: int = 10,
        seed: int = 0,
        source_id: str = "synthetic-rgb",
    ) -> None:
        if width < 8 or height < 8:
            raise ValueError("synthetic dimensions must each be at least eight pixels")
        if not _positive_finite(fps):
            raise ValueError("fps must be finite and positive")
        if frame_count < 1:
            raise ValueError("frame_count must be positive")
        self._width = width
        self._height = height
        self._fps = float(fps)
        self._frame_count = frame_count
        self._seed = seed
        self._source_id = source_id.strip()
        if not self._source_id:
            raise ValueError("source_id must contain non-whitespace characters")
        self._metadata: FrameSourceMetadata | None = None
        self._next_index = 0

    @property
    def is_open(self) -> bool:
        return self._metadata is not None

    @property
    def metadata(self) -> FrameSourceMetadata:
        if self._metadata is None:
            raise SourceNotOpenError(self._source_id)
        return self._metadata

    @property
    def next_frame_index(self) -> int:
        if not self.is_open:
            raise SourceNotOpenError(self._source_id)
        return self._next_index

    def open(self) -> FrameSourceMetadata:
        self._next_index = 0
        self._metadata = FrameSourceMetadata(
            source_id=self._source_id,
            kind=SourceKind.SYNTHETIC,
            width=self._width,
            height=self._height,
            fps=self._fps,
            frame_count=self._frame_count,
            capabilities=FrameSourceCapabilities(
                seek_by_frame=True,
                seek_by_timestamp=True,
                known_frame_count=True,
                live=False,
            ),
            is_simulation=True,
        )
        return self._metadata

    def read(self) -> SourceFrame | None:
        if not self.is_open:
            raise SourceNotOpenError(self._source_id)
        if self._next_index >= self._frame_count:
            return None
        frame_index = self._next_index
        self._next_index += 1
        return SourceFrame(
            source_id=self._source_id,
            source_kind=SourceKind.SYNTHETIC,
            frame_index=frame_index,
            source_timestamp_ns=_timestamp_from_rate(frame_index, self._fps),
            timestamp_derivation=TimestampDerivation.SYNTHETIC_FRAME_RATE,
            timestamp_confidence=TimestampConfidence.HIGH,
            pixels=self._render(frame_index),
            is_simulation=True,
        )

    def _render(self, frame_index: int) -> FrameArray:
        y_grid, x_grid = np.indices((self._height, self._width), dtype=np.uint16)
        pixels = np.empty((self._height, self._width, 3), dtype=np.uint8)
        pixels[:, :, 0] = ((x_grid + self._seed * 3) % 64).astype(np.uint8)
        pixels[:, :, 1] = ((y_grid + self._seed * 5) % 64).astype(np.uint8)
        pixels[:, :, 2] = ((x_grid + y_grid + self._seed * 7) % 64).astype(np.uint8)
        side = max(4, min(self._width, self._height) // 6)
        x_start = (self._seed + frame_index * 3) % (self._width - side + 1)
        y_start = (self._seed * 2 + frame_index * 2) % (self._height - side + 1)
        pixels[y_start : y_start + side, x_start : x_start + side] = (20, 220, 250)
        pixels.setflags(write=False)
        return pixels

    def seek_frame(self, frame_index: int) -> None:
        if not self.is_open:
            raise SourceNotOpenError(self._source_id)
        if frame_index < 0 or frame_index >= self._frame_count:
            raise SourceValidationError(self._source_id, "frame seek target is outside the source")
        self._next_index = frame_index

    def seek_timestamp(self, source_timestamp_ns: int) -> None:
        if source_timestamp_ns < 0:
            raise SourceValidationError(
                self._source_id, "timestamp seek target must be non-negative"
            )
        frame_index = math.ceil(source_timestamp_ns * self._fps / 1_000_000_000)
        self.seek_frame(frame_index)

    def close(self) -> None:
        self._metadata = None
        self._next_index = 0
