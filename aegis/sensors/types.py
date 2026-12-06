"""Typed, transport-neutral values for deterministic M02 frame ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol, TypeAlias

import numpy as np
from numpy.typing import NDArray

FrameArray: TypeAlias = NDArray[np.uint8]


class SourceKind(StrEnum):
    """Origin of an RGB frame."""

    VIDEO_FILE = "video_file"
    IMAGE_SEQUENCE = "image_sequence"
    SYNTHETIC = "synthetic"
    LIVE_CAMERA = "live_camera"


class TimestampDerivation(StrEnum):
    """How a source-relative frame timestamp was obtained."""

    CONTAINER_PRESENTATION_TIME = "container_presentation_time"
    FRAME_RATE_FALLBACK = "frame_rate_fallback"
    SYNTHETIC_FRAME_RATE = "synthetic_frame_rate"
    LIVE_MONOTONIC_CLOCK = "live_monotonic_clock"
    LIVE_BACKEND_PRESENTATION_TIME = "live_backend_presentation_time"


class TimestampConfidence(StrEnum):
    """Qualitative trust attached to source timing metadata."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class PixelFormat(StrEnum):
    """Decoded OpenCV-compatible pixel layout."""

    GRAY8 = "gray8"
    BGR8 = "bgr8"
    BGRA8 = "bgra8"


class CameraBackend(StrEnum):
    """OpenCV Windows capture backend selected by the operator."""

    AUTOMATIC = "automatic"
    DSHOW = "dshow"
    MSMF = "msmf"


class CameraReadiness(StrEnum):
    """Result of a bounded physical-camera readiness check."""

    READY = "ready"
    UNAVAILABLE = "unavailable"
    BUSY = "busy"
    TIMED_OUT = "timed_out"
    UNSTABLE = "unstable"


class CameraSelectionSource(StrEnum):
    """Why a candidate was chosen."""

    EXPLICIT = "explicit"
    LAST_KNOWN = "last_known"
    RANKED_PROBE = "ranked_probe"


@dataclass(frozen=True, slots=True)
class FrameSourceCapabilities:
    """Operations and metadata guarantees exposed by a frame source."""

    seek_by_frame: bool
    seek_by_timestamp: bool
    known_frame_count: bool
    live: bool


@dataclass(frozen=True, slots=True)
class FrameSourceMetadata:
    """Validated metadata exposed after a source opens successfully."""

    source_id: str
    kind: SourceKind
    width: int
    height: int
    fps: float | None
    frame_count: int | None
    capabilities: FrameSourceCapabilities
    is_simulation: bool


@dataclass(frozen=True, slots=True)
class CameraNegotiation:
    """Requested and actually negotiated live-camera properties."""

    device_index: int
    backend: CameraBackend
    requested_width: int
    requested_height: int
    requested_fps: float
    negotiated_width: int
    negotiated_height: int
    negotiated_fps: float | None
    fallback_used: bool


@dataclass(frozen=True, slots=True)
class CameraProbeResult:
    """One camera index proven openable during an explicit probe action."""

    device_index: int
    display_name: str
    backend: CameraBackend
    negotiated_width: int
    negotiated_height: int
    negotiated_fps: float | None


@dataclass(frozen=True, slots=True)
class CameraMode:
    """A physical camera mode in pixels and frames per second."""

    width: int
    height: int
    fps: float | None


@dataclass(frozen=True, slots=True)
class CameraCandidate:
    """Typed evidence for one index/backend camera candidate."""

    logical_name: str
    device_index: int
    backend: CameraBackend
    selection_source: CameraSelectionSource
    requested_mode: CameraMode
    negotiated_mode: CameraMode | None
    readiness: CameraReadiness
    failure_reason: str | None
    confidence: float
    unique_frames: int = 0
    measured_unique_fps: float = 0.0
    open_elapsed_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class SourceFrame:
    """One source-ordered frame before decoder validation."""

    source_id: str
    source_kind: SourceKind
    frame_index: int
    source_timestamp_ns: int
    timestamp_derivation: TimestampDerivation
    timestamp_confidence: TimestampConfidence
    pixels: FrameArray
    is_simulation: bool


@dataclass(frozen=True, slots=True)
class DecodedFrame:
    """Validated immutable pixel evidence plus its raw-pixel digest."""

    frame_reference: str
    source_id: str
    source_kind: SourceKind
    frame_index: int
    source_timestamp_ns: int
    timestamp_derivation: TimestampDerivation
    timestamp_confidence: TimestampConfidence
    width: int
    height: int
    pixel_format: PixelFormat
    pixels: FrameArray
    raw_sha256: str | None
    is_simulation: bool


class FrameSource(Protocol):
    """Typed boundary shared by recorded, synthetic, and live sources."""

    @property
    def is_open(self) -> bool:
        """Return whether the source currently owns open resources."""

        ...

    @property
    def metadata(self) -> FrameSourceMetadata:
        """Return validated source metadata after opening."""

        ...

    @property
    def next_frame_index(self) -> int:
        """Return the source index that the next successful read will emit."""

        ...

    def open(self) -> FrameSourceMetadata:
        """Open and validate the source."""

        ...

    def read(self) -> SourceFrame | None:
        """Return the next ordered frame, or ``None`` at a clean end-of-file."""

        ...

    def seek_frame(self, frame_index: int) -> None:
        """Position the next read at an exact source-frame index."""

        ...

    def seek_timestamp(self, source_timestamp_ns: int) -> None:
        """Position the next read at the first supported timestamp at or after a target."""

        ...

    def close(self) -> None:
        """Release source resources idempotently."""

        ...


PathLike: TypeAlias = str | Path
