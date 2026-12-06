"""Structured local errors for the M02 sensor pipeline."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum


class SensorErrorCode(StrEnum):
    """Stable machine-readable failures exposed by the sensor core."""

    SOURCE_NOT_OPEN = "source_not_open"
    SOURCE_OPEN_FAILED = "source_open_failed"
    SOURCE_INVALID = "source_invalid"
    SOURCE_OPERATION_UNSUPPORTED = "source_operation_unsupported"
    FRAME_DECODE_FAILED = "frame_decode_failed"
    INVALID_FRAME = "invalid_frame"
    INVALID_REPLAY_CLOCK_OPERATION = "invalid_replay_clock_operation"
    QUEUE_CLOSED = "queue_closed"
    QUEUE_FULL = "queue_full"
    ARTIFACT_PATH_INVALID = "artifact_path_invalid"
    ARTIFACT_MISSING = "artifact_missing"
    ARTIFACT_CHECKSUM_MISMATCH = "artifact_checksum_mismatch"
    ARTIFACT_ENCODING_FAILED = "artifact_encoding_failed"


class SensorPipelineError(RuntimeError):
    """Base error carrying a safe code, message, and structured details."""

    def __init__(
        self,
        code: SensorErrorCode,
        message: str,
        *,
        details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = dict(details or {})


class SourceNotOpenError(SensorPipelineError):
    def __init__(self, source_id: str) -> None:
        super().__init__(
            SensorErrorCode.SOURCE_NOT_OPEN,
            "The frame source is not open.",
            details={"source_id": source_id},
        )


class SourceOpenError(SensorPipelineError):
    def __init__(self, source_id: str, reason: str) -> None:
        super().__init__(
            SensorErrorCode.SOURCE_OPEN_FAILED,
            "The frame source could not be opened.",
            details={"source_id": source_id, "reason": reason},
        )


class SourceValidationError(SensorPipelineError):
    def __init__(self, source_id: str, reason: str) -> None:
        super().__init__(
            SensorErrorCode.SOURCE_INVALID,
            "The frame source metadata or content is invalid.",
            details={"source_id": source_id, "reason": reason},
        )


class UnsupportedSourceOperationError(SensorPipelineError):
    def __init__(self, source_id: str, operation: str) -> None:
        super().__init__(
            SensorErrorCode.SOURCE_OPERATION_UNSUPPORTED,
            "The frame source does not support the requested operation.",
            details={"source_id": source_id, "operation": operation},
        )


class FrameDecodeError(SensorPipelineError):
    def __init__(self, source_id: str, frame_index: int, reason: str) -> None:
        super().__init__(
            SensorErrorCode.FRAME_DECODE_FAILED,
            "A source frame could not be decoded.",
            details={"source_id": source_id, "frame_index": frame_index, "reason": reason},
        )


class InvalidFrameError(SensorPipelineError):
    def __init__(self, frame_reference: str, reason: str) -> None:
        super().__init__(
            SensorErrorCode.INVALID_FRAME,
            "The decoded frame does not satisfy the pixel contract.",
            details={"frame_reference": frame_reference, "reason": reason},
        )


class ReplayClockError(SensorPipelineError):
    def __init__(self, operation: str, reason: str) -> None:
        super().__init__(
            SensorErrorCode.INVALID_REPLAY_CLOCK_OPERATION,
            "The replay-clock operation is invalid.",
            details={"operation": operation, "reason": reason},
        )


class IngestionQueueClosedError(SensorPipelineError):
    def __init__(self) -> None:
        super().__init__(SensorErrorCode.QUEUE_CLOSED, "The ingestion queue is closed.")


class IngestionQueueFullError(SensorPipelineError):
    def __init__(self, capacity: int) -> None:
        super().__init__(
            SensorErrorCode.QUEUE_FULL,
            "The ingestion queue remained full until the producer timeout.",
            details={"capacity": capacity},
        )


class ArtifactPathError(SensorPipelineError):
    def __init__(self, relative_path: str) -> None:
        super().__init__(
            SensorErrorCode.ARTIFACT_PATH_INVALID,
            "The artifact path escapes or violates the configured artifact root.",
            details={"relative_path": relative_path},
        )


class ArtifactMissingError(SensorPipelineError):
    def __init__(self, relative_path: str) -> None:
        super().__init__(
            SensorErrorCode.ARTIFACT_MISSING,
            "The referenced frame artifact is missing.",
            details={"relative_path": relative_path},
        )


class ArtifactChecksumMismatchError(SensorPipelineError):
    def __init__(self, relative_path: str) -> None:
        super().__init__(
            SensorErrorCode.ARTIFACT_CHECKSUM_MISMATCH,
            "The frame artifact checksum does not match its immutable metadata.",
            details={"relative_path": relative_path},
        )


class ArtifactEncodingError(SensorPipelineError):
    def __init__(self, frame_reference: str, encoding: str) -> None:
        super().__init__(
            SensorErrorCode.ARTIFACT_ENCODING_FAILED,
            "The frame artifact could not be encoded.",
            details={"frame_reference": frame_reference, "encoding": encoding},
        )
