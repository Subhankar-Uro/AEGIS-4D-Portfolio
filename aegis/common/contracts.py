
"""Canonical transport-neutral contracts retained for synthetic replay."""
from __future__ import annotations
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Self
from uuid import UUID
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator


def _normalize_utc(value: datetime) -> datetime:
    """Reject naive wall-clock values and normalize aware values to UTC."""

    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must include a UTC offset")
    return value.astimezone(UTC)


def _reject_nil_uuid(value: UUID) -> UUID:
    """Keep the all-zero UUID from becoming a domain identity."""

    if value.int == 0:
        raise ValueError("record identifiers must not be the nil UUID")
    return value


UtcTimestamp = Annotated[datetime, AfterValidator(_normalize_utc)]


RecordId = Annotated[UUID, AfterValidator(_reject_nil_uuid)]


NonEmptyString = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=512),
]


CoordinateFrame = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=128),
]


UnitName = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=64),
]


FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


ProbabilityValue = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]


MonotonicNanoseconds = Annotated[int, Field(ge=0)]


MonotonicClockId = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=120),
]


class ContractModel(BaseModel):
    """Strict immutable base for every nested and top-level contract."""

    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        validate_default=True,
    )


class SensorType(StrEnum):
    """Sensor modalities supported by the Version 1 contract boundary."""

    RGB = "rgb"
    DEPTH = "depth"
    THERMAL = "thermal"
    GPS = "gps"
    IMU = "imu"


class SensorSourceKind(StrEnum):
    """Origin adapter that emitted a sensor packet."""

    VIDEO_FILE = "video_file"
    IMAGE_SEQUENCE = "image_sequence"
    SYNTHETIC = "synthetic"
    OPENCV_CAMERA = "opencv_camera"


class TimestampDerivation(StrEnum):
    """How a source-relative timestamp was obtained."""

    SOURCE_PRESENTATION_TIMESTAMP = "source_presentation_timestamp"
    FRAME_RATE_DERIVED = "frame_rate_derived"
    SYNTHETIC_CLOCK = "synthetic_clock"
    LIVE_CAPTURE = "live_capture"


class ConfidenceRepresentation(StrEnum):
    """Interpretation attached to a bounded confidence value."""

    PROBABILITY = "probability"
    CALIBRATED_PROBABILITY = "calibrated_probability"
    NORMALIZED_SCORE = "normalized_score"


class ArtifactReference(ContractModel):
    """Immutable content-addressed reference to raw or derived bytes."""

    uri: NonEmptyString
    media_type: NonEmptyString
    sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    byte_length: Annotated[int, Field(ge=0)]


class MetadataItem(ContractModel):
    """A frozen string metadata entry without a mutable catch-all mapping."""

    name: NonEmptyString
    value: NonEmptyString


class Provenance(ContractModel):
    """Audit metadata retained with every persisted domain record."""

    source_record_ids: tuple[RecordId, ...] = ()
    source_artifacts: tuple[ArtifactReference, ...] = ()
    producer: NonEmptyString
    producer_version: NonEmptyString
    model_adapter: NonEmptyString | None = None
    model_version: NonEmptyString | None = None
    created_at: UtcTimestamp
    is_simulation: bool
    metadata: tuple[MetadataItem, ...] = ()

    @field_validator("source_record_ids")
    @classmethod
    def source_records_are_unique(cls, value: tuple[UUID, ...]) -> tuple[UUID, ...]:
        """Reject ambiguous duplicate lineage edges."""

        if len(value) != len(set(value)):
            raise ValueError("source_record_ids must be unique")
        return value

    @model_validator(mode="after")
    def model_identity_is_complete(self) -> Self:
        """Never retain a model name without the exact model version."""

        if (self.model_adapter is None) != (self.model_version is None):
            raise ValueError("model_adapter and model_version must be supplied together")
        metadata_names = [item.name for item in self.metadata]
        if len(metadata_names) != len(set(metadata_names)):
            raise ValueError("provenance metadata names must be unique")
        return self


class Confidence(ContractModel):
    """Bounded confidence whose statistical meaning is explicit."""

    value: ProbabilityValue
    representation: ConfidenceRepresentation


class QualityMetric(ContractModel):
    """Named deterministic frame-quality metric."""

    name: NonEmptyString
    value: FiniteFloat
    unit: UnitName


class SensorPacketTiming(ContractModel):
    """Replay-specific timing envelope attached to M02 sensor packets.

    Source and replay timestamps are relative nanosecond values. They are not
    represented as incident wall time. ``replay_generation`` changes whenever
    a seek may move the source position backwards, while ``emission_sequence``
    continues to order packets emitted by a replay session.
    """

    replay_session_id: RecordId
    source_kind: SensorSourceKind
    source_frame_index: Annotated[int, Field(ge=0)]
    source_timestamp_ns: MonotonicNanoseconds
    replay_timestamp_ns: MonotonicNanoseconds
    replay_generation: Annotated[int, Field(ge=0)]
    emission_sequence: Annotated[int, Field(ge=0)]
    timestamp_derivation: TimestampDerivation
    timestamp_confidence: Confidence


class MissionRecord(ContractModel, ABC):
    """Common persistence-facing API for immutable mission records."""

    mission_id: RecordId
    monotonic_timestamp_ns: MonotonicNanoseconds
    monotonic_clock_id: MonotonicClockId
    provenance: Provenance

    @property
    @abstractmethod
    def record_id(self) -> UUID:
        """Return the unique identity of this persisted record."""

    @property
    def recorded_at(self) -> datetime:
        """Return the normalized UTC creation time used for persistence."""

        return self.provenance.created_at


class SensorPacket(MissionRecord):
    """Immutable raw sensor packet reference and capture metadata."""

    packet_id: RecordId
    sensor_id: NonEmptyString
    sensor_type: SensorType
    sequence_number: Annotated[int, Field(ge=0)]
    captured_at: UtcTimestamp
    coordinate_frame: CoordinateFrame
    units: Annotated[tuple[UnitName, ...], Field(min_length=1)]
    payload: ArtifactReference
    calibration_id: RecordId | None = None
    timing: SensorPacketTiming | None = None

    @property
    def record_id(self) -> UUID:
        """Return the packet identity."""

        return self.packet_id

    @field_validator("units")
    @classmethod
    def units_are_unique(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """Reject redundant unit declarations."""

        if len(value) != len(set(value)):
            raise ValueError("sensor packet units must be unique")
        return value

    @model_validator(mode="after")
    def calibration_is_traceable(self) -> Self:
        """Retain the calibration record used to interpret this packet."""

        if (
            self.calibration_id is not None
            and self.calibration_id not in self.provenance.source_record_ids
        ):
            raise ValueError("packet provenance must reference calibration_id")
        if self.timing is not None:
            if self.timing.emission_sequence != self.sequence_number:
                raise ValueError("packet sequence_number must match timing emission_sequence")
            if (
                self.timing.source_kind is SensorSourceKind.SYNTHETIC
                and not self.provenance.is_simulation
            ):
                raise ValueError("synthetic sensor packets must be labelled as simulation")
        return self


class FrameQuality(MissionRecord):
    """Quality assessment tied to one immutable sensor packet."""

    quality_id: RecordId
    packet_id: RecordId
    overall: Confidence
    metrics: Annotated[tuple[QualityMetric, ...], Field(min_length=1)]
    usable: bool
    degradation_reasons: tuple[NonEmptyString, ...] = ()

    @property
    def record_id(self) -> UUID:
        """Return the quality-assessment identity."""

        return self.quality_id

    @model_validator(mode="after")
    def quality_details_are_consistent(self) -> Self:
        """Require unique metrics and a visible reason for unusable input."""

        metric_names = [metric.name for metric in self.metrics]
        if len(metric_names) != len(set(metric_names)):
            raise ValueError("quality metric names must be unique")
        if not self.usable and not self.degradation_reasons:
            raise ValueError("unusable frames require at least one degradation reason")
        if self.packet_id not in self.provenance.source_record_ids:
            raise ValueError("frame-quality provenance must reference packet_id")
        return self
