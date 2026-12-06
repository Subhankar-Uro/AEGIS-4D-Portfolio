"""Frame decoding, classical quality assessment, and canonical packet construction."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import cast
from uuid import UUID, uuid4

import cv2
import numpy as np

from aegis.common.config import FrameQualityThresholdSettings
from aegis.common.contracts import (
    ArtifactReference,
    Confidence,
    ConfidenceRepresentation,
    FrameQuality,
    MetadataItem,
    Provenance,
    QualityMetric,
    SensorPacket,
    SensorPacketTiming,
    SensorSourceKind,
    SensorType,
)
from aegis.common.contracts import (
    TimestampDerivation as ContractTimestampDerivation,
)
from aegis.sensors.artifacts import StoredFrameArtifact
from aegis.sensors.clock import ReplayTick
from aegis.sensors.errors import InvalidFrameError
from aegis.sensors.types import (
    DecodedFrame,
    FrameArray,
    PixelFormat,
    SourceFrame,
    SourceKind,
    TimestampConfidence,
    TimestampDerivation,
)


class FrameDecoder:
    """Validate source pixels and freeze an immutable decoded-frame copy."""

    def __init__(self, *, checksum_enabled: bool = True) -> None:
        self._checksum_enabled = checksum_enabled

    def decode(self, frame: SourceFrame) -> DecodedFrame:
        reference = f"{frame.source_id}:{frame.frame_index:012d}"
        if frame.frame_index < 0:
            raise InvalidFrameError(reference, "frame index must be non-negative")
        if frame.source_timestamp_ns < 0:
            raise InvalidFrameError(reference, "source timestamp must be non-negative")
        pixels = frame.pixels
        if not isinstance(pixels, np.ndarray):
            raise InvalidFrameError(reference, "pixels must be a NumPy array")
        if pixels.dtype != np.uint8:
            raise InvalidFrameError(reference, "pixels must use uint8 elements")
        if pixels.ndim == 2 or (pixels.ndim == 3 and pixels.shape[2] == 1):
            pixel_format = PixelFormat.GRAY8
        elif pixels.ndim == 3 and pixels.shape[2] == 3:
            pixel_format = PixelFormat.BGR8
        elif pixels.ndim == 3 and pixels.shape[2] == 4:
            pixel_format = PixelFormat.BGRA8
        else:
            raise InvalidFrameError(reference, "pixels must be gray, BGR, or BGRA")
        if pixels.shape[0] < 1 or pixels.shape[1] < 1:
            raise InvalidFrameError(reference, "frame dimensions must be positive")
        immutable_pixels = np.ascontiguousarray(pixels).copy()
        immutable_pixels.setflags(write=False)
        raw_sha256 = (
            hashlib.sha256(immutable_pixels.tobytes()).hexdigest()
            if self._checksum_enabled
            else None
        )
        return DecodedFrame(
            frame_reference=reference,
            source_id=frame.source_id,
            source_kind=frame.source_kind,
            frame_index=frame.frame_index,
            source_timestamp_ns=frame.source_timestamp_ns,
            timestamp_derivation=frame.timestamp_derivation,
            timestamp_confidence=frame.timestamp_confidence,
            width=int(immutable_pixels.shape[1]),
            height=int(immutable_pixels.shape[0]),
            pixel_format=pixel_format,
            pixels=immutable_pixels,
            raw_sha256=raw_sha256,
            is_simulation=frame.is_simulation,
        )


@dataclass(frozen=True, slots=True)
class FrameQualityThresholds:
    """Explicit deterministic thresholds; no semantic interpretation is performed."""

    minimum_blur_variance: float = 40.0
    minimum_brightness: float = 0.05
    maximum_brightness: float = 0.95
    minimum_contrast: float = 0.03
    maximum_noise: float = 0.30
    minimum_valid_pixel_ratio: float = 0.99
    minimum_overall_reliability: float = 0.25

    def __post_init__(self) -> None:
        finite_values = (
            self.minimum_blur_variance,
            self.minimum_brightness,
            self.maximum_brightness,
            self.minimum_contrast,
            self.maximum_noise,
            self.minimum_valid_pixel_ratio,
            self.minimum_overall_reliability,
        )
        if any(not math.isfinite(value) for value in finite_values):
            raise ValueError("quality thresholds must be finite")
        if self.minimum_blur_variance < 0.0:
            raise ValueError("minimum_blur_variance must be non-negative")
        bounded = finite_values[1:]
        if any(value < 0.0 or value > 1.0 for value in bounded):
            raise ValueError("normalized quality thresholds must fall within zero and one")
        if self.minimum_brightness >= self.maximum_brightness:
            raise ValueError("minimum_brightness must be below maximum_brightness")


@dataclass(frozen=True, slots=True)
class QualityAssessment:
    """Separate classical quality dimensions and their reliability aggregation."""

    blur_variance: float
    brightness: float
    contrast: float
    noise: float
    valid_pixel_ratio: float
    overall_reliability: float
    usable: bool
    warnings: tuple[str, ...]


class FrameQualityAssessor:
    """Classical deterministic heuristics, not smoke/fire/occlusion understanding."""

    def __init__(
        self,
        thresholds: FrameQualityThresholds | FrameQualityThresholdSettings | None = None,
    ) -> None:
        self._thresholds = thresholds or FrameQualityThresholds()

    def assess(self, frame: DecodedFrame) -> QualityAssessment:
        gray = self._grayscale(frame)
        gray_float = gray.astype(np.float64)
        valid_mask = np.isfinite(gray_float)
        valid_ratio = float(np.count_nonzero(valid_mask) / gray_float.size)
        brightness = float(np.mean(gray_float[valid_mask]) / 255.0) if valid_mask.any() else 0.0
        contrast = (
            min(1.0, float(np.std(gray_float[valid_mask]) / 127.5)) if valid_mask.any() else 0.0
        )
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        blur_variance = float(laplacian.var())
        smoothed = cv2.GaussianBlur(gray, (3, 3), 0)
        noise = min(
            1.0,
            float(np.mean(np.abs(gray_float - smoothed.astype(np.float64))) / 255.0),
        )

        thresholds = self._thresholds
        warnings: list[str] = []
        if blur_variance < thresholds.minimum_blur_variance:
            warnings.append("frame_blurred")
        if brightness < thresholds.minimum_brightness:
            warnings.append("frame_too_dark")
        if brightness > thresholds.maximum_brightness:
            warnings.append("frame_too_bright")
        if contrast < thresholds.minimum_contrast:
            warnings.append("frame_low_contrast")
        if noise > thresholds.maximum_noise:
            warnings.append("frame_noise_high")
        if valid_ratio < thresholds.minimum_valid_pixel_ratio:
            warnings.append("invalid_pixel_ratio")

        blur_reliability = (
            1.0
            if thresholds.minimum_blur_variance == 0.0
            else min(1.0, blur_variance / thresholds.minimum_blur_variance)
        )
        if brightness < thresholds.minimum_brightness:
            brightness_reliability = brightness / max(thresholds.minimum_brightness, 1e-12)
        elif brightness > thresholds.maximum_brightness:
            brightness_reliability = (1.0 - brightness) / max(
                1.0 - thresholds.maximum_brightness,
                1e-12,
            )
        else:
            brightness_reliability = 1.0
        contrast_reliability = (
            1.0
            if thresholds.minimum_contrast == 0.0
            else min(1.0, contrast / thresholds.minimum_contrast)
        )
        noise_reliability = (
            1.0
            if thresholds.maximum_noise == 0.0 and noise == 0.0
            else max(0.0, 1.0 - noise / max(thresholds.maximum_noise, 1e-12))
        )
        valid_reliability = (
            1.0
            if thresholds.minimum_valid_pixel_ratio == 0.0
            else min(1.0, valid_ratio / thresholds.minimum_valid_pixel_ratio)
        )
        overall = float(
            np.mean(
                (
                    blur_reliability,
                    brightness_reliability,
                    contrast_reliability,
                    noise_reliability,
                    valid_reliability,
                )
            )
        )
        overall = min(1.0, max(0.0, overall))
        if overall < thresholds.minimum_overall_reliability:
            warnings.append("overall_reliability_below_threshold")
        return QualityAssessment(
            blur_variance=blur_variance,
            brightness=brightness,
            contrast=contrast,
            noise=noise,
            valid_pixel_ratio=valid_ratio,
            overall_reliability=overall,
            usable=not warnings,
            warnings=tuple(warnings),
        )

    @staticmethod
    def _grayscale(frame: DecodedFrame) -> FrameArray:
        if frame.pixel_format is PixelFormat.GRAY8:
            return frame.pixels if frame.pixels.ndim == 2 else frame.pixels[:, :, 0]
        if frame.pixel_format is PixelFormat.BGRA8:
            return cast(FrameArray, cv2.cvtColor(frame.pixels, cv2.COLOR_BGRA2GRAY))
        return cast(FrameArray, cv2.cvtColor(frame.pixels, cv2.COLOR_BGR2GRAY))

    def build_contract(
        self,
        *,
        packet: SensorPacket,
        assessment: QualityAssessment,
        monotonic_timestamp_ns: int,
        monotonic_clock_id: str,
        assessed_at_utc: datetime,
        quality_id_factory: Callable[[], UUID] = uuid4,
        producer: str = "aegis.m02.frame_quality",
        producer_version: str = "1",
    ) -> FrameQuality:
        """Bind heuristic measurements to the immutable canonical packet."""

        metrics = (
            QualityMetric(
                name="blur_variance", value=assessment.blur_variance, unit="intensity_squared"
            ),
            QualityMetric(name="brightness", value=assessment.brightness, unit="ratio"),
            QualityMetric(name="contrast", value=assessment.contrast, unit="ratio"),
            QualityMetric(name="noise", value=assessment.noise, unit="ratio"),
            QualityMetric(
                name="valid_pixel_ratio",
                value=assessment.valid_pixel_ratio,
                unit="ratio",
            ),
        )
        return FrameQuality(
            mission_id=packet.mission_id,
            monotonic_timestamp_ns=monotonic_timestamp_ns,
            monotonic_clock_id=monotonic_clock_id,
            provenance=Provenance(
                source_record_ids=(packet.packet_id,),
                source_artifacts=(packet.payload,),
                producer=producer,
                producer_version=producer_version,
                created_at=assessed_at_utc,
                is_simulation=packet.provenance.is_simulation,
                metadata=(MetadataItem(name="method", value="classical_image_quality_v1"),),
            ),
            quality_id=quality_id_factory(),
            packet_id=packet.packet_id,
            overall=Confidence(
                value=assessment.overall_reliability,
                representation=ConfidenceRepresentation.NORMALIZED_SCORE,
            ),
            metrics=metrics,
            usable=assessment.usable,
            degradation_reasons=assessment.warnings,
        )


@dataclass(frozen=True, slots=True)
class ReplayPacketMetadata:
    """M02 relational envelope retained alongside the canonical packet JSON."""

    replay_session_id: UUID
    emission_sequence: int
    replay_generation: int
    source_id: str
    source_kind: SourceKind
    source_frame_index: int
    source_timestamp_ns: int
    replay_timestamp_ns: int
    timestamp_derivation: TimestampDerivation
    timestamp_confidence: TimestampConfidence
    width: int
    height: int
    raw_pixel_sha256: str | None


@dataclass(frozen=True, slots=True)
class PacketBuildResult:
    packet: SensorPacket
    replay: ReplayPacketMetadata


class PacketBuilder:
    """Create existing canonical ``SensorPacket`` values with complete M02 timing."""

    def __init__(
        self,
        *,
        packet_id_factory: Callable[[], UUID] = uuid4,
        producer: str = "aegis.m02.packet_builder",
        producer_version: str = "1",
    ) -> None:
        self._packet_id_factory = packet_id_factory
        self._producer = producer
        self._producer_version = producer_version

    def build(
        self,
        *,
        mission_id: UUID,
        replay_session_id: UUID,
        sensor_id: str,
        coordinate_frame: str,
        emission_sequence: int,
        frame: DecodedFrame,
        replay_tick: ReplayTick,
        artifact: StoredFrameArtifact | ArtifactReference,
        emitted_at_utc: datetime,
        ingestion_monotonic_timestamp_ns: int,
        ingestion_clock_id: str,
        calibration_id: UUID | None = None,
        quality: QualityAssessment | None = None,
    ) -> PacketBuildResult:
        if replay_tick.source_timestamp_ns != frame.source_timestamp_ns:
            raise InvalidFrameError(
                frame.frame_reference,
                "replay-clock source timestamp does not match the decoded frame",
            )
        if emission_sequence < 0:
            raise InvalidFrameError(frame.frame_reference, "emission sequence must be non-negative")
        payload = artifact.reference if isinstance(artifact, StoredFrameArtifact) else artifact
        metadata = [
            MetadataItem(name="source_id", value=frame.source_id),
            MetadataItem(name="frame_reference", value=frame.frame_reference),
            MetadataItem(name="pixel_format", value=frame.pixel_format.value),
            MetadataItem(name="width_pixels", value=str(frame.width)),
            MetadataItem(name="height_pixels", value=str(frame.height)),
            MetadataItem(name="captured_at_semantics", value="replay_emission_utc"),
            MetadataItem(name="evidence_identity", value="original"),
        ]
        if frame.raw_sha256 is not None:
            metadata.append(MetadataItem(name="raw_pixel_sha256", value=frame.raw_sha256))
        if quality is not None:
            metadata.extend(
                (
                    MetadataItem(
                        name="quality_overall_reliability",
                        value=f"{quality.overall_reliability:.12g}",
                    ),
                    MetadataItem(name="quality_usable", value=str(quality.usable).lower()),
                )
            )
        source_record_ids = () if calibration_id is None else (calibration_id,)
        timing = SensorPacketTiming(
            replay_session_id=replay_session_id,
            source_kind=_contract_source_kind(frame.source_kind),
            source_frame_index=frame.frame_index,
            source_timestamp_ns=frame.source_timestamp_ns,
            replay_timestamp_ns=replay_tick.replay_timestamp_ns,
            replay_generation=replay_tick.generation,
            emission_sequence=emission_sequence,
            timestamp_derivation=_contract_timestamp_derivation(frame.timestamp_derivation),
            timestamp_confidence=Confidence(
                value=_timestamp_confidence_value(frame.timestamp_confidence),
                representation=ConfidenceRepresentation.NORMALIZED_SCORE,
            ),
        )
        packet = SensorPacket(
            mission_id=mission_id,
            monotonic_timestamp_ns=ingestion_monotonic_timestamp_ns,
            monotonic_clock_id=ingestion_clock_id,
            provenance=Provenance(
                source_record_ids=source_record_ids,
                source_artifacts=(payload,),
                producer=self._producer,
                producer_version=self._producer_version,
                created_at=emitted_at_utc,
                is_simulation=frame.is_simulation,
                metadata=tuple(metadata),
            ),
            packet_id=self._packet_id_factory(),
            sensor_id=sensor_id,
            sensor_type=SensorType.RGB,
            sequence_number=emission_sequence,
            captured_at=emitted_at_utc,
            coordinate_frame=coordinate_frame,
            units=("pixel",),
            payload=payload,
            calibration_id=calibration_id,
            timing=timing,
        )
        return PacketBuildResult(
            packet=packet,
            replay=ReplayPacketMetadata(
                replay_session_id=replay_session_id,
                emission_sequence=emission_sequence,
                replay_generation=replay_tick.generation,
                source_id=frame.source_id,
                source_kind=frame.source_kind,
                source_frame_index=frame.frame_index,
                source_timestamp_ns=frame.source_timestamp_ns,
                replay_timestamp_ns=replay_tick.replay_timestamp_ns,
                timestamp_derivation=frame.timestamp_derivation,
                timestamp_confidence=frame.timestamp_confidence,
                width=frame.width,
                height=frame.height,
                raw_pixel_sha256=frame.raw_sha256,
            ),
        )


def _contract_source_kind(value: SourceKind) -> SensorSourceKind:
    mapping = {
        SourceKind.VIDEO_FILE: SensorSourceKind.VIDEO_FILE,
        SourceKind.IMAGE_SEQUENCE: SensorSourceKind.IMAGE_SEQUENCE,
        SourceKind.SYNTHETIC: SensorSourceKind.SYNTHETIC,
        SourceKind.LIVE_CAMERA: SensorSourceKind.OPENCV_CAMERA,
    }
    return mapping[value]


def _contract_timestamp_derivation(value: TimestampDerivation) -> ContractTimestampDerivation:
    mapping = {
        TimestampDerivation.CONTAINER_PRESENTATION_TIME: (
            ContractTimestampDerivation.SOURCE_PRESENTATION_TIMESTAMP
        ),
        TimestampDerivation.FRAME_RATE_FALLBACK: ContractTimestampDerivation.FRAME_RATE_DERIVED,
        TimestampDerivation.SYNTHETIC_FRAME_RATE: ContractTimestampDerivation.SYNTHETIC_CLOCK,
        TimestampDerivation.LIVE_MONOTONIC_CLOCK: ContractTimestampDerivation.LIVE_CAPTURE,
    }
    return mapping[value]


def _timestamp_confidence_value(value: TimestampConfidence) -> float:
    return {
        TimestampConfidence.HIGH: 1.0,
        TimestampConfidence.MEDIUM: 0.7,
        TimestampConfidence.LOW: 0.4,
    }[value]
