"""Decoder, packet, artifact, and quality tests for the M02 sensor core."""

from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import cv2
import numpy as np
import pytest

from aegis.common.contracts import SensorSourceKind
from aegis.sensors import (
    ArtifactChecksumMismatchError,
    ArtifactEncodingError,
    ArtifactMissingError,
    ArtifactPathError,
    FrameArtifactFormat,
    FrameArtifactStore,
    FrameDecoder,
    FrameQualityAssessor,
    FrameQualityThresholds,
    InvalidFrameError,
    PacketBuilder,
    PixelFormat,
    ReplayClock,
    SourceFrame,
    SourceKind,
    TimestampConfidence,
    TimestampDerivation,
)

MISSION_ID = UUID("10000000-0000-0000-0000-000000000001")
SESSION_ID = UUID("20000000-0000-0000-0000-000000000001")
PACKET_ID = UUID("30000000-0000-0000-0000-000000000001")
QUALITY_ID = UUID("40000000-0000-0000-0000-000000000001")
NOW = datetime(2026, 7, 23, 12, 0, tzinfo=UTC)


def _source_frame(pixels: np.ndarray, *, simulation: bool = False) -> SourceFrame:
    return SourceFrame(
        source_id="synthetic-rgb" if simulation else "recorded-rgb",
        source_kind=SourceKind.SYNTHETIC if simulation else SourceKind.IMAGE_SEQUENCE,
        frame_index=2,
        source_timestamp_ns=200_000_000,
        timestamp_derivation=(
            TimestampDerivation.SYNTHETIC_FRAME_RATE
            if simulation
            else TimestampDerivation.FRAME_RATE_FALLBACK
        ),
        timestamp_confidence=(TimestampConfidence.HIGH if simulation else TimestampConfidence.LOW),
        pixels=pixels,
        is_simulation=simulation,
    )


def _valid_pixels() -> np.ndarray:
    pixels = np.full((64, 64, 3), 100, dtype=np.uint8)
    cv2.rectangle(pixels, (12, 12), (50, 50), (230, 230, 230), -1)
    cv2.line(pixels, (0, 63), (63, 0), (20, 20, 20), 2)
    return pixels


def test_decoder_validates_dtype_shape_checksum_and_immutable_copy() -> None:
    original = _valid_pixels()
    decoded = FrameDecoder().decode(_source_frame(original))
    assert decoded.pixel_format is PixelFormat.BGR8
    assert decoded.width == 64 and decoded.height == 64
    assert decoded.raw_sha256 is not None and len(decoded.raw_sha256) == 64
    assert decoded.pixels.flags.writeable is False
    original[:] = 0
    assert decoded.pixels.mean() > 0

    no_checksum = FrameDecoder(checksum_enabled=False).decode(_source_frame(_valid_pixels()))
    assert no_checksum.raw_sha256 is None
    with pytest.raises(InvalidFrameError) as dtype_error:
        FrameDecoder().decode(_source_frame(np.ones((4, 4), dtype=np.float32)))
    assert dtype_error.value.details["reason"] == "pixels must use uint8 elements"
    with pytest.raises(InvalidFrameError) as shape_error:
        FrameDecoder().decode(_source_frame(np.zeros((4, 4, 2), dtype=np.uint8)))
    assert shape_error.value.details["reason"] == "pixels must be gray, BGR, or BGRA"

    gray = FrameDecoder().decode(_source_frame(np.zeros((4, 5), dtype=np.uint8)))
    bgra = FrameDecoder().decode(_source_frame(np.zeros((4, 5, 4), dtype=np.uint8)))
    assert gray.pixel_format is PixelFormat.GRAY8
    assert bgra.pixel_format is PixelFormat.BGRA8


def test_artifact_store_is_atomic_deduplicated_and_integrity_checked(tmp_path: Path) -> None:
    decoded = FrameDecoder().decode(_source_frame(_valid_pixels()))
    store = FrameArtifactStore(tmp_path / "artifacts" / "missions")
    first = store.store(decoded, mission_id=MISSION_ID, sensor_id="front-rgb")
    second = store.store(decoded, mission_id=MISSION_ID, sensor_id="front-rgb")

    assert first.relative_path.startswith(f"{MISSION_ID}/sensors/front-rgb/frames/")
    assert first.reference.media_type == "image/png"
    assert first.deduplicated is False
    assert second.deduplicated is True
    assert len(list(store.root.rglob("*.png"))) == 1
    assert not list(store.root.rglob(".aegis-frame-*.tmp"))
    assert store.read_verified(first.relative_path, first.reference.sha256)

    with pytest.raises(ArtifactPathError):
        store.resolve("../escape.png")
    with pytest.raises(ArtifactPathError):
        store.store(decoded, mission_id=MISSION_ID, sensor_id="../camera")
    with pytest.raises(ArtifactMissingError):
        store.read_verified(f"{MISSION_ID}/missing.png", "a" * 64)
    with pytest.raises(ArtifactChecksumMismatchError):
        store.read_verified(first.relative_path, "b" * 64)

    target = store.resolve(first.relative_path)
    target.write_bytes(b"tampered")
    with pytest.raises(ArtifactChecksumMismatchError):
        store.read_verified(first.relative_path, first.reference.sha256)


def test_artifact_store_round_trips_a_long_filesystem_path(tmp_path: Path) -> None:
    decoded = FrameDecoder().decode(_source_frame(_valid_pixels()))
    root = tmp_path / ("nested-" + "a" * 80) / ("nested-" + "b" * 80)
    store = FrameArtifactStore(root)
    first = store.store(decoded, mission_id=MISSION_ID, sensor_id="front-rgb")
    assert len(str(store.resolve(first.relative_path))) > 260
    assert first.reference.uri == first.relative_path
    assert store.read_verified(first.relative_path, first.reference.sha256)
    assert store.store(decoded, mission_id=MISSION_ID, sensor_id="front-rgb").deduplicated


def test_jpeg_artifact_metadata_is_explicit(tmp_path: Path) -> None:
    decoded = FrameDecoder().decode(_source_frame(_valid_pixels()))
    store = FrameArtifactStore(
        tmp_path / "missions",
        artifact_format=FrameArtifactFormat.JPEG,
        jpeg_quality=88,
        deduplicate=False,
    )
    artifact = store.store(decoded, mission_id=MISSION_ID, sensor_id="front-rgb")
    assert artifact.relative_path.endswith(".jpg")
    assert artifact.reference.media_type == "image/jpeg"
    assert artifact.encoding is FrameArtifactFormat.JPEG
    assert artifact.evidence_identity.value == "original"


def test_artifact_configuration_and_encoding_failures_are_explicit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="jpeg_quality"):
        FrameArtifactStore(tmp_path / "invalid", jpeg_quality=0)
    root_file = tmp_path / "not-a-directory"
    root_file.write_text("file", encoding="utf-8")
    with pytest.raises(ValueError, match="directory"):
        FrameArtifactStore(root_file)

    store = FrameArtifactStore(tmp_path / "missions")
    for unsafe in ("", "\x00", str((tmp_path / "absolute.png").resolve())):
        with pytest.raises(ArtifactPathError):
            store.resolve(unsafe)

    decoded = FrameDecoder().decode(_source_frame(_valid_pixels()))
    monkeypatch.setattr(
        "aegis.sensors.artifacts.cv2.imencode",
        lambda *_: (False, None),
    )
    with pytest.raises(ArtifactEncodingError) as error:
        store.store(decoded, mission_id=MISSION_ID, sensor_id="front-rgb")
    assert error.value.code.value == "artifact_encoding_failed"


def test_failed_atomic_publish_leaves_no_partial_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decoded = FrameDecoder().decode(_source_frame(_valid_pixels()))
    store = FrameArtifactStore(tmp_path / "missions")

    def fail_replace(_: Path, __: Path) -> None:
        raise OSError("injected atomic publish failure")

    monkeypatch.setattr("aegis.sensors.artifacts.os.replace", fail_replace)
    with pytest.raises(OSError, match="injected"):
        store.store(decoded, mission_id=MISSION_ID, sensor_id="front-rgb")
    assert not list(store.root.rglob("*.png"))
    assert not list(store.root.rglob(".aegis-frame-*.tmp"))


def test_packet_builder_populates_canonical_timing_and_simulation_identity(tmp_path: Path) -> None:
    decoded = FrameDecoder().decode(_source_frame(_valid_pixels(), simulation=True))
    artifact = FrameArtifactStore(tmp_path / "missions").store(
        decoded,
        mission_id=MISSION_ID,
        sensor_id="front-rgb",
    )
    clock = ReplayClock(deterministic_no_wait=True)
    clock.start(decoded.source_timestamp_ns)
    tick = clock.tick(decoded.source_timestamp_ns)
    assessment = FrameQualityAssessor().assess(decoded)
    result = PacketBuilder(packet_id_factory=lambda: PACKET_ID).build(
        mission_id=MISSION_ID,
        replay_session_id=SESSION_ID,
        sensor_id="front-rgb",
        coordinate_frame="front_rgb_optical",
        emission_sequence=7,
        frame=decoded,
        replay_tick=tick,
        artifact=artifact,
        emitted_at_utc=NOW,
        ingestion_monotonic_timestamp_ns=900,
        ingestion_clock_id="replay-worker-1",
        quality=assessment,
    )

    packet = result.packet
    assert packet.packet_id == PACKET_ID
    assert packet.provenance.is_simulation is True
    assert packet.payload == artifact.reference
    assert packet.timing is not None
    assert packet.timing.source_kind is SensorSourceKind.SYNTHETIC
    assert packet.timing.source_frame_index == 2
    assert packet.timing.emission_sequence == packet.sequence_number == 7
    assert packet.timing.timestamp_confidence.value == 1.0
    assert result.replay.source_id == "synthetic-rgb"

    quality = FrameQualityAssessor().build_contract(
        packet=packet,
        assessment=assessment,
        monotonic_timestamp_ns=901,
        monotonic_clock_id="replay-worker-1",
        assessed_at_utc=NOW,
        quality_id_factory=lambda: QUALITY_ID,
    )
    assert quality.quality_id == QUALITY_ID
    assert quality.packet_id == PACKET_ID
    assert quality.provenance.source_record_ids == (PACKET_ID,)
    assert {metric.name for metric in quality.metrics} == {
        "blur_variance",
        "brightness",
        "contrast",
        "noise",
        "valid_pixel_ratio",
    }


def test_packet_builder_rejects_mismatched_clock_and_negative_sequence(tmp_path: Path) -> None:
    decoded = FrameDecoder().decode(_source_frame(_valid_pixels()))
    artifact = FrameArtifactStore(tmp_path / "missions").store(
        decoded,
        mission_id=MISSION_ID,
        sensor_id="front-rgb",
    )
    clock = ReplayClock(deterministic_no_wait=True)
    clock.start()
    mismatched = clock.tick(decoded.source_timestamp_ns + 1)
    builder = PacketBuilder(packet_id_factory=lambda: PACKET_ID)
    arguments = {
        "mission_id": MISSION_ID,
        "replay_session_id": SESSION_ID,
        "sensor_id": "front-rgb",
        "coordinate_frame": "front_rgb_optical",
        "frame": decoded,
        "artifact": artifact.reference,
        "emitted_at_utc": NOW,
        "ingestion_monotonic_timestamp_ns": 1,
        "ingestion_clock_id": "clock",
    }
    with pytest.raises(InvalidFrameError) as mismatch_error:
        builder.build(emission_sequence=0, replay_tick=mismatched, **arguments)  # type: ignore[arg-type]
    assert "does not match" in str(mismatch_error.value.details["reason"])

    valid_clock = ReplayClock(deterministic_no_wait=True)
    valid_clock.start(decoded.source_timestamp_ns)
    with pytest.raises(InvalidFrameError) as sequence_error:
        builder.build(
            emission_sequence=-1,
            replay_tick=valid_clock.tick(decoded.source_timestamp_ns),
            **arguments,  # type: ignore[arg-type]
        )
    assert sequence_error.value.details["reason"] == "emission sequence must be non-negative"


@pytest.mark.parametrize(
    ("pixels", "warning"),
    [
        (np.zeros((64, 64, 3), dtype=np.uint8), "frame_too_dark"),
        (np.full((64, 64, 3), 255, dtype=np.uint8), "frame_too_bright"),
        (np.full((64, 64, 3), 128, dtype=np.uint8), "frame_low_contrast"),
    ],
)
def test_quality_flags_dark_bright_and_low_contrast(
    pixels: np.ndarray,
    warning: str,
) -> None:
    assessment = FrameQualityAssessor().assess(FrameDecoder().decode(_source_frame(pixels)))
    assert warning in assessment.warnings
    assert assessment.usable is False


def test_quality_distinguishes_blurred_and_valid_frames() -> None:
    sharp = _valid_pixels()
    blurred = cv2.GaussianBlur(sharp, (31, 31), 0)
    thresholds = FrameQualityThresholds(minimum_blur_variance=100.0)
    assessor = FrameQualityAssessor(thresholds)
    blurred_assessment = assessor.assess(FrameDecoder().decode(_source_frame(blurred)))
    valid_assessment = FrameQualityAssessor().assess(FrameDecoder().decode(_source_frame(sharp)))

    assert "frame_blurred" in blurred_assessment.warnings
    assert valid_assessment.blur_variance > 40.0
    assert valid_assessment.brightness > 0.05
    assert valid_assessment.contrast > 0.03
    assert valid_assessment.noise < 0.30
    assert valid_assessment.valid_pixel_ratio == 1.0
    assert valid_assessment.usable is True


def test_quality_threshold_validation_noise_and_grayscale_paths() -> None:
    with pytest.raises(ValueError, match="finite"):
        FrameQualityThresholds(minimum_contrast=float("nan"))
    with pytest.raises(ValueError, match="non-negative"):
        FrameQualityThresholds(minimum_blur_variance=-1.0)
    with pytest.raises(ValueError, match="zero and one"):
        FrameQualityThresholds(maximum_noise=2.0)
    with pytest.raises(ValueError, match="below"):
        FrameQualityThresholds(minimum_brightness=0.8, maximum_brightness=0.2)

    rng = np.random.default_rng(42)
    noisy = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    assessment = FrameQualityAssessor(FrameQualityThresholds(maximum_noise=0.01)).assess(
        FrameDecoder().decode(_source_frame(noisy))
    )
    assert "frame_noise_high" in assessment.warnings

    bgra = np.zeros((32, 32, 4), dtype=np.uint8)
    bgra[:, :16, :3] = 255
    bgra[:, :, 3] = 255
    bgra_assessment = FrameQualityAssessor().assess(FrameDecoder().decode(_source_frame(bgra)))
    assert 0.0 <= bgra_assessment.overall_reliability <= 1.0
