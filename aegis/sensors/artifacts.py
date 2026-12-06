"""Atomic, mission-scoped filesystem storage for immutable frame evidence."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath
from uuid import UUID

import cv2

from aegis.common.config import FrameArtifactFormat as FrameArtifactFormat
from aegis.common.contracts import ArtifactReference
from aegis.sensors.errors import (
    ArtifactChecksumMismatchError,
    ArtifactEncodingError,
    ArtifactMissingError,
    ArtifactPathError,
)
from aegis.sensors.types import DecodedFrame, SourceKind

_SAFE_SENSOR_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _native_path(path: Path) -> Path:
    """Use Windows extended paths for filesystem calls after containment validation."""
    if os.name != "nt":
        return path
    value = str(path)
    if value.startswith("\\\\?\\"):
        return path
    if value.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + value[2:])
    return Path("\\\\?\\" + value)


class FrameEvidenceIdentity(StrEnum):
    """M02 stores only unenhanced source evidence."""

    ORIGINAL = "original"


@dataclass(frozen=True, slots=True)
class StoredFrameArtifact:
    """Filesystem and interpretation metadata persisted separately by M02."""

    reference: ArtifactReference
    relative_path: str
    mission_id: UUID
    sensor_id: str
    frame_index: int
    source_timestamp_ns: int
    width: int
    height: int
    encoding: FrameArtifactFormat
    source_id: str
    source_kind: SourceKind
    is_simulation: bool
    evidence_identity: FrameEvidenceIdentity
    raw_pixel_sha256: str | None
    deduplicated: bool


class FrameArtifactStore:
    """Write encoded frames atomically without storing image bytes in SQLite."""

    def __init__(
        self,
        root: Path,
        *,
        artifact_format: FrameArtifactFormat = FrameArtifactFormat.PNG,
        jpeg_quality: int = 95,
        deduplicate: bool = True,
    ) -> None:
        if jpeg_quality < 1 or jpeg_quality > 100:
            raise ValueError("jpeg_quality must be between 1 and 100")
        resolved_root = root.resolve(strict=False)
        native_root = _native_path(resolved_root)
        if native_root.exists() and not native_root.is_dir():
            raise ValueError("artifact root must be a directory")
        self._root = resolved_root
        self._format = artifact_format
        self._jpeg_quality = jpeg_quality
        self._deduplicate = deduplicate

    @property
    def root(self) -> Path:
        return self._root

    def store(
        self,
        frame: DecodedFrame,
        *,
        mission_id: UUID,
        sensor_id: str,
    ) -> StoredFrameArtifact:
        """Encode and atomically publish an original frame artifact."""

        self._validate_sensor_id(sensor_id)
        encoded, media_type = self._encode(frame)
        digest = hashlib.sha256(encoded).hexdigest()
        basename = (
            f"{digest}.{self._suffix}"
            if self._deduplicate
            else f"{frame.frame_index:012d}-{digest}.{self._suffix}"
        )
        relative = PurePosixPath(
            str(mission_id),
            "sensors",
            sensor_id,
            "frames",
            digest[:2],
            basename,
        ).as_posix()
        target = _native_path(self.resolve(relative))
        target.parent.mkdir(parents=True, exist_ok=True)
        deduplicated = False
        if target.exists():
            self._verify_bytes(relative, target.read_bytes(), digest)
            deduplicated = True
        else:
            self._atomic_write(target, encoded)
            self._verify_bytes(relative, target.read_bytes(), digest)

        reference = ArtifactReference(
            uri=relative,
            media_type=media_type,
            sha256=digest,
            byte_length=len(encoded),
        )
        return StoredFrameArtifact(
            reference=reference,
            relative_path=relative,
            mission_id=mission_id,
            sensor_id=sensor_id,
            frame_index=frame.frame_index,
            source_timestamp_ns=frame.source_timestamp_ns,
            width=frame.width,
            height=frame.height,
            encoding=self._format,
            source_id=frame.source_id,
            source_kind=frame.source_kind,
            is_simulation=frame.is_simulation,
            evidence_identity=FrameEvidenceIdentity.ORIGINAL,
            raw_pixel_sha256=frame.raw_sha256,
            deduplicated=deduplicated,
        )

    @property
    def _suffix(self) -> str:
        return "png" if self._format is FrameArtifactFormat.PNG else "jpg"

    def _encode(self, frame: DecodedFrame) -> tuple[bytes, str]:
        if self._format is FrameArtifactFormat.PNG:
            extension = ".png"
            parameters = [cv2.IMWRITE_PNG_COMPRESSION, 3]
            media_type = "image/png"
        else:
            extension = ".jpg"
            parameters = [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality]
            media_type = "image/jpeg"
        success, encoded = cv2.imencode(extension, frame.pixels, parameters)
        if not success or encoded is None:
            raise ArtifactEncodingError(frame.frame_reference, self._format.value)
        return encoded.tobytes(), media_type

    @staticmethod
    def _validate_sensor_id(sensor_id: str) -> None:
        if (
            not _SAFE_SENSOR_ID.fullmatch(sensor_id)
            or sensor_id in {".", ".."}
            or ".." in sensor_id
        ):
            raise ArtifactPathError(sensor_id)

    def resolve(self, relative_path: str) -> Path:
        """Resolve a stored relative path while rejecting traversal and absolute input."""

        candidate_path = Path(relative_path)
        if candidate_path.is_absolute() or not relative_path or "\x00" in relative_path:
            raise ArtifactPathError(relative_path)
        candidate = (self._root / candidate_path).resolve(strict=False)
        if not candidate.is_relative_to(self._root):
            raise ArtifactPathError(relative_path)
        return candidate

    def read_verified(self, relative_path: str, expected_sha256: str) -> bytes:
        """Read an artifact only after existence and digest validation."""

        target = _native_path(self.resolve(relative_path))
        if not target.is_file():
            raise ArtifactMissingError(relative_path)
        content = target.read_bytes()
        self._verify_bytes(relative_path, content, expected_sha256)
        return content

    @staticmethod
    def _verify_bytes(relative_path: str, content: bytes, expected_sha256: str) -> None:
        if hashlib.sha256(content).hexdigest() != expected_sha256:
            raise ArtifactChecksumMismatchError(relative_path)

    @staticmethod
    def _atomic_write(target: Path, content: bytes) -> None:
        descriptor, temporary_name = tempfile.mkstemp(
            dir=target.parent,
            prefix=".aegis-frame-",
            suffix=".tmp",
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
