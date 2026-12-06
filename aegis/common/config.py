
"""Configuration contracts retained for synthetic replay."""
from __future__ import annotations
from enum import StrEnum
from typing import Annotated, Self
from pydantic import BaseModel, ConfigDict, Field, model_validator


UnitInterval = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]


NonNegativeFiniteFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]


class IngestionOverflowPolicy(StrEnum):
    """M02 producer/consumer overflow behavior."""

    BLOCK_PRODUCER = "block_producer"
    DROP_OLDEST = "drop_oldest"
    DROP_NEWEST = "drop_newest"


class FrameArtifactFormat(StrEnum):
    """Lossless or explicitly configured lossy frame artifact encoding."""

    PNG = "png"
    JPEG = "jpeg"


class FrozenConfigModel(BaseModel):
    """Base for immutable nested configuration records."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class FrameQualityThresholdSettings(FrozenConfigModel):
    """Deterministic, non-semantic image-quality heuristic thresholds."""

    minimum_blur_variance: NonNegativeFiniteFloat = 40.0
    minimum_brightness: UnitInterval = 0.05
    maximum_brightness: UnitInterval = 0.95
    minimum_contrast: UnitInterval = 0.03
    maximum_noise: UnitInterval = 0.30
    minimum_valid_pixel_ratio: UnitInterval = 0.99
    minimum_overall_reliability: UnitInterval = 0.25

    @model_validator(mode="after")
    def validate_brightness_window(self) -> Self:
        if self.minimum_brightness >= self.maximum_brightness:
            raise ValueError(
                "replay.quality_thresholds.minimum_brightness must be below maximum_brightness"
            )
        return self
