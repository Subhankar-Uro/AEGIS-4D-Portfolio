"""Replay-time scheduling with an injectable deterministic no-wait mode."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic_ns, sleep

from aegis.sensors.errors import ReplayClockError


@dataclass(frozen=True, slots=True)
class ReplayTick:
    """Timestamp and scheduling result for one emitted source frame."""

    generation: int
    source_timestamp_ns: int
    replay_timestamp_ns: int
    producer_wait_ns: int


@dataclass(frozen=True, slots=True)
class ReplayClockSnapshot:
    """Exact process-local clock state used to compensate failed controls."""

    speed: float
    generation: int
    started: bool
    paused: bool
    source_origin_ns: int
    source_anchor_ns: int
    last_source_timestamp_ns: int
    wall_anchor_ns: int
    paused_at_ns: int | None
    awaiting_first_timestamp: bool


class ReplayClock:
    """Map source time to a generation-relative replay timeline.

    Playback speed affects scheduling delay, not the replay timestamp itself.
    This preserves source-time interpretation when speed changes. A seek starts a
    new generation, allowing source time to move backwards without making time
    move backwards inside one generation.
    """

    def __init__(
        self,
        *,
        speed: float = 1.0,
        minimum_speed: float = 0.05,
        maximum_speed: float = 32.0,
        deterministic_no_wait: bool = False,
        monotonic_clock: Callable[[], int] = monotonic_ns,
        sleeper: Callable[[float], None] = sleep,
    ) -> None:
        if not math.isfinite(minimum_speed) or minimum_speed <= 0.0:
            raise ValueError("minimum_speed must be finite and positive")
        if not math.isfinite(maximum_speed) or maximum_speed < minimum_speed:
            raise ValueError("maximum_speed must be finite and no smaller than minimum_speed")
        self._minimum_speed = minimum_speed
        self._maximum_speed = maximum_speed
        self._speed = self._validated_speed(speed)
        self._deterministic_no_wait = deterministic_no_wait
        self._monotonic_clock = monotonic_clock
        self._sleeper = sleeper
        self._generation = 0
        self._started = False
        self._paused = False
        self._source_origin_ns = 0
        self._source_anchor_ns = 0
        self._last_source_timestamp_ns = 0
        self._wall_anchor_ns = 0
        self._paused_at_ns: int | None = None
        self._awaiting_first_timestamp = False

    @property
    def speed(self) -> float:
        return self._speed

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def started(self) -> bool:
        return self._started

    def start(self, source_timestamp_ns: int = 0) -> int:
        """Start a new replay generation anchored at a source timestamp."""

        if source_timestamp_ns < 0:
            raise ReplayClockError("start", "source timestamp must be non-negative")
        self._generation += 1
        self._started = True
        self._paused = False
        self._source_origin_ns = source_timestamp_ns
        self._source_anchor_ns = source_timestamp_ns
        self._last_source_timestamp_ns = source_timestamp_ns
        self._wall_anchor_ns = 0 if self._deterministic_no_wait else self._monotonic_clock()
        self._paused_at_ns = None
        self._awaiting_first_timestamp = False
        return self._generation

    def seek(self, source_timestamp_ns: int | None = None) -> int:
        """Begin a generation, optionally anchoring on its first decoded timestamp."""

        generation = self.start(0 if source_timestamp_ns is None else source_timestamp_ns)
        self._awaiting_first_timestamp = source_timestamp_ns is None
        return generation

    def restore(
        self,
        *,
        generation: int,
        source_origin_ns: int,
        last_source_timestamp_ns: int,
        paused: bool,
        awaiting_first_timestamp: bool = False,
    ) -> None:
        """Restore a persisted generation without inventing another seek.

        Scheduling restarts from the latest persisted source time, while replay
        timestamps retain the original generation anchor.
        """

        if generation < 1:
            raise ReplayClockError("restore", "generation must be positive")
        if source_origin_ns < 0 or last_source_timestamp_ns < source_origin_ns:
            raise ReplayClockError(
                "restore",
                "source timestamps must be non-negative and ordered",
            )
        now_ns = 0 if self._deterministic_no_wait else self._monotonic_clock()
        self._generation = generation
        self._started = True
        self._paused = paused
        self._source_origin_ns = source_origin_ns
        self._source_anchor_ns = last_source_timestamp_ns
        self._last_source_timestamp_ns = last_source_timestamp_ns
        self._wall_anchor_ns = now_ns
        self._paused_at_ns = now_ns if paused else None
        self._awaiting_first_timestamp = awaiting_first_timestamp

    def snapshot(self) -> ReplayClockSnapshot:
        return ReplayClockSnapshot(
            speed=self._speed,
            generation=self._generation,
            started=self._started,
            paused=self._paused,
            source_origin_ns=self._source_origin_ns,
            source_anchor_ns=self._source_anchor_ns,
            last_source_timestamp_ns=self._last_source_timestamp_ns,
            wall_anchor_ns=self._wall_anchor_ns,
            paused_at_ns=self._paused_at_ns,
            awaiting_first_timestamp=self._awaiting_first_timestamp,
        )

    def restore_snapshot(self, snapshot: ReplayClockSnapshot) -> None:
        self._speed = snapshot.speed
        self._generation = snapshot.generation
        self._started = snapshot.started
        self._paused = snapshot.paused
        self._source_origin_ns = snapshot.source_origin_ns
        self._source_anchor_ns = snapshot.source_anchor_ns
        self._last_source_timestamp_ns = snapshot.last_source_timestamp_ns
        self._wall_anchor_ns = snapshot.wall_anchor_ns
        self._paused_at_ns = snapshot.paused_at_ns
        self._awaiting_first_timestamp = snapshot.awaiting_first_timestamp

    def tick(self, source_timestamp_ns: int) -> ReplayTick:
        """Schedule one non-regressing source timestamp and return replay time."""

        if not self._started:
            raise ReplayClockError("tick", "clock has not been started")
        if self._paused:
            raise ReplayClockError("tick", "clock is paused")
        if self._awaiting_first_timestamp:
            now_ns = 0 if self._deterministic_no_wait else self._monotonic_clock()
            self._source_origin_ns = source_timestamp_ns
            self._source_anchor_ns = source_timestamp_ns
            self._last_source_timestamp_ns = source_timestamp_ns
            self._wall_anchor_ns = now_ns
            self._awaiting_first_timestamp = False
            return ReplayTick(
                generation=self._generation,
                source_timestamp_ns=source_timestamp_ns,
                replay_timestamp_ns=0,
                producer_wait_ns=0,
            )
        if source_timestamp_ns < self._last_source_timestamp_ns:
            raise ReplayClockError(
                "tick",
                "source timestamp moved backwards within the replay generation",
            )

        wait_ns = 0
        if not self._deterministic_no_wait:
            scaled_elapsed_ns = round((source_timestamp_ns - self._source_anchor_ns) / self._speed)
            target_ns = self._wall_anchor_ns + scaled_elapsed_ns
            now_ns = self._monotonic_clock()
            wait_ns = max(0, target_ns - now_ns)
            if wait_ns:
                self._sleeper(wait_ns / 1_000_000_000)

        self._last_source_timestamp_ns = source_timestamp_ns
        return ReplayTick(
            generation=self._generation,
            source_timestamp_ns=source_timestamp_ns,
            replay_timestamp_ns=source_timestamp_ns - self._source_origin_ns,
            producer_wait_ns=wait_ns,
        )

    def pause(self) -> None:
        if not self._started:
            raise ReplayClockError("pause", "clock has not been started")
        if self._paused:
            raise ReplayClockError("pause", "clock is already paused")
        self._paused = True
        self._paused_at_ns = 0 if self._deterministic_no_wait else self._monotonic_clock()

    def resume(self) -> None:
        if not self._started:
            raise ReplayClockError("resume", "clock has not been started")
        if not self._paused or self._paused_at_ns is None:
            raise ReplayClockError("resume", "clock is not paused")
        if not self._deterministic_no_wait:
            self._wall_anchor_ns += self._monotonic_clock() - self._paused_at_ns
        self._paused = False
        self._paused_at_ns = None

    def set_speed(self, speed: float) -> None:
        validated = self._validated_speed(speed)
        if self._started and not self._deterministic_no_wait:
            self._wall_anchor_ns = (
                self._paused_at_ns
                if self._paused and self._paused_at_ns is not None
                else self._monotonic_clock()
            )
            self._source_anchor_ns = self._last_source_timestamp_ns
        self._speed = validated

    def stop(self) -> None:
        self._started = False
        self._paused = False
        self._paused_at_ns = None
        self._awaiting_first_timestamp = False

    def _validated_speed(self, speed: float) -> float:
        if not math.isfinite(speed) or speed < self._minimum_speed or speed > self._maximum_speed:
            raise ReplayClockError(
                "set_speed",
                "speed must be finite and within the configured range",
            )
        return speed
