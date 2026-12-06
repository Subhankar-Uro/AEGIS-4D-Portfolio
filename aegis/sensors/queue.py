"""Strictly bounded, thread-safe M02 ingestion queue."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from queue import Empty
from threading import Condition
from time import monotonic_ns
from typing import Generic, TypeAlias, TypeVar

from aegis.common.config import IngestionOverflowPolicy
from aegis.sensors.errors import IngestionQueueClosedError, IngestionQueueFullError

T = TypeVar("T")


QueueOverflowPolicy: TypeAlias = IngestionOverflowPolicy


@dataclass(frozen=True, slots=True)
class QueuePutResult(Generic[T]):
    accepted: bool
    dropped: T | None
    depth: int


@dataclass(frozen=True, slots=True)
class IngestionQueueMetrics:
    capacity: int
    current_depth: int
    peak_depth: int
    packets_accepted: int
    packets_dropped: int
    producer_wait_ns: int
    closed: bool


class IngestionQueue(Generic[T]):
    """A bounded FIFO implementing all three required overflow policies."""

    def __init__(
        self,
        capacity: int,
        policy: QueueOverflowPolicy,
        *,
        initial_packets_accepted: int = 0,
        initial_packets_dropped: int = 0,
        initial_peak_depth: int = 0,
    ) -> None:
        if capacity < 1:
            raise ValueError("queue capacity must be positive")
        if initial_packets_accepted < 0 or initial_packets_dropped < 0:
            raise ValueError("initial queue packet counters must be non-negative")
        if initial_peak_depth < 0 or initial_peak_depth > capacity:
            raise ValueError("initial peak queue depth must be within capacity")
        self._capacity = capacity
        self._policy = policy
        self._items: deque[T] = deque()
        self._condition = Condition()
        self._closed = False
        self._peak_depth = initial_peak_depth
        self._accepted = initial_packets_accepted
        self._dropped = initial_packets_dropped
        self._producer_wait_ns = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def policy(self) -> QueueOverflowPolicy:
        return self._policy

    @property
    def depth(self) -> int:
        with self._condition:
            return len(self._items)

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    def put(self, item: T, *, timeout: float | None = None) -> QueuePutResult[T]:
        if timeout is not None and timeout < 0.0:
            raise ValueError("queue timeout must be non-negative")
        with self._condition:
            if self._closed:
                raise IngestionQueueClosedError()
            if len(self._items) >= self._capacity:
                if self._policy is QueueOverflowPolicy.DROP_NEWEST:
                    self._dropped += 1
                    return QueuePutResult(accepted=False, dropped=item, depth=len(self._items))
                if self._policy is QueueOverflowPolicy.DROP_OLDEST:
                    dropped = self._items.popleft()
                    self._dropped += 1
                    self._append(item)
                    self._condition.notify_all()
                    return QueuePutResult(accepted=True, dropped=dropped, depth=len(self._items))
                self._wait_for_capacity(timeout)
                if self._closed:
                    raise IngestionQueueClosedError()
            self._append(item)
            self._condition.notify_all()
            return QueuePutResult(accepted=True, dropped=None, depth=len(self._items))

    def _wait_for_capacity(self, timeout: float | None) -> None:
        started_ns = monotonic_ns()
        deadline_ns = None if timeout is None else started_ns + round(timeout * 1_000_000_000)
        try:
            while len(self._items) >= self._capacity and not self._closed:
                remaining = (
                    None
                    if deadline_ns is None
                    else max(0.0, (deadline_ns - monotonic_ns()) / 1_000_000_000)
                )
                if remaining == 0.0:
                    raise IngestionQueueFullError(self._capacity)
                self._condition.wait(remaining)
        finally:
            self._producer_wait_ns += monotonic_ns() - started_ns

    def _append(self, item: T) -> None:
        self._items.append(item)
        self._accepted += 1
        self._peak_depth = max(self._peak_depth, len(self._items))

    def get(self, *, timeout: float | None = None) -> T:
        if timeout is not None and timeout < 0.0:
            raise ValueError("queue timeout must be non-negative")
        with self._condition:
            deadline_ns = (
                None if timeout is None else monotonic_ns() + round(timeout * 1_000_000_000)
            )
            while not self._items:
                if self._closed:
                    raise IngestionQueueClosedError()
                remaining = (
                    None
                    if deadline_ns is None
                    else max(0.0, (deadline_ns - monotonic_ns()) / 1_000_000_000)
                )
                if remaining == 0.0:
                    raise Empty
                self._condition.wait(remaining)
            item = self._items.popleft()
            self._condition.notify_all()
            return item

    def close(self) -> None:
        """Reject new work while allowing already queued items to drain."""

        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def metrics(self) -> IngestionQueueMetrics:
        with self._condition:
            return IngestionQueueMetrics(
                capacity=self._capacity,
                current_depth=len(self._items),
                peak_depth=self._peak_depth,
                packets_accepted=self._accepted,
                packets_dropped=self._dropped,
                producer_wait_ns=self._producer_wait_ns,
                closed=self._closed,
            )
