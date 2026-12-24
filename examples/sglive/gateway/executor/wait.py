"""Adaptive pacing for an explicit WAIT, using only screenshots."""

from __future__ import annotations

from asyncio import sleep, timeout
from collections.abc import Hashable
from dataclasses import dataclass
from time import monotonic
from typing import Protocol

from gateway.executor.screen import ScreenSample, looks_same, small_change

WAIT_TIMEOUT_S = 1.5
WAIT_FIRST_WAKE_S = 0.12
WAIT_POLL_S = 0.2
MAX_WAIT_COMPENSATION_S = 0.5
MAX_WAIT_PRESSURE = 4
MAX_SAVED_WAIT_S = 4.0


def changed(before: ScreenSample, after: ScreenSample) -> bool:
    return before.data != after.data and (
        not looks_same(before, after) or bool(small_change(before, after))
    )


class CaptureSample(Protocol):
    async def __call__(self, deadline: float, /) -> ScreenSample | None: ...


@dataclass
class WaitPace:
    surface: Hashable | None = None
    baseline: ScreenSample | None = None
    pressure: int = 0
    saved_wait_s: float = 0.0
    action_pending: bool = False

    def action_succeeded(self) -> None:
        self.action_pending = True

    def decision(self, surface: Hashable, sample: ScreenSample) -> None:
        self._observe(surface, sample, final=True)

    def _observe(self, surface: Hashable, sample: ScreenSample, *, final: bool) -> None:
        progressed = surface != self.surface or (
            self.action_pending
            and self.baseline is not None
            and (not final or self.pressure)
            and changed(self.baseline, sample)
        )
        if progressed:
            self.pressure = 0
        else:
            pass
        if progressed or final:
            self.action_pending = False
        else:
            pass
        self.surface, self.baseline = surface, sample

    async def wait(
        self, capture: CaptureSample, *, post_action_surface: Hashable | None = None
    ) -> ScreenSample | None:
        baseline = self.baseline
        assert baseline is not None
        entered = monotonic()
        ordinary_deadline = entered + WAIT_TIMEOUT_S
        deadline = ordinary_deadline + min(self.saved_wait_s, MAX_WAIT_COMPENSATION_S)
        can_probe = self.saved_wait_s < MAX_SAVED_WAIT_S
        if post_action_surface is not None and can_probe:
            try:
                async with timeout(deadline - monotonic()):
                    anchor = await capture(deadline)
            except TimeoutError:
                anchor = None
            if anchor is None or monotonic() >= deadline:
                can_probe = False
            else:
                # The anchor absorbs immediate action effects before probing for changes.
                self._observe(post_action_surface, anchor, final=False)
                baseline = anchor
        else:
            pass
        first_delay = WAIT_FIRST_WAKE_S * 2**self.pressure
        # Reserve enough of the run budget for a release at the first probe.
        can_probe = (
            can_probe
            and self.pressure < MAX_WAIT_PRESSURE
            and self.saved_wait_s + max(0.0, WAIT_TIMEOUT_S - first_delay)
            <= MAX_SAVED_WAIT_S
        )
        next_poll = entered + first_delay if can_probe else deadline
        released = None
        while True:
            await sleep(max(0, min(next_poll, deadline) - monotonic()))
            remaining = deadline - monotonic()
            if remaining <= 0 or next_poll >= deadline:
                break
            try:
                async with timeout(remaining):
                    sample = await capture(deadline)
            except TimeoutError:
                break
            if sample is not None and changed(baseline, sample):
                now = monotonic()
                if now < deadline:
                    if now < ordinary_deadline:
                        self.pressure += 1
                    released = sample
                break
            next_poll = monotonic() + WAIT_POLL_S

        # Only time spent in WAIT repays the time saved by earlier visual releases.
        elapsed = monotonic() - entered
        self.saved_wait_s = max(0.0, self.saved_wait_s + WAIT_TIMEOUT_S - elapsed)
        return released
