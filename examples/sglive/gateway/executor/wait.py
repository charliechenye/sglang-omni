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
    run_saved_wait_s: float = 0.0
    remaining_steps: int = 0

    def action_succeeded(self) -> None:
        self.action_pending = True

    def decision(
        self, surface: Hashable, sample: ScreenSample, *, remaining_steps: int
    ) -> None:
        self.remaining_steps = remaining_steps
        self._observe(surface, sample, final=True)

    @property
    def run_debt_limit_s(self) -> float:
        repayment_capacity_s = (
            max(0, self.remaining_steps - 2) * MAX_WAIT_COMPENSATION_S / 2
        )
        return MAX_SAVED_WAIT_S + min(MAX_SAVED_WAIT_S, repayment_capacity_s)

    def _observe(self, surface: Hashable, sample: ScreenSample, *, final: bool) -> None:
        progressed = surface != self.surface or (
            self.action_pending
            and self.baseline is not None
            and (not final or self.pressure or self.saved_wait_s)
            and changed(self.baseline, sample)
        )
        if progressed:
            self.pressure = 0
            self.saved_wait_s = 0.0
        if progressed or final:
            self.action_pending = False
        self.surface, self.baseline = surface, sample

    async def wait(
        self, capture: CaptureSample, *, post_action_surface: Hashable | None = None
    ) -> ScreenSample | None:
        baseline = self.baseline
        assert baseline is not None
        entered = monotonic()
        ordinary_deadline = entered + WAIT_TIMEOUT_S
        run_limit_s = self.run_debt_limit_s
        repayment_due_s = max(0.0, self.run_saved_wait_s - run_limit_s)
        deadline = ordinary_deadline + min(
            max(self.saved_wait_s, repayment_due_s), MAX_WAIT_COMPENSATION_S
        )
        can_probe = True
        if post_action_surface is not None:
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
                deadline = ordinary_deadline + min(
                    max(self.saved_wait_s, repayment_due_s), MAX_WAIT_COMPENSATION_S
                )
        else:
            pass
        budget_delay_s = max(0.0, WAIT_TIMEOUT_S + self.run_saved_wait_s - run_limit_s)
        first_delay_s = max(WAIT_FIRST_WAKE_S * 2**self.pressure, budget_delay_s)
        next_poll = (
            entered + first_delay_s
            if can_probe and self.pressure < MAX_WAIT_PRESSURE
            else deadline
        )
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
        delta_s = WAIT_TIMEOUT_S - (monotonic() - entered)
        self.saved_wait_s = max(0.0, self.saved_wait_s + delta_s)
        self.run_saved_wait_s = max(0.0, self.run_saved_wait_s + delta_s)
        return released
