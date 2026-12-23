"""Evidence and bounded, on-demand observation waits."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol

from PIL import Image, ImageChops, ImageStat

SEMANTIC_INTERVAL_SECONDS = 0.05
PERIODIC_INTERVAL_SECONDS = 0.10
VISUAL_INTERVAL_SECONDS = 0.10
BUSY_VISUAL_INTERVAL_SECONDS = 0.50
WAIT_ACTIVITY_EXPIRY_SECONDS = 3.0
SOFT_WAIT_INTERVAL_SECONDS = 0.12
THUMBNAIL_SIZE = (96, 60)
GRAYSCALE_SIZE = (128, 80)
TILE_SIZE = 10
TILE_DIFFERENCE = 20
ChangeReason = Literal["surface", "structure", "detail", "text", "visual"]


@dataclass(frozen=True)
class SemanticSample:
    surface: Hashable
    started_at: float
    structure: tuple | None
    detail: tuple | None
    text: str | None


@dataclass(frozen=True)
class VisualSample:
    surface: Hashable
    started_at: float
    thumbnail: Image.Image
    grayscale: Image.Image
    jpeg: bytes | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_image(
        cls,
        surface: Hashable,
        started_at: float,
        image: Image.Image,
        *,
        jpeg: bytes | None = None,
    ) -> VisualSample:
        return cls(
            surface,
            started_at,
            image.convert("RGB").resize(THUMBNAIL_SIZE, Image.Resampling.BOX),
            grayscale_thumbnail(image),
            jpeg,
        )


@dataclass(frozen=True)
class Observation:
    surface: Hashable
    semantic: SemanticSample | None = None
    visual: VisualSample | None = None


CompletionEvidence = Callable[[Observation], bool]


@dataclass(frozen=True)
class WaitOutcome:
    reason: ChangeReason | None
    visual: VisualSample | None = None


class ObservationSource(Protocol):
    wake: asyncio.Event

    def current_surface(self) -> Hashable: ...

    async def sample_semantic(self) -> SemanticSample | None: ...

    async def sample_visual(self, deadline: float) -> VisualSample | None: ...


@dataclass(frozen=True)
class AmbientChanges:
    text: bool = False
    detail: bool = False
    visual_tiles: frozenset[int] = frozenset()


def grayscale_thumbnail(image: Image.Image) -> Image.Image:
    return image.convert("L").resize(GRAYSCALE_SIZE)


def grayscale_same(before: Image.Image, after: Image.Image, limit: float = 0.5) -> bool:
    difference = ImageChops.difference(before, after)
    return ImageStat.Stat(difference).mean[0] < limit


def changed_tiles(before: Image.Image, after: Image.Image) -> frozenset[int]:
    difference = ImageChops.difference(before, after)
    tiles = set()
    index = 0
    for y in range(0, THUMBNAIL_SIZE[1], TILE_SIZE):
        for x in range(0, THUMBNAIL_SIZE[0], TILE_SIZE):
            tile = difference.crop(
                (
                    x,
                    y,
                    min(x + TILE_SIZE, THUMBNAIL_SIZE[0]),
                    min(y + TILE_SIZE, THUMBNAIL_SIZE[1]),
                )
            )
            if sum(ImageStat.Stat(tile).mean) / 3 >= TILE_DIFFERENCE:
                tiles.add(index)
            index += 1
    return frozenset(tiles)


def visual_changed(before: Image.Image, after: Image.Image) -> bool:
    return len(changed_tiles(before, after)) >= 2


def ambient_changes(decision: Observation, pre_action: Observation) -> AmbientChanges:
    if decision.surface != pre_action.surface:
        return AmbientChanges()
    before, after = decision.semantic, pre_action.semantic
    semantic_valid = (
        before is not None
        and after is not None
        and before.surface == decision.surface
        and after.surface == pre_action.surface
        and after.started_at > before.started_at
    )
    before_visual, after_visual = decision.visual, pre_action.visual
    visual_valid = (
        before_visual is not None
        and after_visual is not None
        and before_visual.surface == decision.surface
        and after_visual.surface == pre_action.surface
        and after_visual.started_at > before_visual.started_at
    )
    return AmbientChanges(
        text=bool(
            semantic_valid
            and before.text is not None
            and after.text is not None
            and before.text != after.text
        ),
        detail=bool(
            semantic_valid
            and before.detail is not None
            and after.detail is not None
            and before.detail != after.detail
        ),
        visual_tiles=(
            changed_tiles(before_visual.thumbnail, after_visual.thumbnail)
            if visual_valid
            else frozenset()
        ),
    )


@dataclass
class _WaitActivity:
    surface: Hashable
    last_tiles: frozenset[int] = frozenset()
    recurring_tiles: frozenset[int] = frozenset()
    last_motion_at: float = float("-inf")
    soft_streak: int = 0
    last_soft_at: float = float("-inf")

    @property
    def visual_interval(self) -> float:
        return (
            BUSY_VISUAL_INTERVAL_SECONDS
            if self.recurring_tiles or self.soft_streak >= 2
            else VISUAL_INTERVAL_SECONDS
        )

    def expire(self, now: float) -> None:
        if now - self.last_motion_at >= WAIT_ACTIVITY_EXPIRY_SECONDS:
            self.last_tiles = self.recurring_tiles = frozenset()
        if now - self.last_soft_at >= WAIT_ACTIVITY_EXPIRY_SECONDS:
            self.soft_streak = 0

    def record_motion(self, tiles: frozenset[int], started_at: float) -> None:
        intersection = tiles & self.last_tiles
        if self.recurring_tiles:
            intersection &= self.recurring_tiles
        self.recurring_tiles = (
            intersection
            if (
                len(intersection) >= 2
                and len(tiles - (self.recurring_tiles or self.last_tiles)) < 2
            )
            else frozenset()
        )
        self.last_tiles = tiles
        self.last_motion_at = started_at


def _significant_tiles(before: VisualSample, after: VisualSample) -> frozenset[int]:
    tiles = changed_tiles(before.thumbnail, after.thumbnail)
    return (
        tiles
        if len(tiles) >= 2 and not grayscale_same(before.grayscale, after.grayscale)
        else frozenset()
    )


class ObservationWindow:
    def __init__(self, source: ObservationSource) -> None:
        self.source = source
        self.latest: Observation | None = None
        self._wait_activity: _WaitActivity | None = None
        self._last_decision: Observation | None = None

    def record_decision(
        self, observation: Observation, *, action_progress: bool = False
    ) -> None:
        previous, self._last_decision = self._last_decision, observation
        activity = self._wait_activity
        if activity is None:
            return
        if action_progress or observation.surface != activity.surface:
            self._wait_activity = None
            return
        activity.expire(time.monotonic())
        if not (activity.last_tiles or activity.soft_streak):
            return
        if previous is None or previous.surface != observation.surface:
            return

        before, after = previous.semantic, observation.semantic
        if (
            before is not None
            and after is not None
            and before.surface == after.surface == observation.surface
            and before.started_at < after.started_at
            and before.structure is not None
            and after.structure is not None
            and before.structure != after.structure
        ):
            self._wait_activity = None
            return
        before_image, after_image = previous.visual, observation.visual
        if (
            before_image is not None
            and after_image is not None
            and before_image.surface == after_image.surface == observation.surface
            and before_image.started_at < after_image.started_at
            and len(
                _significant_tiles(before_image, after_image)
                - activity.last_tiles
                - activity.recurring_tiles
            )
            >= 2
        ):
            self._wait_activity = None

    def publish(self, sample: SemanticSample | VisualSample | None) -> None:
        surface = self.source.current_surface()
        if self.latest is None or self.latest.surface != surface:
            self.latest = Observation(surface)
        if sample is None or sample.surface != surface:
            return
        if isinstance(sample, SemanticSample):
            previous = self.latest.semantic
            if previous is None or sample.started_at >= previous.started_at:
                self.latest = replace(self.latest, semantic=sample)
        else:
            previous = self.latest.visual
            if previous is None or sample.started_at >= previous.started_at:
                self.latest = replace(self.latest, visual=sample)

    async def wait_for_change(
        self,
        anchor: Observation,
        *,
        not_before: float,
        deadline: float,
        min_delay: float = 0,
        ambient: AmbientChanges = AmbientChanges(),
        purpose: Literal["settle", "wait"] = "settle",
        completion_evidence: CompletionEvidence | None = None,
    ) -> WaitOutcome:
        if purpose == "settle" and completion_evidence is None:
            await asyncio.sleep(max(0, deadline - time.monotonic()))
            return WaitOutcome(None)
        earliest = min(deadline, not_before + min_delay)
        surface = anchor.surface
        semantic, visual = anchor.semantic, anchor.visual
        next_semantic = time.monotonic()
        last_semantic = next_semantic - SEMANTIC_INTERVAL_SECONDS
        activity = None
        soft_due = deadline
        if purpose == "wait":
            activity = self._wait_activity
            if activity is None or activity.surface != surface:
                self._wait_activity = activity = _WaitActivity(surface)
            activity.expire(next_semantic)
            soft_due = min(
                deadline,
                max(
                    earliest,
                    not_before
                    + min(1.5, SOFT_WAIT_INTERVAL_SECONDS * 2**activity.soft_streak),
                ),
            )
            if semantic is not None and semantic.surface != surface:
                semantic = None
            if visual is not None and visual.surface != surface:
                visual = None
        previous_visual = visual
        next_visual_floor = earliest - SEMANTIC_INTERVAL_SECONDS
        last_visual_attempt = max(
            not_before, visual.started_at if visual else not_before
        )
        next_visual = last_visual_attempt + VISUAL_INTERVAL_SECONDS
        last_visual_completed = last_visual_attempt
        processed_semantic = float("-inf")
        processed_visual = float("-inf")
        pending: ChangeReason | None = None
        soft_pending: ChangeReason | None = None
        pending_visual: VisualSample | None = None

        def consume_ready() -> WaitOutcome | None:
            nonlocal surface, ambient, semantic, visual
            nonlocal processed_semantic, processed_visual, next_visual, pending, pending_visual
            nonlocal activity, previous_visual, soft_pending
            current = self.source.current_surface()
            if current != surface:
                surface = current
                ambient = AmbientChanges()
                semantic = None
                processed_semantic = processed_visual = float("-inf")
                self.publish(None)
                if activity is not None:
                    self._wait_activity = activity = _WaitActivity(surface)
                    visual = previous_visual = pending_visual = None
                    soft_pending = None
                    pending = "surface"
            latest = self.latest
            if latest is None or latest.surface != surface:
                return None
            sample = latest.semantic
            if (
                sample is not None
                and sample.surface == surface
                and sample.started_at
                >= max(
                    not_before,
                    not_before if purpose == "wait" else earliest,
                    semantic.started_at if semantic else not_before,
                )
                and sample.started_at > processed_semantic
            ):
                processed_semantic = sample.started_at
                if semantic is not None:
                    structure_changed = (
                        semantic.structure is not None
                        and sample.structure is not None
                        and semantic.structure != sample.structure
                    )
                    detail_changed = (
                        not ambient.detail
                        and semantic.detail is not None
                        and sample.detail is not None
                        and semantic.detail != sample.detail
                    )
                    text_changed = (
                        not ambient.text
                        and semantic.text is not None
                        and sample.text is not None
                        and semantic.text != sample.text
                    )
                    if structure_changed or detail_changed or text_changed:
                        if activity is not None:
                            if structure_changed:
                                self._wait_activity = activity = _WaitActivity(surface)
                                pending_visual = None
                                soft_pending = None
                                if pending != "surface":
                                    pending = "structure"
                            else:
                                soft_pending = "detail" if detail_changed else "text"
                                activity.last_soft_at = sample.started_at
                        else:
                            next_visual = min(
                                next_visual,
                                max(
                                    earliest,
                                    last_visual_attempt + SEMANTIC_INTERVAL_SECONDS,
                                ),
                            )
                semantic = sample
            image = latest.visual
            if (
                image is not None
                and image.surface == surface
                and image.started_at
                >= max(
                    not_before,
                    not_before if purpose == "wait" else earliest,
                    visual.started_at if visual else not_before,
                )
                and image.started_at > processed_visual
            ):
                processed_visual = image.started_at
                if visual is None:
                    visual = image
                if activity is not None and pending not in ("surface", "structure"):
                    activity.expire(time.monotonic())
                    masked_tiles = activity.recurring_tiles | ambient.visual_tiles
                    decision_tiles = _significant_tiles(visual, image)
                    if (
                        previous_visual is not None
                        and previous_visual.started_at < image.started_at
                    ):
                        transition = (
                            decision_tiles
                            if previous_visual is visual
                            else _significant_tiles(previous_visual, image)
                        )
                        if transition:
                            activity.record_motion(transition, image.started_at)
                    previous_visual = image
                    pending_visual = (
                        image
                        if image.started_at >= next_visual_floor
                        and len(decision_tiles - masked_tiles) >= 2
                        else None
                    )
                if (
                    purpose == "settle"
                    and completion_evidence is not None
                    and surface == anchor.surface
                    and image.started_at < deadline
                ):
                    semantic_evidence = (
                        semantic
                        if (
                            semantic is not None
                            and semantic.surface == surface
                            and not_before <= semantic.started_at <= image.started_at
                        )
                        else None
                    )
                    candidate = Observation(surface, semantic_evidence, image)
                    if completion_evidence(candidate):
                        return WaitOutcome("visual", image)
                    else:
                        pass
                else:
                    pass
            now = time.monotonic()
            if activity is not None and now >= earliest and now < deadline:
                if pending is not None:
                    return WaitOutcome(pending)
                if pending_visual is not None:
                    activity.soft_streak = 0
                    return WaitOutcome("visual", pending_visual)
                if soft_pending is not None and now >= soft_due:
                    activity.soft_streak = min(activity.soft_streak + 1, 4)
                    return WaitOutcome(soft_pending)
            return None

        def deadline_outcome() -> WaitOutcome:
            if activity is not None and soft_pending is None:
                activity.soft_streak = 0
            return WaitOutcome(None)

        while True:
            now = time.monotonic()
            if now >= deadline:
                return deadline_outcome()
            reason = consume_ready()
            if reason is not None:
                return reason
            if activity is not None:
                activity.expire(now)
                next_visual = max(
                    last_visual_completed + activity.visual_interval, next_visual_floor
                )
            release_at = (
                earliest
                if pending is not None or pending_visual is not None
                else soft_due if soft_pending is not None else deadline
            )
            now = time.monotonic()
            if now >= next_visual and now < deadline:
                last_visual_attempt = now
                try:
                    async with asyncio.timeout_at(deadline):
                        self.publish(await self.source.sample_visual(deadline))
                except TimeoutError:
                    return deadline_outcome()
                last_visual_completed = time.monotonic()
                next_visual = last_visual_completed + VISUAL_INTERVAL_SECONDS
                continue
            if self.source.wake.is_set():
                next_semantic = min(
                    next_semantic, last_semantic + SEMANTIC_INTERVAL_SECONDS
                )
            if now >= next_semantic:
                self.source.wake.clear()
                last_semantic = now
                semantic_deadline = min(deadline, next_visual, release_at)
                try:
                    async with asyncio.timeout_at(semantic_deadline):
                        self.publish(await self.source.sample_semantic())
                except TimeoutError:
                    if time.monotonic() >= deadline:
                        return deadline_outcome()
                next_semantic = time.monotonic() + PERIODIC_INTERVAL_SECONDS
                if now < earliest:
                    next_semantic = min(next_semantic, earliest)
                continue
            delay = (
                min(next_semantic, next_visual, deadline, release_at) - time.monotonic()
            )
            if delay > 0:
                try:
                    if self.source.wake.is_set():
                        await asyncio.sleep(delay)
                    else:
                        await asyncio.wait_for(self.source.wake.wait(), delay)
                except TimeoutError:
                    pass
