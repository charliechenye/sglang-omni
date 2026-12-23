"""On-demand observation ordering, deadlines and change evidence."""

import asyncio
import time
from dataclasses import replace

from gateway.observation import (
    THUMBNAIL_SIZE,
    AmbientChanges,
    Observation,
    ObservationWindow,
    SemanticSample,
    VisualSample,
    WaitOutcome,
    ambient_changes,
    changed_tiles,
    visual_changed,
)
from PIL import Image, ImageDraw


class FakeSource:
    def __init__(self) -> None:
        self.surface = "page"
        self.wake = asyncio.Event()
        self.semantic = None
        self.visual = None
        self.reads = 0
        self.visual_reads = 0
        self.wake_on_read = False
        self.fresh = False
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.release.set()

    def current_surface(self):
        return self.surface

    async def sample_semantic(self):
        self.reads += 1
        sample = self.semantic
        fresh = self.fresh
        self.started.set()
        await self.release.wait()
        if self.wake_on_read:
            self.wake.set()
        return (
            replace(sample, started_at=time.monotonic()) if fresh and sample else sample
        )

    async def sample_visual(self, deadline):
        self.visual_reads += 1
        return (
            replace(self.visual, started_at=time.monotonic())
            if self.fresh and self.visual
            else self.visual
        )


def test_modality_order_and_scope() -> None:
    async def run():
        source = FakeSource()
        window = ObservationWindow(source)
        now = time.monotonic() - 3
        semantic = SemanticSample("page", now, (1,), (), "old")
        visual = VisualSample.from_image("page", now, Image.new("RGB", THUMBNAIL_SIZE))
        anchor = Observation("page", semantic, visual)
        window.publish(replace(semantic, started_at=now + 2, text="new"))
        window.publish(semantic)
        window.publish(visual)
        window.publish(replace(visual, surface="other", started_at=now + 3))
        window.publish(None)
        assert window.latest.semantic.text == "new"
        assert window.latest.visual is visual
        source.semantic = replace(semantic, text="new", structure=(2,))
        source.visual = visual
        source.fresh = True
        assert (
            await window.wait_for_change(
                anchor,
                not_before=time.monotonic(),
                deadline=time.monotonic() + 0.16,
                completion_evidence=lambda observation: (
                    observation.visual is not None
                    and visual_changed(
                        anchor.visual.thumbnail, observation.visual.thumbnail
                    )
                ),
            )
        ).reason is None
        assert source.visual_reads >= 1
        source.semantic = None
        source.visual = VisualSample.from_image(
            "page", now, Image.new("RGB", THUMBNAIL_SIZE, "white")
        )
        assert (
            await window.wait_for_change(
                anchor,
                not_before=time.monotonic(),
                deadline=time.monotonic() + 0.5,
                purpose="wait",
            )
        ).reason == "visual"
        source.surface = "other"
        source.semantic = None
        source.visual = replace(visual, surface="other")
        assert (
            await window.wait_for_change(
                anchor,
                not_before=time.monotonic(),
                deadline=time.monotonic() + 0.12,
                purpose="wait",
            )
        ).reason == "surface"
        assert window.latest.surface == "other"
        source.visual = VisualSample.from_image(
            "other", now, Image.new("RGB", THUMBNAIL_SIZE, "white")
        )
        other_anchor = Observation("other", visual=replace(visual, surface="other"))
        assert (
            await window.wait_for_change(
                other_anchor,
                not_before=time.monotonic(),
                deadline=time.monotonic() + 0.5,
                purpose="wait",
            )
        ).reason == "visual"

    asyncio.run(run())


def test_wait_accepts_early_semantics_without_releasing_settle() -> None:
    async def run():
        source = FakeSource()
        source.fresh = True
        now = time.monotonic()
        semantic = SemanticSample("page", now - 1, (1,), ("old",), "old")
        anchor = Observation("page", semantic)
        source.semantic = replace(semantic, text="new")
        entered = time.monotonic()
        assert (
            await ObservationWindow(source).wait_for_change(
                anchor,
                not_before=entered,
                deadline=entered + 0.3,
                min_delay=0.06,
                purpose="wait",
            )
        ).reason == "text"
        assert time.monotonic() >= entered + 0.06
        black = Image.new("RGB", THUMBNAIL_SIZE, "black")
        white = Image.new("RGB", THUMBNAIL_SIZE, "white")
        anchor = replace(
            anchor, visual=VisualSample.from_image("page", entered - 1, black)
        )
        source.visual = VisualSample.from_image("page", entered, white)
        deadline = time.monotonic() + 0.16
        assert (
            await ObservationWindow(source).wait_for_change(
                anchor,
                not_before=time.monotonic(),
                deadline=deadline,
                completion_evidence=lambda observation: False,
            )
        ).reason is None
        assert time.monotonic() >= deadline
        source.semantic = None
        visual_anchor = replace(anchor, semantic=None)
        started = time.monotonic()
        deadline = started + 0.3
        outcome = await ObservationWindow(source).wait_for_change(
            visual_anchor,
            not_before=started,
            deadline=deadline,
            completion_evidence=lambda observation: (
                observation.semantic is None
                and observation.visual is not None
                and visual_changed(
                    visual_anchor.visual.thumbnail, observation.visual.thumbnail
                )
            ),
        )
        assert outcome.reason == "visual"
        assert time.monotonic() < deadline
        assert (
            await ObservationWindow(source).wait_for_change(
                anchor,
                not_before=time.monotonic(),
                deadline=time.monotonic() + 0.15,
            )
        ).reason is None

    asyncio.run(run())


def test_dispatch_fence_and_wake_during_read() -> None:
    async def run():
        source = FakeSource()
        window = ObservationWindow(source)
        now = time.monotonic()
        semantic = SemanticSample("page", now - 2, (1,), (), "old")
        visual = VisualSample.from_image(
            "page", now - 2, Image.new("RGB", THUMBNAIL_SIZE)
        )
        anchor = Observation("page", semantic, visual)
        source.semantic = replace(semantic, started_at=now - 1, text="too early")
        source.release.clear()
        waiting = asyncio.create_task(
            window.wait_for_change(
                anchor,
                not_before=now,
                deadline=now + 2,
                completion_evidence=lambda observation: (
                    observation.visual is not None
                    and visual_changed(visual.thumbnail, observation.visual.thumbnail)
                ),
            )
        )
        await asyncio.wait_for(source.started.wait(), 1)
        source.semantic = replace(semantic, started_at=time.monotonic(), text="fresh")
        source.fresh = True
        source.wake.set()
        source.release.set()
        async with asyncio.timeout(1):
            while source.reads < 2:
                await asyncio.sleep(0.01)
        assert not waiting.done()
        source.visual = VisualSample.from_image(
            "page", now, Image.new("RGB", THUMBNAIL_SIZE, "white")
        )
        assert (await asyncio.wait_for(waiting, 2)).reason == "visual"
        source.started.clear()
        source.release.clear()
        waiting = asyncio.create_task(
            ObservationWindow(source).wait_for_change(
                anchor,
                not_before=time.monotonic(),
                deadline=time.monotonic() + 4,
                completion_evidence=lambda observation: (
                    observation.visual is not None
                    and visual_changed(visual.thumbnail, observation.visual.thumbnail)
                ),
            )
        )
        await asyncio.wait_for(source.started.wait(), 1)
        waiting.cancel()
        assert isinstance(
            (await asyncio.gather(waiting, return_exceptions=True))[0],
            asyncio.CancelledError,
        )

    asyncio.run(run())


def test_deadline_floor_and_visual_threshold() -> None:
    async def run():
        source = FakeSource()
        source.fresh = True
        window = ObservationWindow(source)
        now = time.monotonic()
        semantic = SemanticSample("page", now - 3, (1,), ("value 1",), "clock 1")
        black = Image.new("RGB", THUMBNAIL_SIZE, "black")
        white_left = black.copy()
        ImageDraw.Draw(white_left).rectangle((0, 0, 30, 20), fill="white")
        red_left = black.copy()
        ImageDraw.Draw(red_left).rectangle((0, 0, 30, 20), fill="red")
        result = red_left.copy()
        ImageDraw.Draw(result).rectangle((60, 30, 90, 50), fill="white")
        decision = Observation(
            "page", semantic, VisualSample.from_image("page", now - 3, black)
        )
        before = Observation(
            "page",
            replace(semantic, started_at=now - 2, detail=("value 2",), text="clock 2"),
            VisualSample.from_image("page", now - 2, white_left),
        )
        ambient = ambient_changes(decision, before)
        assert ambient.text and ambient.detail
        assert ambient.visual_tiles == changed_tiles(
            decision.visual.thumbnail, before.visual.thumbnail
        )
        source.semantic = replace(
            semantic, started_at=now - 1, detail=("value 3",), text="clock 3"
        )
        source.visual = VisualSample.from_image("page", now - 1, red_left)
        assert changed_tiles(before.visual.thumbnail, source.visual.thumbnail)
        assert (
            await window.wait_for_change(
                before,
                not_before=time.monotonic(),
                deadline=time.monotonic() + 0.16,
                ambient=ambient,
                purpose="wait",
            )
        ).reason is None
        source.semantic = None
        assert (
            await ObservationWindow(source).wait_for_change(
                before,
                not_before=time.monotonic(),
                deadline=time.monotonic() + 0.5,
                purpose="wait",
            )
        ).reason == "visual"
        source.visual = VisualSample.from_image("page", now, result)
        assert (
            await ObservationWindow(source).wait_for_change(
                before,
                not_before=time.monotonic(),
                deadline=time.monotonic() + 0.5,
                ambient=ambient,
                purpose="wait",
            )
        ).reason == "visual"
        assert (
            ambient_changes(decision, replace(before, surface="other"))
            == AmbientChanges()
        )

        source.visual_reads = 0
        source.wake_on_read = True
        source.visual = VisualSample.from_image("page", now, black)
        anchor = Observation(
            "page", semantic, VisualSample.from_image("page", now, black)
        )
        start = time.monotonic()
        source.semantic = replace(semantic, text="new")
        assert (
            await ObservationWindow(source).wait_for_change(
                anchor,
                not_before=start,
                deadline=start + 0.08,
                min_delay=0.02,
                completion_evidence=lambda observation: False,
            )
        ).reason is None
        assert source.visual_reads == 1
        source.semantic = None
        source.visual = VisualSample.from_image("page", now, result)
        assert (
            await ObservationWindow(source).wait_for_change(
                anchor,
                not_before=time.monotonic(),
                deadline=time.monotonic() + 0.3,
                purpose="wait",
            )
        ).reason == "visual"

        source = FakeSource()
        source.fresh = True
        source.release.clear()
        start = time.monotonic()
        anchor = Observation(
            "page", visual=VisualSample.from_image("page", start - 1, black)
        )
        source.visual = VisualSample.from_image("page", start, result)
        deadline = start + 0.4
        assert (
            await ObservationWindow(source).wait_for_change(
                anchor,
                not_before=start,
                deadline=deadline,
                min_delay=0.05,
                purpose="wait",
            )
        ).reason == "visual"
        assert source.started.is_set()
        assert source.visual_reads == 1
        assert time.monotonic() < deadline

        source = FakeSource()
        source.visual = VisualSample.from_image("page", start - 0.1, result)
        assert (
            await ObservationWindow(source).wait_for_change(
                anchor,
                not_before=start,
                deadline=time.monotonic() + 0.15,
                purpose="wait",
            )
        ).reason is None
        assert source.visual_reads >= 1

    asyncio.run(run())
    original = Image.new("RGB", THUMBNAIL_SIZE, "black")
    slight = Image.new("RGB", THUMBNAIL_SIZE, (10, 10, 10))
    changed = original.copy()
    ImageDraw.Draw(changed).rectangle((0, 0, 30, 20), fill="white")
    assert not visual_changed(original, original)
    assert not visual_changed(original, slight)
    assert visual_changed(original, changed)


def test_later_semantic_changes_advance_coalesced_visual_capture() -> None:
    async def run():
        black = Image.new("RGB", THUMBNAIL_SIZE, "black")
        white = Image.new("RGB", THUMBNAIL_SIZE, "white")
        start = time.monotonic()
        semantic = SemanticSample("page", start - 1, (1,), (), "old")
        anchor = Observation(
            "page", semantic, VisualSample.from_image("page", start - 1, black)
        )

        class ChangingSource(FakeSource):
            def __init__(self):
                super().__init__()
                self.attempts = []
                self.fresh = self.wake_on_read = True
                self.semantic = replace(semantic, text="first")
                self.visual = VisualSample.from_image("page", start, black)

            async def sample_visual(self, deadline):
                self.attempts.append(time.monotonic())
                if len(self.attempts) == 1:
                    self.semantic = replace(semantic, text="second")
                    self.visual = VisualSample.from_image("page", start, white)
                    self.wake.set()
                    return VisualSample.from_image("page", time.monotonic(), black)
                return await super().sample_visual(deadline)

        source = ChangingSource()
        result = await ObservationWindow(source).wait_for_change(
            anchor,
            not_before=start,
            deadline=start + 0.3,
            min_delay=0.05,
            completion_evidence=lambda observation: (
                observation.semantic is not None
                and observation.semantic.text == "second"
                and observation.visual is not None
                and observation.visual.grayscale.getpixel((0, 0)) > 200
            ),
        )
        assert result.reason == "visual"
        assert len(source.attempts) == 2
        # Repeated wake signals must share the next capture, at the semantic interval.
        interval = source.attempts[1] - source.attempts[0]
        assert 0.045 <= interval < 0.095

    asyncio.run(run())


def test_wait_activity_coalesces_motion_and_admits_new_evidence() -> None:
    async def run():
        source = FakeSource()
        source.fresh = True
        window = ObservationWindow(source)

        def frame(left: str, right: str = "black") -> VisualSample:
            image = Image.new("RGB", THUMBNAIL_SIZE)
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 39, 39), fill=left)
            draw.rectangle((60, 20, 95, 59), fill=right)
            return VisualSample.from_image(source.surface, time.monotonic(), image)

        async def observe(anchor, *, duration=0.8, floor=0.12):
            entered = time.monotonic()
            outcome = await window.wait_for_change(
                anchor,
                not_before=entered,
                deadline=entered + duration,
                min_delay=floor,
                purpose="wait",
            )
            if outcome.visual is not None:
                assert entered <= outcome.visual.started_at < entered + duration
                assert time.monotonic() - outcome.visual.started_at < 0.1
            return outcome, time.monotonic() - entered

        anchor = Observation("page", visual=frame("black"))
        window.record_decision(anchor)
        source.visual = frame("white")
        outcome, first = await observe(anchor)
        assert outcome.reason == "visual"
        anchor = replace(anchor, visual=outcome.visual)
        window.record_decision(anchor)
        outcome, quiet = await observe(anchor, duration=0.22)
        assert outcome.reason is None and quiet >= 0.22
        source.visual = frame("black")
        outcome, second = await observe(anchor)
        assert outcome.reason == "visual"
        assert max(first, second) < 0.35
        anchor = replace(anchor, visual=outcome.visual)
        window.record_decision(anchor)

        source.visual = frame("white")
        probes = source.visual_reads
        outcome, elapsed = await observe(anchor, duration=0.82)
        assert outcome == WaitOutcome(None) and elapsed >= 0.82
        assert source.visual_reads - probes == 1
        anchor = replace(anchor, visual=window.latest.visual)
        window.record_decision(anchor)

        source.visual = frame("black", "white")
        outcome, elapsed = await observe(anchor)
        assert outcome.reason == "visual"
        assert 0.45 <= elapsed < 0.8
        assert outcome.visual.grayscale.getpixel((115, 65)) > 220
        anchor = Observation(
            "page",
            SemanticSample("page", time.monotonic(), (1,), (), "0"),
            outcome.visual,
        )
        window.record_decision(anchor)

        for tick in ("1", "2"):
            source.semantic = replace(anchor.semantic, text=tick)
            outcome, elapsed = await observe(anchor)
            assert outcome.reason == "text"
            assert elapsed >= (0.12 if tick == "1" else 0.24)
            anchor = replace(anchor, semantic=window.latest.semantic)
            window.record_decision(anchor)

        source.semantic = replace(anchor.semantic, text="3")
        probes = source.visual_reads
        outcome, elapsed = await observe(anchor, duration=0.6)
        assert outcome.reason == "text" and elapsed >= 0.48
        assert source.visual_reads == probes
        anchor = replace(anchor, semantic=window.latest.semantic)
        window.record_decision(anchor)
        source.semantic = replace(anchor.semantic, structure=(2,), text="4")
        outcome, elapsed = await observe(anchor)
        assert outcome == WaitOutcome("structure") and elapsed < 0.45

        source.surface = "other"
        source.visual = frame("white")
        outcome, elapsed = await observe(anchor)
        assert outcome == WaitOutcome("surface") and elapsed < 0.45

        source.semantic = None
        anchor = Observation("other", visual=frame("black"))
        window.record_decision(anchor)
        for color in ("white", "black"):
            source.visual = frame(color)
            outcome, _ = await observe(anchor)
            assert outcome.reason == "visual"
            anchor = replace(anchor, visual=outcome.visual)
            window.record_decision(anchor)

        window.record_decision(anchor, action_progress=True)
        source.visual = frame("white")
        outcome, elapsed = await observe(anchor, floor=0.30)
        assert outcome.reason == "visual"
        assert 0.30 <= elapsed < 0.48

    asyncio.run(run())
