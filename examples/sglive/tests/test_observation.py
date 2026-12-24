"""Check adaptive WAIT pacing at the scheduler boundary."""

import asyncio
import io

import pytest
from gateway.executor import wait
from gateway.executor.screen import (
    ScreenSample,
    VisualChange,
    classify_wait_change,
    looks_same,
)
from PIL import Image, ImageDraw

CENTER_REGION = (0.44, 0.40, 0.56, 0.60)
TILE = (57, 33, 70, 46)


def jpeg_frame(image: Image.Image) -> ScreenSample:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG")
    return ScreenSample(buffer.getvalue())


def plain_frame(shade: int) -> ScreenSample:
    return jpeg_frame(Image.new("RGB", (128, 80), (shade,) * 3))


def box_frame(
    background: int, box: tuple[int, int, int, int], fill: tuple[int, int, int]
) -> ScreenSample:
    image = Image.new("RGB", (128, 80), (background,) * 3)
    ImageDraw.Draw(image).rectangle(box, fill=fill)
    return jpeg_frame(image)


@pytest.fixture
def virtual_clock(monkeypatch):
    timestamp = 0.0

    def now():
        return timestamp

    async def advance(seconds):
        nonlocal timestamp
        timestamp += seconds

    monkeypatch.setattr(wait, "monotonic", now)
    monkeypatch.setattr(wait, "sleep", advance)
    return now, advance


def test_wait_pacing_continuous_motion_then_quiet(virtual_clock):
    now, advance = virtual_clock
    captures = []
    black, white = plain_frame(0), plain_frame(255)

    async def run():
        pacing = wait.WaitPace()
        baseline, changed = black, white
        saved = 0.0

        async def capture(deadline):
            captures.append(now())
            assert now() < deadline
            return changed

        async def quiet_capture(deadline):
            return baseline

        for index, minimum in enumerate((0.12, 0.24, 0.48, 0.96)):
            await advance(4)
            pacing.decision("tab", baseline, remaining_steps=24)
            assert not pacing.progress_credit
            entered = now()
            assert await pacing.wait(capture) is changed
            assert now() - entered == pytest.approx(minimum)
            saved += 1.5 - minimum
            assert (
                pacing.saved_wait_s
                == pacing.episode_saved_wait_s
                == pytest.approx(saved)
            )
            baseline, changed = changed, baseline
            if index < 3:
                pacing.decision("tab", baseline, remaining_steps=24)
                entered = now()
                assert await pacing.wait(quiet_capture) is None
                payment = min(0.5, saved)
                assert now() - entered == pytest.approx(1.5 + payment)
                saved -= payment
                assert (
                    pacing.saved_wait_s
                    == pacing.episode_saved_wait_s
                    == pytest.approx(saved)
                )

        assert len(captures) == 4
        while saved > 0.00001:
            pacing.decision("tab", baseline, remaining_steps=24)
            entered = now()
            assert await pacing.wait(capture) is None
            payment = min(0.5, saved)
            assert now() - entered == pytest.approx(1.5 + payment)
            saved -= payment
            assert (
                pacing.saved_wait_s
                == pacing.episode_saved_wait_s
                == pytest.approx(saved)
            )
            baseline, changed = changed, baseline

        pacing.decision("tab", baseline, remaining_steps=24)
        entered = now()
        assert await pacing.wait(capture) is None
        assert now() - entered == pytest.approx(1.5)
        assert len(captures) == 4

        pacing.decision("other tab", baseline, remaining_steps=2)
        entered = now()
        assert await pacing.wait(capture) is changed
        assert now() - entered == pytest.approx(0.12)
        assert pacing.episode_saved_wait_s == 0 and not pacing.progress_credit

        pacing.decision("other tab", changed, remaining_steps=24)
        baseline, changed = changed, baseline
        assert await pacing.wait(capture) is changed
        saved, episode_saved = pacing.saved_wait_s, pacing.episode_saved_wait_s
        assert episode_saved > 0

        pacing.decision("other tab", black, remaining_steps=24)
        counter = box_frame(255, (2, 2, 6, 6), (150, 150, 150))
        assert classify_wait_change(white, counter) is VisualChange.WEAK
        for observed in (black, white, counter):
            pacing.action_succeeded(CENTER_REGION)
            await advance(4)
            pacing.decision("other tab", observed, remaining_steps=24)
            assert pacing.pressure == 2
            assert pacing.saved_wait_s == saved
            assert pacing.episode_saved_wait_s == episode_saved
            assert not pacing.progress_credit

        pacing.decision("original tab", baseline, remaining_steps=24)
        assert pacing.pressure == 0
        assert pacing.saved_wait_s == 0
        assert pacing.episode_saved_wait_s == 0 and pacing.progress_credit
        entered = now()
        assert await pacing.wait(quiet_capture) is None
        assert now() - entered == pytest.approx(1.5)
        assert pacing.episode_saved_wait_s == 0 and not pacing.progress_credit

        fresh_run = wait.WaitPace()
        assert fresh_run.saved_wait_s == fresh_run.episode_saved_wait_s == 0

    asyncio.run(run())


@pytest.mark.parametrize(
    ("mixed_reply", "immediate_progress"),
    [(True, True), (True, False), (False, False)],
    ids=["mixed-immediate", "mixed-delayed", "pure-delayed"],
)
def test_mixed_wait_uses_anchor_without_consuming_delayed_progress(
    virtual_clock, mixed_reply, immediate_progress
):
    now, advance = virtual_clock
    before = plain_frame(0)
    immediate = box_frame(0, TILE, (128, 128, 128))
    delayed = box_frame(0, TILE, (255, 255, 255))

    async def run():
        pacing = wait.WaitPace(pressure=wait.MAX_WAIT_PRESSURE, episode_saved_wait_s=4)
        pacing.decision("tab", before, remaining_steps=2)
        pacing.action_succeeded(CENTER_REGION)
        if not mixed_reply:
            pacing.decision("tab", before, remaining_steps=2)
        starts = []

        async def capture(deadline):
            starts.append(now())
            assert now() < deadline
            if mixed_reply and len(starts) == 1:
                await advance(0.15)
                return immediate if immediate_progress else before
            assert pacing.progress_credit is immediate_progress
            return delayed

        options = {"post_action_surface": "tab"} if mixed_reply else {}
        assert await pacing.wait(capture, **options) is delayed
        assert starts == pytest.approx([0, 0.15] if mixed_reply else [0.12])
        pacing.decision("tab", delayed, remaining_steps=24)
        assert pacing.pressure == 1
        assert pacing.episode_saved_wait_s == 0
        assert not pacing.progress_credit

    asyncio.run(run())


@pytest.mark.parametrize(
    ("update_s", "reply_s", "ready_s", "refresh_reply"),
    [
        (0.1, 1.6, 68, None),
        (2.5, 0.3, 40, None),
        (1, 0.3, 26.5, "mixed"),
        (1, 0.3, 19, "separate"),
        (1, 0.3, 26.5, "separate"),
        (1, 0.3, 26.5, "alternating"),
    ],
    ids=[
        "continuous-68s",
        "upload-40s",
        "mixed-refresh",
        "separate-refresh-19s",
        "separate-refresh-26.5s",
        "alternating-refresh",
    ],
)
@pytest.mark.parametrize("adaptive", [False, True], ids=["fixed", "adaptive"])
def test_long_wait_task_finishes_within_25_steps(
    virtual_clock, update_s, reply_s, ready_s, refresh_reply, adaptive
):
    now, advance = virtual_clock
    progress = [plain_frame(shade) for shade in (0, 64, 128, 192)]
    refreshed_progress = [plain_frame(shade) for shade in (32, 96, 160, 224)]
    actionable = plain_frame(255)
    refreshes = 0
    probe_times = []

    def current_frame():
        if now() >= ready_s:
            return actionable
        frames = refreshed_progress if refreshes % 2 else progress
        return frames[int(now() / update_s) % len(frames)]

    async def capture(deadline):
        probe_times.append(now())
        assert now() < deadline
        return current_frame()

    async def run():
        nonlocal refreshes
        pacing = wait.WaitPace()
        frame = current_frame()
        clicked = False
        awaiting_wait_reply = False
        fast_waits = credit_delayed_waits = 0
        for step in range(1, 26):
            ready = frame is actionable
            if adaptive:
                saved_before_decision = pacing.episode_saved_wait_s
                pacing.decision("tab", frame, remaining_steps=25 - step)
                assert pacing.episode_saved_wait_s == saved_before_decision
            await advance(reply_s)
            if clicked:
                if adaptive and refresh_reply:
                    assert fast_waits and credit_delayed_waits
                return step  # DONE consumes a model decision.
            if ready:
                clicked = True
                await advance(0.4)  # Normal post-click settle.
                frame = current_frame()
                continue
            mixed_reply = not awaiting_wait_reply and (
                refresh_reply == "mixed"
                or (refresh_reply == "alternating" and refreshes % 2 == 0)
            )
            if refresh_reply and not awaiting_wait_reply:
                refreshes += 1
                if adaptive:
                    pacing.action_succeeded(CENTER_REGION)
                if not mixed_reply:
                    await advance(0.4)
                    frame = current_frame()
                    awaiting_wait_reply = True
                    continue
            awaiting_wait_reply = False
            if adaptive:
                previous_debt_s, entered = pacing.episode_saved_wait_s, now()
                limit_s = pacing.episode_credit_limit_s
                probe_times.clear()
                options = {"post_action_surface": "tab"} if mixed_reply else {}
                released = await pacing.wait(capture, **options)
                elapsed = now() - entered
                assert (
                    pacing.episode_saved_wait_s <= max(previous_debt_s, limit_s) + 1e-9
                )
                assert pacing.episode_saved_wait_s == pytest.approx(
                    max(0, previous_debt_s + 1.5 - elapsed)
                )
                if released is not None:
                    assert pacing.episode_saved_wait_s <= limit_s + 1e-9
                if released is not None and elapsed < 1.5:
                    fast_waits += 1
                change_probes = probe_times[int(mixed_reply) :]
                if (
                    change_probes
                    and previous_debt_s + 1.5 - (change_probes[0] - entered)
                    > limit_s + 1e-9
                ):
                    assert released is None or elapsed > change_probes[0] - entered
                    credit_delayed_waits += 1
                frame = released or current_frame()
            else:
                await advance(1.5)
                frame = current_frame()
        pytest.fail(f"25 decisions exhausted at {now():.2f}s")

    assert asyncio.run(run()) <= 25


@pytest.mark.parametrize(
    ("episode_debt_s", "elapsed_s", "releases", "remaining_debt_s", "weak_first"),
    [
        (3.6, 1.1, True, 4.0, False),
        (4.0, 1.5, False, 4.0, False),
        (4.25, 1.75, False, 4.0, False),
        (5.0, 2.0, False, 4.5, False),
        (2.4, 0.32, True, 3.58, True),
    ],
)
def test_mixed_wait_probes_before_credit_allows_release(
    virtual_clock, episode_debt_s, elapsed_s, releases, remaining_debt_s, weak_first
):
    now, _ = virtual_clock
    before, anchor = plain_frame(0), plain_frame(75)
    updated = box_frame(75, TILE, (0, 128, 0))
    weak = box_frame(75, (2, 2, 6, 6), (180, 180, 180))
    assert looks_same(anchor, updated)
    assert classify_wait_change(anchor, updated) is VisualChange.STRONG
    assert classify_wait_change(anchor, weak) is VisualChange.WEAK

    async def run():
        pacing = wait.WaitPace()
        pacing.decision("tab", before, remaining_steps=24)
        pacing.episode_saved_wait_s = episode_debt_s
        pacing.action_succeeded()
        captures = []

        async def capture(deadline):
            assert now() < deadline
            if not captures:
                sample = anchor
            elif len(captures) == 1 and weak_first:
                sample = weak
            else:
                sample = ScreenSample(updated.data)
            captures.append((now(), sample))
            return sample

        released = await pacing.wait(capture, post_action_surface="tab")
        assert released is (captures[-1][1] if releases else None)
        assert now() == pytest.approx(elapsed_s)
        assert [started for started, _ in captures[:2]] == pytest.approx([0.0, 0.12])
        assert pacing.episode_saved_wait_s == pytest.approx(remaining_debt_s)

    asyncio.run(run())


@pytest.mark.parametrize("mixed_reply", [False, True], ids=["pure", "mixed"])
def test_ten_turn_interaction_keeps_fast_waits_at_the_same_position(
    virtual_clock, mixed_reply
):
    now, _ = virtual_clock
    ready = [box_frame(shade, TILE, (0, 128, 0)) for shade in (20, 24)]
    waiting = [box_frame(shade, TILE, (75, 75, 75)) for shade in (20, 24)]

    async def run():
        pacing = wait.WaitPace()
        frame = ready[0]
        pacing.decision("tab", ready[1], remaining_steps=21)

        async def first_ambient_change(deadline):
            assert now() < deadline
            return frame

        assert await pacing.wait(first_ambient_change) is frame
        assert pacing.episode_saved_wait_s > 0

        for turn in range(10):
            remaining_steps = 11 - turn if mixed_reply else 20 - 2 * turn
            pacing.decision("tab", frame, remaining_steps=remaining_steps)
            pacing.action_succeeded(CENTER_REGION)
            anchor = waiting[turn % 2]
            updated = ready[(turn + 1) % 2]
            if mixed_reply:
                samples = iter((anchor, updated))
                options = {"post_action_surface": "tab"}
            else:
                pacing.decision("tab", anchor, remaining_steps=remaining_steps - 1)
                samples = iter((updated,))
                options = {}
            entered = now()
            capture_times = []

            async def capture(deadline):
                assert now() < deadline
                capture_times.append(now() - entered)
                return next(samples)

            frame = await pacing.wait(capture, **options)
            assert frame is updated
            assert now() - entered == pytest.approx(0.12)
            assert capture_times == pytest.approx([0, 0.12] if mixed_reply else [0.12])
            assert pacing.episode_saved_wait_s == 0
            assert not pacing.progress_credit

        pacing.decision("tab", frame, remaining_steps=0)
        entered = now()

        async def ambient_change(deadline):
            return ready[1]

        await pacing.wait(ambient_change)
        assert now() - entered >= 1.5

    asyncio.run(run())
