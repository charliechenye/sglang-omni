"""Check adaptive WAIT pacing at the scheduler boundary."""

import asyncio
import io

import pytest
from gateway.executor import wait
from gateway.executor.screen import ScreenSample
from PIL import Image


def plain_frame(shade: int) -> ScreenSample:
    buffer = io.BytesIO()
    Image.new("RGB", (128, 80), (shade,) * 3).save(buffer, "JPEG")
    return ScreenSample(buffer.getvalue())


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
            pacing.decision("tab", baseline)
            entered = now()
            assert await pacing.wait(capture) is changed
            assert now() - entered == pytest.approx(minimum)
            saved += 1.5 - minimum
            baseline, changed = changed, baseline
            if index < 3:
                pacing.decision("tab", baseline)
                entered = now()
                assert await pacing.wait(quiet_capture) is None
                payment = min(0.5, saved)
                assert now() - entered == pytest.approx(1.5 + payment)
                saved -= payment

        assert len(captures) == 4
        while saved > 0.00001:
            pacing.decision("tab", baseline)
            entered = now()
            assert await pacing.wait(capture) is None
            payment = min(0.5, saved)
            assert now() - entered == pytest.approx(1.5 + payment)
            saved -= payment
            baseline, changed = changed, baseline

        pacing.decision("tab", baseline)
        entered = now()
        assert await pacing.wait(capture) is None
        assert now() - entered == pytest.approx(1.5)
        assert len(captures) == 4

        pacing.decision("other tab", baseline)
        entered = now()
        assert await pacing.wait(capture) is changed
        assert now() - entered == pytest.approx(0.12)

        pacing.decision("other tab", changed)
        saved = pacing.saved_wait_s
        pacing.action_succeeded()
        await advance(4)
        pacing.decision("other tab", changed)
        assert pacing.pressure == 1
        assert pacing.saved_wait_s == saved

        pacing.action_succeeded()
        pacing.decision("other tab", baseline)
        assert pacing.pressure == 0
        assert pacing.saved_wait_s == saved
        assert await pacing.wait(capture) is changed

        saved = pacing.saved_wait_s
        pacing.decision("original tab", baseline)
        assert pacing.pressure == 0
        assert pacing.saved_wait_s == saved
        assert await pacing.wait(quiet_capture) is None
        assert pacing.saved_wait_s == pytest.approx(saved - 0.5)
        assert wait.WaitPace().saved_wait_s == 0

    asyncio.run(run())


@pytest.mark.parametrize("immediate_progress", [False, True])
def test_mixed_wait_uses_anchor_without_consuming_delayed_progress(
    virtual_clock, immediate_progress
):
    now, advance = virtual_clock
    before, immediate, delayed = [plain_frame(shade) for shade in (0, 128, 255)]

    async def run():
        pacing = wait.WaitPace(pressure=1)
        pacing.surface, pacing.baseline = "tab", before
        pacing.action_succeeded()
        starts = []

        async def capture(deadline):
            starts.append(now())
            assert now() < deadline
            if len(starts) == 1:
                await advance(0.15)
                return immediate if immediate_progress else before
            return delayed

        assert await pacing.wait(capture, post_action_surface="tab") is delayed
        assert starts == pytest.approx([0, 0.15 if immediate_progress else 0.24])
        pacing.decision("tab", delayed)
        assert pacing.pressure == int(immediate_progress)

    asyncio.run(run())


@pytest.mark.parametrize(
    ("update_s", "reply_s", "ready_s", "refresh_reply"),
    [
        (0.1, 1.6, 68, None),
        (2.5, 0.3, 40, None),
        (1, 0.3, 26.5, "mixed"),
        (1, 0.3, 19, "separate"),
    ],
    ids=["continuous-68s", "upload-40s", "mixed-refresh", "separate-refresh"],
)
@pytest.mark.parametrize("adaptive", [False, True], ids=["fixed", "adaptive"])
def test_long_wait_task_finishes_within_25_steps(
    virtual_clock, update_s, reply_s, ready_s, refresh_reply, adaptive
):
    now, advance = virtual_clock
    progress = [plain_frame(shade) for shade in (0, 64, 128, 192)]
    refreshed_progress = [plain_frame(shade) for shade in (32, 96, 160, 224)]
    actionable = plain_frame(255)
    refreshes = captures = 0

    def current_frame():
        if now() >= ready_s:
            return actionable
        frames = refreshed_progress if refreshes % 2 else progress
        return frames[int(now() / update_s) % len(frames)]

    async def capture(deadline):
        nonlocal captures
        captures += 1
        assert now() < deadline
        return current_frame()

    async def run():
        nonlocal refreshes
        pacing = wait.WaitPace()
        frame = current_frame()
        clicked = False
        awaiting_wait_reply = False
        fast_waits = repayments_without_probes = 0
        for step in range(1, 26):
            ready = frame is actionable
            if adaptive:
                saved_before_decision = pacing.saved_wait_s
                pacing.decision("tab", frame)
                assert pacing.saved_wait_s == saved_before_decision
            await advance(reply_s)
            if clicked:
                if adaptive and refresh_reply:
                    assert fast_waits and repayments_without_probes
                return step  # DONE consumes a model decision.
            if ready:
                clicked = True
                await advance(0.4)  # Normal post-click settle.
                frame = current_frame()
                continue
            if refresh_reply and not awaiting_wait_reply:
                refreshes += 1
                if adaptive:
                    pacing.action_succeeded()
                if refresh_reply == "separate":
                    await advance(0.4)
                    frame = current_frame()
                    awaiting_wait_reply = True
                    continue
            awaiting_wait_reply = False
            if adaptive:
                saved, entered, captures_before = pacing.saved_wait_s, now(), captures
                options = (
                    {"post_action_surface": "tab"} if refresh_reply == "mixed" else {}
                )
                released = await pacing.wait(capture, **options)
                elapsed = now() - entered
                assert pacing.saved_wait_s <= wait.MAX_SAVED_WAIT_S + 1e-9
                assert pacing.saved_wait_s == pytest.approx(
                    max(0, saved + 1.5 - elapsed)
                )
                if released is not None and elapsed < 1.5:
                    fast_waits += 1
                if (
                    elapsed == pytest.approx(2)
                    and pacing.pressure < wait.MAX_WAIT_PRESSURE
                ):
                    # Mixed replies may take an anchor before the budget rules out probes.
                    expected_anchors = int(
                        refresh_reply == "mixed" and saved < wait.MAX_SAVED_WAIT_S
                    )
                    if captures - captures_before == expected_anchors:
                        repayments_without_probes += 1
                frame = released or current_frame()
            else:
                await advance(1.5)
                frame = current_frame()
        pytest.fail(f"25 decisions exhausted at {now():.2f}s")

    assert asyncio.run(run()) <= 25


def test_mixed_wait_at_savings_cap_skips_even_the_anchor(virtual_clock):
    now, _ = virtual_clock

    async def run():
        pacing = wait.WaitPace(saved_wait_s=4.0)
        pacing.decision("tab", plain_frame(0))
        pacing.action_succeeded()

        async def capture(deadline):
            pytest.fail("a mixed WAIT at the savings cap must not capture")

        assert await pacing.wait(capture, post_action_surface="tab") is None
        assert now() == pytest.approx(2)
        assert pacing.saved_wait_s == pytest.approx(3.5)
        assert pacing.action_pending

    asyncio.run(run())
