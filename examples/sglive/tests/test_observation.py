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
            pacing.decision("tab", baseline, remaining_steps=24)
            entered = now()
            assert await pacing.wait(capture) is changed
            assert now() - entered == pytest.approx(minimum)
            saved += 1.5 - minimum
            assert (
                pacing.saved_wait_s == pacing.run_saved_wait_s == pytest.approx(saved)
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
                    == pacing.run_saved_wait_s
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
                pacing.saved_wait_s == pacing.run_saved_wait_s == pytest.approx(saved)
            )
            baseline, changed = changed, baseline

        pacing.decision("tab", baseline, remaining_steps=24)
        entered = now()
        assert await pacing.wait(capture) is None
        assert now() - entered == pytest.approx(1.5)
        assert len(captures) == 4

        pacing.decision("other tab", baseline, remaining_steps=24)
        entered = now()
        assert await pacing.wait(capture) is changed
        assert now() - entered == pytest.approx(0.12)

        pacing.decision("other tab", changed, remaining_steps=24)
        saved = pacing.saved_wait_s
        pacing.action_succeeded()
        await advance(4)
        pacing.decision("other tab", changed, remaining_steps=24)
        assert pacing.pressure == 1
        assert pacing.saved_wait_s == saved
        assert pacing.run_saved_wait_s == saved

        pacing.action_succeeded()
        pacing.decision("other tab", baseline, remaining_steps=24)
        assert pacing.pressure == 0
        assert pacing.saved_wait_s == 0
        assert pacing.run_saved_wait_s == saved
        assert await pacing.wait(capture) is changed

        saved, run_saved = pacing.saved_wait_s, pacing.run_saved_wait_s
        entered = now()
        assert await pacing.wait(quiet_capture) is None
        assert now() - entered == pytest.approx(2)
        assert pacing.saved_wait_s == pytest.approx(saved - 0.5)
        assert pacing.run_saved_wait_s == pytest.approx(run_saved - 0.5)

        run_saved = pacing.run_saved_wait_s
        pacing.decision("original tab", baseline, remaining_steps=24)
        assert pacing.pressure == 0
        assert pacing.saved_wait_s == 0
        assert pacing.run_saved_wait_s == run_saved
        entered = now()
        assert await pacing.wait(quiet_capture) is None
        assert now() - entered == pytest.approx(1.5)
        assert pacing.run_saved_wait_s == run_saved

        fresh_run = wait.WaitPace()
        assert fresh_run.saved_wait_s == fresh_run.run_saved_wait_s == 0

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
        pacing.decision("tab", delayed, remaining_steps=24)
        assert pacing.pressure == int(immediate_progress)

    asyncio.run(run())


@pytest.mark.parametrize(
    ("update_s", "reply_s", "ready_s", "refresh_reply"),
    [
        (0.1, 1.6, 68, None),
        (2.5, 0.3, 40, None),
        (1, 0.3, 26.5, "mixed"),
        (1, 0.3, 19, "separate"),
        (1, 0.3, 26.5, "alternating"),
    ],
    ids=[
        "continuous-68s",
        "upload-40s",
        "mixed-refresh",
        "separate-refresh",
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
                saved_before_decision = pacing.run_saved_wait_s
                pacing.decision("tab", frame, remaining_steps=25 - step)
                assert pacing.run_saved_wait_s == saved_before_decision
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
                    pacing.action_succeeded()
                if not mixed_reply:
                    await advance(0.4)
                    frame = current_frame()
                    awaiting_wait_reply = True
                    continue
            awaiting_wait_reply = False
            if adaptive:
                previous_run_debt, entered = pacing.run_saved_wait_s, now()
                run_limit_s = pacing.run_debt_limit_s
                probe_times.clear()
                options = {"post_action_surface": "tab"} if mixed_reply else {}
                released = await pacing.wait(capture, **options)
                elapsed = now() - entered
                assert (
                    pacing.run_saved_wait_s
                    <= max(previous_run_debt, run_limit_s) + 1e-9
                )
                assert pacing.run_saved_wait_s == pytest.approx(
                    max(0, previous_run_debt + 1.5 - elapsed)
                )
                if released is not None and elapsed < 1.5:
                    fast_waits += 1
                change_probes = probe_times[int(mixed_reply) :]
                first_probe_s = change_probes[0] - entered if change_probes else elapsed
                if (
                    previous_run_debt + 1.5 - 0.12 > run_limit_s + 1e-9
                    and first_probe_s > 0.12 + 1e-9
                ):
                    credit_delayed_waits += 1
                frame = released or current_frame()
            else:
                await advance(1.5)
                frame = current_frame()
        pytest.fail(f"25 decisions exhausted at {now():.2f}s")

    assert asyncio.run(run()) <= 25


@pytest.mark.parametrize(
    ("run_debt_s", "elapsed_s", "releases", "remaining_debt_s"),
    [
        (3.6, 1.1, True, 4.0),
        (4.0, 1.5, False, 4.0),
        (4.25, 1.75, False, 4.0),
        (5.0, 2.0, False, 4.5),
    ],
)
def test_mixed_wait_schedules_probes_using_remaining_credit(
    virtual_clock, run_debt_s, elapsed_s, releases, remaining_debt_s
):
    now, _ = virtual_clock
    before, anchor, updated = [plain_frame(shade) for shade in (0, 128, 255)]

    async def run():
        pacing = wait.WaitPace()
        pacing.decision("tab", before, remaining_steps=24)
        pacing.run_saved_wait_s = run_debt_s
        pacing.decision("tab", before, remaining_steps=2)
        pacing.saved_wait_s = 0.5
        pacing.action_succeeded()
        captures = []

        async def capture(deadline):
            assert now() < deadline
            captures.append(now())
            return anchor if len(captures) == 1 else updated

        released = await pacing.wait(capture, post_action_surface="tab")
        assert released is (updated if releases else None)
        assert now() == pytest.approx(elapsed_s)
        assert captures == pytest.approx([0.0, elapsed_s] if releases else [0.0])
        assert pacing.run_saved_wait_s == pytest.approx(remaining_debt_s)

    asyncio.run(run())


@pytest.mark.parametrize("mixed_reply", [False, True], ids=["pure", "mixed"])
def test_short_interaction_keeps_five_fast_waits(virtual_clock, mixed_reply):
    now, _ = virtual_clock
    black, gray, white = [plain_frame(shade) for shade in (0, 128, 255)]

    async def run():
        pacing = wait.WaitPace()
        frame = black
        for transition in range(5):
            remaining_steps = 24 - transition * (1 if mixed_reply else 2)
            pacing.decision("tab", frame, remaining_steps=remaining_steps)
            pacing.action_succeeded()
            updated = white if frame is black else black
            if mixed_reply:
                samples = iter((gray, updated))
                options = {"post_action_surface": "tab"}
            else:
                pacing.decision("tab", gray, remaining_steps=remaining_steps - 1)
                samples = iter((updated,))
                options = {}
            entered = now()

            async def capture(deadline):
                assert now() < deadline
                return next(samples)

            frame = await pacing.wait(capture, **options)
            assert frame is updated
            assert now() - entered == pytest.approx(0.12)
            assert pacing.run_saved_wait_s <= pacing.run_debt_limit_s

        assert pacing.run_saved_wait_s == pytest.approx(5 * (1.5 - 0.12))
        assert pacing.run_saved_wait_s > 4.0

    asyncio.run(run())
