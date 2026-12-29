"""Behavior of native capture leases and shared speculative observation scheduling."""

import asyncio
import io
import sys
import time
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from gateway.desktop.observation import NativeCapture
from gateway.executor.executor import Executor
from gateway.executor.prefill import FramePrefill
from gateway.executor.screen import ScreenSample, VisualSample, comparable_previous
from gateway.executor.tabs import Tabs
from PIL import Image

native_only = pytest.mark.skipif(
    sys.platform != "darwin", reason="PyObjC capture adapter"
)


@native_only
def test_stream_reuses_configuration_and_rejects_an_ended_lease(monkeypatch):
    from gateway.desktop import screen_stream as native

    stream = Mock()
    output = SimpleNamespace()

    class Output:
        @classmethod
        def alloc(cls):
            return cls()

        def init(self):
            return output

    class Stream:
        @classmethod
        def alloc(cls):
            return cls()

        def initWithFilter_configuration_delegate_(self, *args):
            return stream

    class Buffer:
        pass

    buffers = []
    materializations = []

    def start(done):
        output.latest = native.StreamFrame(time.monotonic(), Buffer())
        buffers.append(weakref.ref(output.latest.pixel_buffer))
        done(None)

    stream.addStreamOutput_type_sampleHandlerQueue_error_.return_value = True, None
    stream.startCaptureWithCompletionHandler_.side_effect = start
    stream.stopCaptureWithCompletionHandler_.side_effect = lambda done: done(None)
    monkeypatch.setattr(native, "ScreenOutput", Output)
    monkeypatch.setattr(native.SC, "SCStream", Stream)
    capture = native.ScreenStream()
    owned = object()

    def materialize(buffer):
        materializations.append(True)
        return owned

    capture.cgimage = materialize
    discoveries = []

    def discover(deadline):
        discoveries.append(deadline)
        return object(), object()

    generation = capture.generation
    deadline = time.monotonic() + 1
    timings = {}
    frame = capture.frame((1, 2, 3), discover, 0, deadline, generation, timings)[0]
    assert frame is owned and buffers[0]() is None
    assert timings["materialization_count"] == 1
    assert timings["stream_frame_hit"] == 1
    assert timings["stream_initializations"] == 1
    assert capture.frame((1, 2, 3), discover, 0, deadline, generation)[0] is owned
    assert len(materializations) == 1
    features = Mock(return_value=Image.new("RGB", (128, 80), "black"))
    capture.visual_features = features
    output.raw_callbacks = 1
    first = capture.wait_visual(generation, (1, 2, 3), -1, 0, deadline)
    output.raw_callbacks = 2
    output.latest_idle_at = first.acquired_at + 0.1
    idle = capture.wait_visual(generation, (1, 2, 3), first.sequence, 0, deadline)
    assert idle.acquired_at == first.acquired_at
    assert idle.event_at == output.latest_idle_at
    assert idle.pacing_thumbnail is first.pacing_thumbnail
    features.assert_called_once()
    assert len(materializations) == 1
    assert capture.wait_visual(generation, (9, 2, 3), -1, 0, deadline) is None
    waits = []
    real_wait = capture.condition.wait

    def wait(timeout):
        waits.append(timeout)
        return real_wait(timeout)

    monkeypatch.setattr(capture.condition, "wait", wait)
    fence = time.monotonic() + 1
    with pytest.raises(TimeoutError):
        capture.frame(
            (1, 2, 3), discover, fence, time.monotonic() + 0.005, generation, timings
        )
    assert waits and timings["stream_outcome"] == "miss_waited"
    count = len(waits)
    with pytest.raises(TimeoutError):
        capture.frame((1, 2, 3), discover, fence, deadline, generation, timings)
    assert len(waits) == count and timings["stream_outcome"] == "miss_skipped"
    output.latest = native.StreamFrame(fence, Buffer())
    assert (
        capture.frame((1, 2, 3), discover, fence, deadline, generation, timings)[0]
        is owned
    )
    assert timings["stream_outcome"] == "hit_immediate"
    with pytest.raises(TimeoutError):
        capture.frame(
            (1, 2, 3),
            discover,
            fence + 1,
            time.monotonic() + 0.005,
            generation,
            timings,
        )
    assert len(waits) > count and timings["stream_outcome"] == "miss_waited"
    expired = capture.invalidate()
    assert (
        capture.frame((1, 2, 3), discover, 0, deadline, capture.generation)[0] is owned
    )
    capture.close(expired)
    assert (
        capture.frame((1, 2, 3), discover, 0, deadline, capture.generation)[0] is owned
    )
    capture.close()
    with pytest.raises(TimeoutError):
        capture.frame((1, 2, 3), discover, 0, deadline, generation)
    assert len(discoveries) == 2


def test_cancelled_capture_cannot_publish():
    async def run():
        async def slow(*args, **kwargs):
            await asyncio.sleep(1)

        page = SimpleNamespace(
            screen_stream=SimpleNamespace(generation=0),
            action_generation=0,
            dispatching=False,
            check=lambda target: None,
            focus=lambda target: None,
            capture_sample=slow,
            capture_controls=slow,
        )
        capture = NativeCapture(page, object(), 1, lambda: True)
        assert await capture.capture(time.monotonic() + 0.01) is None
        assert capture.controls is None

    asyncio.run(run())


def test_focus_recapture_uses_a_new_frame_fence():
    async def run():
        def sample():
            image = ScreenSample(b"screen")
            image.acquired_at = time.monotonic()
            image.timestamp_kind = "screen_frame"
            return image

        page = SimpleNamespace(
            screen_stream=SimpleNamespace(generation=0),
            action_generation=0,
            dispatching=False,
            check=lambda target: None,
            focus=Mock(side_effect=[None, "second", "third"]),
            capture_sample=AsyncMock(side_effect=[sample(), sample()]),
            capture_controls=AsyncMock(side_effect=[["old"], ["new"]]),
        )
        capture = NativeCapture(page, object(), 1, lambda: True)
        deadline = time.monotonic() + 1
        assert await capture.capture(deadline) is not None
        assert capture.focus == "second"
        assert capture.controls == ["new"]
        calls = page.capture_sample.await_args_list
        assert len(calls) == 2
        assert calls[0].kwargs["not_before"] == 0
        assert calls[1].kwargs["not_before"] > 0
        assert calls[1].args[1] == deadline
        page.last_dispatch = 0
        assert capture.reuse_outcome(capture.target, 1) == "reused"
        assert capture.reuse_outcome(capture.target, 2) == "invalidated"
        page.action_generation += 1
        assert capture.reuse_outcome(capture.target, 1) == "invalidated"
        page.action_generation -= 1
        capture.published_at = time.monotonic() - 1
        assert capture.reuse_outcome(capture.target, 1) == "expired"
        page.screen_stream.generation += 1
        assert capture.reuse_outcome(capture.target, 1) == "invalidated"

    asyncio.run(run())


@pytest.mark.parametrize("capture_case", ["fast", "frame_changed", "slow"])
def test_native_settle_prepares_but_releases_only_at_probe(monkeypatch, capture_case):
    import gateway.executor.browser as browser
    from PIL import ImageDraw

    clock = SimpleNamespace(now=0.0)
    before = Image.new("RGB", (128, 80), "black")
    after = before.copy()
    draw = ImageDraw.Draw(after)
    for x in range(20, 70, 4):
        draw.rectangle((x, 20, x + 1, 55), fill="white")

    def sample(image, acquired):
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
        result = ScreenSample(buffer.getvalue())
        result.acquired_at = acquired
        result.timestamp_kind = "screen_frame"
        return result

    async def wait(tasks, timeout):
        await asyncio.sleep(0)
        done = {task for task in tasks if task.done()}
        if not done:
            clock.now += timeout
        return done, set(tasks) - done

    async def sleep(delay):
        clock.now += delay

    monkeypatch.setattr(browser, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(
        browser,
        "asyncio",
        SimpleNamespace(create_task=asyncio.create_task, wait=wait, sleep=sleep),
    )

    async def run():
        events = iter(
            [
                VisualSample(b"", 0.1, 0.1, 1, (0, 0, 0.1), after),
                VisualSample(b"", 0.1, 0.17, 2, (0, 0, 0.1), after),
            ]
        )

        async def visual_probe(*args):
            update = next(events, None)
            if update is None:
                await asyncio.Event().wait()
            clock.now = update.event_at
            return update

        captures = []
        prepared = sample(after, 0.1)
        latest = sample(after, 0.23)

        async def capture(deadline):
            captures.append((clock.now, deadline))
            if capture_case == "slow" and len(captures) == 1:
                if deadline <= 0.37:
                    clock.now = deadline
                    return None
                clock.now = 0.37
            return (
                latest
                if clock.now >= 0.25 and capture_case == "frame_changed"
                else prepared
            )

        def current_frame_id():
            return (
                0,
                0,
                0.23 if capture_case == "frame_changed" and clock.now >= 0.25 else 0.1,
            )

        source = SimpleNamespace(
            visual_probe=visual_probe,
            capture=capture,
            current_frame_id=current_frame_id,
            reusable=lambda *args: True,
            dispatch_completed_at=0,
            target=object(),
            permission=1,
            started_at=0.1,
            published_at=0.2,
        )
        agent = Executor(
            "http://localhost/v1", "test", Tabs([Mock()]), AsyncMock(), AsyncMock()
        )
        result = await agent.native_settle(
            source,
            sample(before, 0),
            None,
            0,
            0.4,
            "task",
            [],
            None,
            None,
            [],
            0,
            [],
        )
        assert 0.25 <= clock.now < 0.4
        assert captures[0][0] == pytest.approx(0.2)
        assert captures[0][1] == pytest.approx(0.4)
        assert len(captures) == (2 if capture_case == "frame_changed" else 1)
        assert result is (latest if capture_case == "frame_changed" else prepared)
        if capture_case == "slow":
            assert clock.now == pytest.approx(0.37)

    asyncio.run(run())


@native_only
def test_failed_native_dispatch_invalidates_an_accepted_observation():
    from gateway.desktop.macos import DesktopPage

    async def run():
        page = DesktopPage.__new__(DesktopPage)
        page.screen_stream = SimpleNamespace(generation=0)
        page.action_generation = 0
        page.dispatching = False
        page.last_dispatch = 0
        page.check = lambda target: None
        page._act = AsyncMock(side_effect=RuntimeError("partial input"))
        capture = NativeCapture(page, object(), 1, lambda: True)
        capture.controls = []
        capture.action_generation = 0
        capture.published_at = time.monotonic()
        assert capture.reusable(capture.target, 1)
        with pytest.raises(RuntimeError, match="partial input"):
            await page.act(capture.target, {"action": "click"})
        assert not capture.reusable(capture.target, 1)

    asyncio.run(run())


def test_native_preview_sends_and_only_exact_request_can_adopt(monkeypatch):
    async def run():
        requests = []

        def respond(request):
            requests.append(request.method)
            if request.method == "GET":
                return httpx.Response(
                    200,
                    json={
                        "loads": [
                            {
                                "num_running_reqs": 0,
                                "num_waiting_reqs": 0,
                                "num_total_tokens": 0,
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                text='data: {"choices":[{"delta":{"content":"done ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            events = AsyncMock()
            owner = FramePrefill("http://localhost/v1", client, events)
            owner.frames_at_s = (0, 0.001)
            owner.waits_for_still_page = True
            owner.busy = AsyncMock(return_value=False)
            agent = Executor(
                "http://localhost/v1", "test", Tabs([Mock()]), AsyncMock(), AsyncMock()
            )
            agent.prefill = owner
            buffer = io.BytesIO()
            Image.new("RGB", (128, 80), "black").save(buffer, "JPEG")
            shot = buffer.getvalue()
            previous = ScreenSample(shot + b" ")
            old_controls = [{"role": "button", "name": "Start"}]
            controls = [{"role": "button", "name": "Stop"}]
            agent.table = old_controls
            agent.tabs.describe_for_executor = AsyncMock(return_value="Browser")
            agent.offers = AsyncMock(return_value=("", "", ""))
            full = ScreenSample(shot)
            full.timestamp_kind = "screen_frame"
            capture = SimpleNamespace(
                target=object(),
                permission=1,
                controls=controls,
                capture=AsyncMock(return_value=full),
                visual_probe=AsyncMock(return_value=None),
                reusable=lambda *args: True,
            )
            history = ["click 10 10"]
            now = time.monotonic()
            await agent.native_settle(
                capture,
                previous,
                None,
                now,
                now + 1,
                "task",
                history,
                previous,
                None,
                [],
                0,
                [],
                old_controls,
                capture.target,
            )
            comparison, relisted = comparable_previous(
                previous, ScreenSample(shot), old_controls, controls, True
            )
            assert comparison is None and not relisted
            note = await agent.screen_note(
                ScreenSample(shot), comparison, history, None, [], 0
            )
            seen = history.copy()
            if seen and note:
                seen[-1] += f"   {note}"
            body = await agent.step_request("task", seen, shot, controls=controls)
            assert "NO EFFECT" not in str(body)
            assert agent.table is old_controls and history == ["click 10 10"]
            for _ in range(10):
                if "POST" in requests:
                    break
                await asyncio.sleep(0)
            assert "POST" in requests
            for _ in range(10):
                await asyncio.sleep(0)
            assert await owner.claim(body)
            assert owner.take(body) is not None
            await asyncio.sleep(0)
            states = [
                call.args[0]["state"]
                for call in events.await_args_list
                if call.args[0]["type"] == "draft_timing"
            ]
            assert states == ["scheduled", "sent", "first_text", "completed", "adopted"]
            owner.warm(body)
            for _ in range(10):
                await asyncio.sleep(0)
            different = {**body, "messages": [{"role": "user", "content": "different"}]}
            assert not await owner.claim(different)
            assert owner.take(different) is None
            owner.close()

    asyncio.run(run())


@native_only
def test_native_visual_comparison_does_not_encode(monkeypatch):
    from gateway.desktop.macos import NativeSample
    from gateway.executor.screen import VisualChange, classify_wait_change
    from PIL import Image

    first = NativeSample(None, 0, 70, "screen_frame")
    second = NativeSample(None, 0, 70, "screen_frame")
    first.image, second.image = object(), object()
    first.comparison_image = Image.new("RGB", (128, 80), "black")
    second.comparison_image = first.comparison_image.copy()
    assert classify_wait_change(first, second) is VisualChange.UNCHANGED
    assert "data" not in vars(first) and "data" not in vars(second)


def test_duplicate_partial_keeps_speculation():
    from gateway.session.listen_ahead import ListenAhead

    async def run():
        seam = ListenAhead(SimpleNamespace(samples={}))
        seam.partial_text = "open the page"
        owner = seam.native_prefill = Mock()
        await seam.partial(" Open the page ")
        owner.close.assert_not_called()

    asyncio.run(run())


def test_native_listen_policy_and_hosted_budget(monkeypatch):
    from gateway.executor.prefill import HostedDraft
    from gateway.session import gateway, listen_ahead

    policy = gateway.Gateway.__new__(gateway.Gateway)
    monkeypatch.setattr(gateway, "LISTEN_PREFILL", True)
    for mode, url, expected in (
        ("off", "http://localhost:8000/v1", False),
        ("auto", "http://localhost:8000/v1", True),
        ("auto", "http://192.168.1.10:8000/v1", False),
        ("on", "http://192.168.1.10:8000/v1", True),
        ("auto", "https://api.example.com/v1", False),
        ("on", "https://api.example.com/v1", True),
    ):
        monkeypatch.setattr(
            gateway,
            "settings",
            gateway.settings.model_copy(update={"listen_prefill": mode}),
        )
        monkeypatch.setattr(gateway, "VISION_URL", url)
        assert policy.listen_prefill_requested() is expected
    monkeypatch.setattr(listen_ahead, "MACOS", True)

    async def run():
        sent = asyncio.Queue()

        async def respond(request):
            await sent.put(request.method)
            await asyncio.Future()

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            gateway = SimpleNamespace(
                samples={}, task=None, executor=None, close_screen=Mock()
            )
            seam = listen_ahead.ListenAhead(gateway)
            monkeypatch.setattr(seam, "can_draft", lambda text: True)

            async def plan(text):
                owner = seam.native_prefill = HostedDraft(
                    "https://api.example.com/v1", client, AsyncMock()
                )
                owner.warm(
                    {"model": "test", "messages": [{"role": "user", "content": text}]},
                    origin="listen_ahead",
                )

            monkeypatch.setattr(seam, "plan_partials", plan)
            seam.start_utterance()
            seam.native_prefill = HostedDraft(
                "https://api.example.com/v1", client, AsyncMock()
            )
            seam.native_prefill.warm(
                {"model": "test", "messages": [{"role": "user", "content": "unsent"}]},
                origin="listen_ahead",
            )
            seam.reset()
            await seam.partial("first")
            assert await asyncio.wait_for(sent.get(), 1) == "POST"
            await seam.partial("stop")
            await seam.partial("corrected request")
            await asyncio.sleep(0)
            assert sent.empty()  # Stop/reset did not restore the budget.
            seam.start_utterance()
            await seam.partial("next utterance")
            assert await asyncio.wait_for(sent.get(), 1) == "POST"
            seam.reset(
                keep=listen_ahead.Draft(
                    "next utterance", native_prefill=seam.native_prefill
                )
            )
            await seam.partial("correction after handoff")
            await asyncio.sleep(0)
            assert sent.empty()
            seam.reset()

    asyncio.run(run())


@pytest.mark.parametrize("supported", [False, True])
def test_listen_prefill_requires_backend_capability(monkeypatch, supported):
    from gateway.session import gateway

    monkeypatch.setattr(gateway, "MACOS", True)
    monkeypatch.setattr(gateway, "STYLE", "line")
    monkeypatch.setattr(gateway, "VISION_URL", "http://192.168.1.10:8000/v1")
    monkeypatch.setattr(
        gateway,
        "settings",
        gateway.settings.model_copy(update={"listen_prefill": "on"}),
    )
    monkeypatch.setattr(
        gateway, "model_profile", lambda model: SimpleNamespace(anthropic_api=False)
    )
    discover = AsyncMock(return_value=supported)
    monkeypatch.setattr(gateway, "supports_listen_prefill", discover)

    async def run():
        session = gateway.Gateway()
        try:
            await session.discover_listen_prefill()
            assert session.listen_prefill is supported
            discover.assert_awaited_once()
        finally:
            await session.http.aclose()

    asyncio.run(run())


def test_unsupported_native_mode_starts_no_listen_work(monkeypatch):
    from gateway.session import gateway

    async def run():
        monkeypatch.setattr(gateway, "MACOS", True)
        monkeypatch.setattr(gateway, "LISTEN_PREFILL", True)
        monkeypatch.setattr(gateway, "LISTEN_AHEAD", True)
        for style, anthropic in (("tools", False), ("line", True)):
            monkeypatch.setattr(gateway, "STYLE", style)
            monkeypatch.setattr(
                gateway,
                "model_profile",
                lambda model: SimpleNamespace(anthropic_api=anthropic),
            )
            session = gateway.Gateway()
            try:
                assert not session.listen_prefill
                assert session.listen_ahead is None and session.partials is None
            finally:
                await session.http.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("post_action", [False, True])
@pytest.mark.parametrize("matches", [False, True])
def test_first_reply_is_independent_of_post_action(monkeypatch, post_action, matches):
    from gateway.executor import browser
    from gateway.executor.requests import line_body

    monkeypatch.setattr(browser, "DRAFT_STEPS", post_action)
    monkeypatch.setattr(browser, "MACOS", False)
    monkeypatch.setattr(browser, "DESKTOP", False)

    async def run():
        requests = []

        def respond(request):
            requests.append(request.method)
            if request.method == "GET":
                return httpx.Response(200, json={"loads": []})
            n = requests.count("POST")
            return httpx.Response(
                200,
                text=(
                    'data: {"choices":[{"delta":{"content":"reply '
                    + str(n)
                    + '"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
                ),
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            agent = Executor(
                "http://localhost/v1", "test", Tabs([Mock()]), AsyncMock(), AsyncMock()
            )
            agent.first_prefill = FramePrefill(agent.base_url, client, AsyncMock())
            agent.first_prefill.busy = AsyncMock(return_value=False)
            first = agent.first_prefill
            body = agent.request(line_body("test", "image", "first", "system"))
            first.warm(body, origin="listen_ahead")
            assert await first.claim(body)
            async with agent.prefilling(client):
                post = agent.prefill
                assert (post is not None) == post_action
                text = "first" if matches else "changed"
                reply = "".join(
                    [
                        part
                        async for part in agent.deltas(client, "image", text, "system")
                    ]
                )
                assert reply == ("reply 1" if matches else "reply 2")
                assert agent.prefill is post
                if post:
                    post.busy = AsyncMock(return_value=False)
                    second = agent.request(
                        line_body("test", "image", "second", "system")
                    )
                    post.warm(second)
                    assert await post.claim(second)
                before = requests.count("POST")
                reply = "".join(
                    [
                        part
                        async for part in agent.deltas(
                            client, "image", "second", "system"
                        )
                    ]
                )
                assert reply == "reply " + str(before if post else before + 1)

    asyncio.run(run())


@pytest.mark.parametrize("hosted", [False, True])
def test_timed_release_survives_without_visual_stability(monkeypatch, hosted):
    import gateway.executor.browser as browser

    monkeypatch.setattr(browser, "ANSWERED_AT_S", 0.04)

    async def run():
        from PIL import ImageDraw

        before = Image.new("RGB", (128, 80), "black")
        after = before.copy()
        draw = ImageDraw.Draw(after)
        for x in range(20, 70, 4):
            draw.rectangle((x, 20, x + 1, 55), fill="white")

        def sample(image):
            buffer = io.BytesIO()
            image.save(buffer, "PNG")
            result = ScreenSample(buffer.getvalue())
            result.timestamp_kind = "screen_frame"
            return result

        origin, preview, released = sample(before), sample(before), sample(after)
        capture = SimpleNamespace(
            visual_probe=AsyncMock(return_value=None),
            capture=AsyncMock(
                side_effect=[preview, preview, released] if hosted else [released]
            ),
            reusable=lambda *args: True,
            controls=[],
            target=object(),
            permission=1,
            started_at=0,
            published_at=0,
            dispatch_completed_at=0,
        )
        agent = Executor(
            "http://localhost/v1", "test", Tabs([Mock()]), AsyncMock(), AsyncMock()
        )
        agent.prefill = (
            SimpleNamespace(
                frames_at_s=(0.001, 0.01), waits_for_still_page=True, warm=Mock()
            )
            if hosted
            else None
        )
        agent.screen_note = AsyncMock(return_value="")
        agent.step_request = AsyncMock(return_value={})
        now = time.monotonic()
        result = await agent.native_settle(
            capture,
            origin,
            None,
            now,
            now + 0.15,
            "task",
            [],
            released,
            None,
            [],
            0,
            [],
        )
        assert result is released
        if hosted:
            agent.prefill.warm.assert_called_once()

    asyncio.run(run())


def test_slow_visual_probe_does_not_block_draft_timer(monkeypatch):
    import gateway.executor.browser as browser

    monkeypatch.setattr(browser, "ANSWERED_AT_S", 0.04)

    async def run():
        entered, finish = asyncio.Event(), asyncio.Event()
        active = peak = 0

        async def visual_probe(*args):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            entered.set()
            try:
                await finish.wait()
            finally:
                active -= 1

        image = Image.new("RGB", (128, 80), "black")
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
        sample = ScreenSample(buffer.getvalue())
        sample.timestamp_kind = "screen_frame"
        capture = SimpleNamespace(
            visual_probe=visual_probe,
            capture=AsyncMock(return_value=sample),
            reusable=lambda *args: True,
            controls=[],
            target=object(),
            permission=1,
        )
        agent = Executor(
            "http://localhost/v1", "test", Tabs([Mock()]), AsyncMock(), AsyncMock()
        )
        agent.prefill = SimpleNamespace(
            frames_at_s=(0.01,), waits_for_still_page=False, warm=Mock()
        )
        agent.screen_note = AsyncMock(return_value="")
        agent.step_request = AsyncMock(return_value={})
        now = time.monotonic()
        result = await agent.native_settle(
            capture,
            sample,
            None,
            now,
            now + 0.15,
            "task",
            [],
            None,
            None,
            [],
            0,
            [],
        )
        assert entered.is_set() and peak == 1
        agent.prefill.warm.assert_called_once()
        assert result is None

    asyncio.run(run())


def test_timed_probe_still_admits_draft_when_release_is_not_ready(monkeypatch):
    import gateway.executor.browser as browser

    monkeypatch.setattr(browser, "ANSWERED_AT_S", 0.01)

    async def run():
        buffer = io.BytesIO()
        Image.new("RGB", (128, 80), "black").save(buffer, "PNG")
        sample = ScreenSample(buffer.getvalue())
        sample.timestamp_kind = "screen_frame"
        capture = SimpleNamespace(
            visual_probe=AsyncMock(return_value=None),
            capture=AsyncMock(return_value=sample),
            reusable=lambda *args: True,
            controls=[],
            target=object(),
            permission=1,
        )
        agent = Executor(
            "http://localhost/v1", "test", Tabs([Mock()]), AsyncMock(), AsyncMock()
        )
        agent.prefill = SimpleNamespace(
            frames_at_s=(), waits_for_still_page=False, warm=Mock()
        )
        agent.screen_note = AsyncMock(return_value="")
        agent.step_request = AsyncMock(return_value={})
        now = time.monotonic()
        assert (
            await agent.native_settle(
                capture,
                sample,
                None,
                now,
                now + 0.09,
                "task",
                [],
                None,
                None,
                [],
                0,
                [],
            )
            is None
        )
        agent.prefill.warm.assert_called_once()
        capture.capture.assert_awaited_once()

    asyncio.run(run())


@pytest.mark.parametrize(
    "outcome",
    [
        "empty",
        "superseded",
        "task",
        "cancel",
        "new_owner",
        "new_generation",
        "front",
        "deferred",
    ],
)
def test_listen_capture_follows_utterance_ownership(monkeypatch, outcome):
    from gateway.session import speech
    from gateway.session.gateway import Gateway

    monkeypatch.setattr(speech, "MACOS", True)

    async def run():
        session = Gateway()
        session.broadcast = AsyncMock()
        session.front_inject = AsyncMock()
        stream = SimpleNamespace(generation=1)
        stopped = []
        finished = asyncio.Event()

        async def finish_stop(generation):
            stopped.append(generation)
            finished.set()

        def stop_capture(generation):
            assert stream.generation == generation
            stream.generation += 1
            return finish_stop(generation)

        page = Mock(screen_stream=stream, stop_capture=stop_capture)
        screen = Mock()
        if outcome != "front":
            session.screen = screen
            session.screen_capture_lease = (page, 1)
        final = asyncio.Event()
        final.set()
        entered, gate, handed_off, finish = (asyncio.Event() for _ in range(4))

        if outcome == "front":
            session.hooks = Mock(hears_user=True)
            session.start_connecting = Mock()

            def open_screen():
                session.screen = screen
                session.screen_capture_lease = (page, 1)

            async def prefill(_screen):
                await asyncio.Event().wait()

            session.open_screen = open_screen
            session.prefill_screen = prefill
            await session.on_mic(bytes([208, 7]) * 2048)
            prefill_task = session.screen_task
            assert session.screen_capture_lease is not None
            for _ in range(20):
                await session.on_mic(bytes(4096))
                if not session.speech:
                    break
            assert not session.speech
            await finished.wait()
            await asyncio.gather(prefill_task, return_exceptions=True)
            assert stopped == [1] and stream.generation == 2
            await session.http.aclose()
            return

        async def transcribe(audio):
            entered.set()
            await gate.wait()
            return (
                "task"
                if outcome in ("task", "cancel", "new_owner", "new_generation")
                else ""
            )

        session.transcribe = transcribe
        if outcome in ("task", "cancel", "new_owner", "new_generation"):
            executor = Mock(may_act=asyncio.Event())

            async def route(*args, **kwargs):
                await session.begin_task("task", 0, vision=True, executor=executor)
                handed_off.set()
                await finish.wait()
                if outcome == "task":
                    await page.stop_capture(1)

            session.route_utterance = route
        if outcome == "deferred":
            session.deferred_delegate = asyncio.create_task(asyncio.Event().wait())
        session.pending = asyncio.create_task(
            session.handle_utterance(b"audio", 0, final)
        )
        original = session.pending
        await entered.wait()
        if outcome == "superseded":
            session.screen_capture_lease = (page, 1)
            session.pending = asyncio.create_task(asyncio.Event().wait())
            original.cancel()
            await asyncio.gather(original, return_exceptions=True)
            assert not stopped and stream.generation == 1
            session.pending.cancel()
            await asyncio.gather(session.pending, return_exceptions=True)
        elif outcome in ("empty", "deferred"):
            gate.set()
            await original
            await finished.wait()
            assert stopped == [1] and stream.generation == 2
            if outcome == "deferred":
                session.deferred_delegate.cancel()
                await asyncio.gather(session.deferred_delegate, return_exceptions=True)
        else:
            gate.set()
            await handed_off.wait()
            assert not stopped and stream.generation == 1
            screen.close.assert_not_called()
            if outcome == "task":
                finish.set()
                await original
                await asyncio.sleep(0)
                assert stopped == [1] and stream.generation == 2
            else:
                if outcome == "new_owner":
                    session.screen_capture_lease = (page, 1)
                elif outcome == "new_generation":
                    await page.stop_capture(1)
                    stream.generation = 3
                original.cancel()
                await asyncio.gather(original, return_exceptions=True)
                await asyncio.sleep(0)
                if outcome == "cancel":
                    await finished.wait()
                    assert stopped == [1] and stream.generation == 2
                elif outcome == "new_owner":
                    assert not stopped and stream.generation == 1
                    session.release_listen_capture()
                    await finished.wait()
                    assert stopped == [1]
                else:
                    assert stopped == [1] and stream.generation == 3
        await session.http.aclose()

    asyncio.run(run())
