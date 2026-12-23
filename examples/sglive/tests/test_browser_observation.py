"""P7 observation behavior through the production browser executor."""

import asyncio
import base64
import io
import time
from contextlib import asynccontextmanager
from dataclasses import replace

import httpx
import pytest
from gateway import executor
from gateway.browser_observation import DISCONNECT_JS, BrowserObservationSource
from gateway.executor import Executor, Tabs
from gateway.observation import ObservationWindow
from PIL import Image
from playwright.async_api import async_playwright


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    async def reject(*args, **kwargs):
        pytest.fail("Tests must not contact model services")

    monkeypatch.setattr(httpx.AsyncClient, "send", reject)
    monkeypatch.setattr(executor, "EVENT_DRIVEN", True)
    monkeypatch.setattr(executor, "LISTEN_AHEAD", False)
    monkeypatch.setattr(executor, "PREFILL", False)
    monkeypatch.setattr(executor, "DESKTOP", False)
    monkeypatch.setattr(executor, "STYLE", "line")


@asynccontextmanager
async def browser_page(content):
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()
        try:
            context = await browser.new_context(viewport=executor.VIEWPORT)
            page = await context.new_page()
            await page.set_content(content)
            yield page
        finally:
            await browser.close()


def runner_for(page):
    async def emit(event):
        pass

    async def confirm(action):
        return True

    runner = Executor("", "local", Tabs([page]), emit, confirm)
    runner.may_act.set()
    return runner


def image_from_request(image):
    return Image.open(io.BytesIO(base64.b64decode(image.split(",", 1)[1]))).convert(
        "RGB"
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_click_batch_only_cuts_for_changed_target(monkeypatch, enabled):
    monkeypatch.setattr(executor, "EVENT_DRIVEN", enabled)

    async def run():
        html = """<style>body{margin:0;display:flex}button{width:25vw;height:800px}</style>
        <script>window.clicks=[0,0,0,0];</script>""" + "".join(
            f"""<button onclick="window.clicks[{index}]++;this.textContent='Added'">Add</button>"""
            for index in range(4)
        )
        async with browser_page(html) as page:
            runner = runner_for(page)
            turns, captures = [], []
            capture = page.screenshot
            sampling_started, sampling_cancelled = asyncio.Event(), asyncio.Event()

            async def slow_sample(self):
                sampling_started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    sampling_cancelled.set()

            async def screenshot(**options):
                captures.append(True)
                return await capture(**options)

            async def unexpected(*args, **kwargs):
                pytest.fail("ordinary actions must neither subscribe nor observe WAIT")

            async def deltas(self, client, image, text):
                turns.append(len(captures))
                if len(turns) == 1:
                    yield "".join(
                        f"click {point} 500 Add\n" for point in (125, 375, 625, 875)
                    )
                else:
                    yield "done finished\n"

            monkeypatch.setattr(page, "screenshot", screenshot)
            monkeypatch.setattr(page, "expose_binding", unexpected)
            monkeypatch.setattr(
                BrowserObservationSource, "sample_semantic", slow_sample
            )
            monkeypatch.setattr(ObservationWindow, "wait_for_change", unexpected)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert (
                await asyncio.wait_for(runner.run("Add all four items"), 5)
                == "finished"
            )
            assert await page.evaluate("window.clicks") == [1, 1, 1, 1]
            assert [metric.action["action"] for metric in runner.metrics] == [
                "click"
            ] * 4
            assert turns == [1, 9]
            assert sampling_started.is_set() is enabled
            assert sampling_cancelled.is_set() is enabled

    asyncio.run(run())


@pytest.mark.parametrize(
    ("enabled", "mixed_reply"), [(False, False), (True, False), (True, True)]
)
def test_ambient_navigation_and_delayed_result(monkeypatch, enabled, mixed_reply):
    monkeypatch.setattr(executor, "EVENT_DRIVEN", enabled)

    async def run():
        html = """<body style="margin:0;background:black">
        <input type="checkbox" aria-label="Go" style="position:absolute;left:590px;top:380px;width:100px;height:40px"
        onclick="setTimeout(()=>{document.body.style.background='white';window.ready=true},250)">
        </body>"""
        async with browser_page(html) as page:
            runner = runner_for(page)
            decisions, legacy_waits = [], []
            legacy_wait = Executor.wait_still

            async def wait_still(self):
                legacy_waits.append(True)
                await legacy_wait(self)

            async def deltas(self, client, image, text):
                decisions.append(image_from_request(image).getpixel((20, 700))[0])
                if len(decisions) == 1:
                    yield "click 500 500 Go\n" + ("wait\n" if mixed_reply else "")
                else:
                    assert await page.evaluate("window.ready")
                    yield "done finished\n"

            monkeypatch.setattr(Executor, "deltas", deltas)
            monkeypatch.setattr(Executor, "wait_still", wait_still)
            assert await runner.run("Apply the change") == "finished"
            assert await page.locator("input").is_checked()
            assert len(legacy_waits) == int(mixed_reply)
            assert len(decisions) == 2 and decisions[0] < 30 and decisions[1] > 220

    asyncio.run(run())


@pytest.mark.parametrize(
    "mode", ["visual", "canvas", "clock", "pushState", "replaceState"]
)
def test_delayed_change_wakes_and_model_gets_fresh_jpeg(monkeypatch, mode):
    async def run():
        html = """<body style="margin:0;background:black;color:white"><span id="clock">0</span>
        <canvas width="1280" height="760" style="position:absolute;left:0;bottom:0"></canvas>
        </body>"""
        async with browser_page(html) as page:
            runner = runner_for(page)
            frames, outcomes = [], []
            wait = ObservationWindow.wait_for_change

            async def observe(self, anchor, **kwargs):
                outcome = await wait(self, anchor, **kwargs)
                outcomes.append(
                    (outcome.reason, time.monotonic() - kwargs["not_before"])
                )
                return outcome

            async def deltas(self, client, image, text):
                frames.append(image_from_request(image))
                if len(frames) == 1:
                    await page.evaluate(
                        """mode => setTimeout(() => {
                            if (mode === 'clock') document.querySelector('#clock').textContent = '1';
                            if (mode === 'pushState' || mode === 'replaceState')
                                history[mode]({}, '', '#ready');
                            if (mode === 'canvas') {
                                const ctx = document.querySelector('canvas').getContext('2d');
                                ctx.fillStyle = 'white';
                                ctx.fillRect(0, 0, 1280, 760);
                            } else if (mode !== 'clock') document.body.style.background = 'white';
                        }, 150)""",
                        mode,
                    )
                    yield "wait\n"
                else:
                    yield "done finished\n"

            monkeypatch.setattr(ObservationWindow, "wait_for_change", observe)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("Wait for the update") == "finished"
            assert len(outcomes) == 1
            reason, elapsed = outcomes[0]
            assert elapsed < 1.0
            assert reason == ("text" if mode == "clock" else "visual")
            if mode != "clock":
                assert frames[0].getpixel((20, 700))[0] < 30
                assert frames[1].getpixel((20, 700))[0] > 220

    asyncio.run(run())


def test_wait_pressure_survives_no_effect_click_and_resets_on_progress(monkeypatch):
    async def run():
        html = """<body style="margin:0;background:black;color:white">
        <span id="status">0</span>
        <button style="position:absolute;left:590px;top:380px;width:100px;height:40px"
        onclick="window.clicked=(window.clicked||0)+1">Go</button></body>"""
        async with browser_page(html) as page:
            runner = runner_for(page)
            waits, frames = [], []
            wait = ObservationWindow.wait_for_change
            replies = [
                "wait",
                "wait",
                "click 500 500 Go",
                "wait",
                "wait",
                "wait",
                "done finished",
            ]

            async def observe(self, anchor, **kwargs):
                outcome = await wait(self, anchor, **kwargs)
                waits.append((outcome.reason, time.monotonic() - kwargs["not_before"]))
                return outcome

            async def deltas(self, client, image, text):
                turn = len(frames)
                frames.append(image_from_request(image).getpixel((20, 700))[0])
                if turn in (0, 1, 3, 4, 5):
                    await page.locator("#status").evaluate(
                        "(e, n) => e.textContent=n", turn + 1
                    )
                if turn == 4:
                    await page.evaluate("document.body.style.background='white'")
                yield replies[turn] + "\n"

            monkeypatch.setattr(ObservationWindow, "wait_for_change", observe)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("request") == "finished"
            assert await page.evaluate("window.clicked") == 1
            assert [metric.action["action"] for metric in runner.metrics].count(
                "click"
            ) == 1
            assert [reason for reason, _ in waits] == [
                "text",
                "text",
                "text",
                "visual",
                "text",
            ]
            first, second, after_click, novel, post_progress = [
                elapsed for _, elapsed in waits
            ]
            assert first < second < after_click
            assert after_click >= 0.48
            assert novel < 0.96
            assert post_progress < second
            assert len(frames) == 7
            assert all(pixel < 30 for pixel in frames[:5])
            assert all(pixel > 220 for pixel in frames[5:])

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["semantic", "deadline", "capped", "disabled"])
def test_observed_wait_feedback_does_not_claim_it_is_your_move(monkeypatch, mode):
    monkeypatch.setattr(executor, "EVENT_DRIVEN", mode != "disabled")

    async def run():
        async with browser_page('<button aria-label="Before">Go</button>') as page:
            runner = runner_for(page)
            texts, images, reasons = [], [], []
            wait = ObservationWindow.wait_for_change

            async def observe(self, anchor, **kwargs):
                outcome = await wait(self, anchor, **kwargs)
                reasons.append(outcome.reason)
                return outcome

            async def deltas(self, client, image, text):
                texts.append(text)
                images.append(base64.b64decode(image.split(",", 1)[1]))
                turn = len(texts)
                if turn <= (5 if mode == "capped" else 1):
                    if mode in ("semantic", "capped"):
                        await page.locator("button").evaluate(
                            "(e, n)=>e.setAttribute('aria-label',String(n))", turn
                        )
                    if mode == "semantic":
                        yield "progress Waiting for the application\n"
                    yield "wait\n"
                else:
                    yield "done finished\n"

            monkeypatch.setattr(ObservationWindow, "wait_for_change", observe)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("request") == "finished"
            assert len(images) == (6 if mode == "capped" else 2)
            assert all(image == images[0] for image in images)
            expected = {
                "semantic": ["detail"],
                "deadline": [None],
                "capped": ["detail"] * 4 + [None],
                "disabled": [],
            }
            assert reasons == expected[mode]
            assert all(
                ("NOTHING HAPPENED: it is your move" in text) == (mode == "disabled")
                for text in texts[1:]
            )

    asyncio.run(run())


@pytest.mark.parametrize("invalidation", [None, "age", "surface", "navigation", "hold"])
def test_releasing_frame_is_handed_to_next_decision_once(monkeypatch, invalidation):
    async def run():
        async with browser_page('<body style="background:black">') as page:
            form = await page.context.new_page()
            await form.set_content('<body style="background:blue">')
            runner = runner_for(page)
            runner.tabs.pages.append(form)
            captured, frames, released = [], [], []
            wait = ObservationWindow.wait_for_change
            physical_capture = page.screenshot

            async def screenshot(**options):
                jpeg = await physical_capture(**options)
                captured.append(jpeg)
                return jpeg

            async def observe(self, anchor, **kwargs):
                outcome = await wait(self, anchor, **kwargs)
                assert outcome.reason == "visual"
                released.append(outcome.visual.jpeg)
                if invalidation == "age":
                    outcome = replace(
                        outcome,
                        visual=replace(outcome.visual, started_at=time.monotonic() - 1),
                    )
                if invalidation == "surface":
                    runner.tabs.select(1)
                if invalidation == "navigation":
                    await page.goto("data:text/html,<body style='background:blue'>")
                if invalidation == "hold":
                    runner.may_act.clear()
                    runner.may_act.set()
                return outcome

            async def deltas(self, client, image, text):
                frames.append(base64.b64decode(image.split(",", 1)[1]))
                if len(frames) == 1:
                    await page.evaluate("document.body.style.background='white'")
                    yield "wait\n"
                elif len(frames) == 2:
                    yield "progress Observed the update\n"
                else:
                    yield "done finished\n"

            monkeypatch.setattr(page, "screenshot", screenshot)
            monkeypatch.setattr(ObservationWindow, "wait_for_change", observe)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("Observe the update") == "finished"
            assert len(frames) == 3 and len(released) == 1
            if invalidation is None:
                assert frames[1] == released[0]
                assert captured == [frames[0], released[0], frames[2]]
            elif invalidation in ("surface", "navigation"):
                with Image.open(io.BytesIO(frames[1])) as new_surface:
                    red, _, blue = new_surface.getpixel((20, 700))
                    assert blue > 220 and red < 30
            else:
                assert captured == [frames[0], released[0], frames[1], frames[2]]

    asyncio.run(run())


def test_late_cleanup_cannot_disconnect_new_subscription(monkeypatch):
    async def run():
        async with browser_page("<button>Go</button>") as page:
            tabs = Tabs([page])
            source = BrowserObservationSource(tabs, tabs.observation_pages)
            await source.sample_semantic()
            assert not await page.evaluate("!!window.__sgliveObservation.observer")
            slot = tabs.observation_pages.slot(page)
            entered = asyncio.Event()
            evaluate = page.evaluate

            async def blocked(script, *args, **kwargs):
                if script == DISCONNECT_JS:
                    entered.set()
                    await asyncio.Event().wait()
                return await evaluate(script, *args, **kwargs)

            with source.observing():
                await slot.binding
                await source.sample_semantic()
                old_epoch = slot.epoch
                monkeypatch.setattr(page, "evaluate", blocked)
            await asyncio.wait_for(entered.wait(), 5)
            cleanup = slot.cleanup
            with source.observing():
                await source.sample_semantic()
                await asyncio.gather(cleanup, return_exceptions=True)
                assert cleanup.cancelled()
                await evaluate(DISCONNECT_JS, old_epoch)
                assert await evaluate("!!window.__sgliveObservation.observer")
                monkeypatch.setattr(page, "evaluate", evaluate)
            await slot.cleanup
            assert not await evaluate("!!window.__sgliveObservation.observer")

    asyncio.run(run())


@pytest.mark.parametrize(
    "flag,prefill,desktop,style,listen,draft",
    [
        (True, False, False, "line", False, False),
        (False, False, False, "line", False, False),
        (True, True, False, "line", False, False),
        (True, False, True, "line", False, False),
        (True, False, False, "tools", False, False),
        (True, False, False, "line", True, False),
        (True, False, False, "line", False, True),
    ],
)
def test_ineligible_modes_keep_original_prompt(
    monkeypatch, flag, prefill, desktop, style, listen, draft
):
    monkeypatch.setattr(executor, "EVENT_DRIVEN", flag)
    monkeypatch.setattr(executor, "PREFILL", prefill)
    monkeypatch.setattr(executor, "DESKTOP", desktop)
    monkeypatch.setattr(executor, "STYLE", style)
    monkeypatch.setattr(executor, "LISTEN_AHEAD", listen)

    async def run():
        runner = runner_for(None)
        if draft:
            runner.drafted = asyncio.get_running_loop().create_future()

        async def step_text(*args):
            return "request"

        monkeypatch.setattr(Executor, "step_text", step_text)
        prompt = (await runner.step_request("request", [], b"jpeg"))["messages"][0][
            "content"
        ]
        expected = flag and not any((prefill, desktop, style != "line", listen, draft))
        if expected:
            assert prompt.count(executor.WAIT_INSTRUCTION) == 1
            assert f"{executor.WAIT_INSTRUCTION}\ndone ANSWER" in prompt
            assert (
                prompt.replace(executor.WAIT_INSTRUCTION + "\n", "")
                == executor.SYSTEM_PROMPT
            )
        else:
            assert prompt == executor.SYSTEM_PROMPT

    asyncio.run(run())
