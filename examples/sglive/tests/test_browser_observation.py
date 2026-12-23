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
from gateway.browser_observation import (
    DISCONNECT_JS,
    DOCUMENT_JS,
    SEMANTIC_JS,
    BrowserObservationSource,
    hit_changed,
)
from gateway.executor import Executor, Tabs
from gateway.observation import ObservationWindow
from PIL import Image
from playwright.async_api import Error as PlaywrightError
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


def test_note_uses_new_surface_when_title_read_switches_tabs(monkeypatch):
    monkeypatch.setattr(executor, "NOTES", True)

    async def run():
        async with browser_page(
            '<title>Rules</title><body style="background:black">'
        ) as rules:
            form = await rules.context.new_page()
            await form.set_content('<title>Form</title><body style="background:white">')
            runner = runner_for(rules)
            runner.tabs.pages.append(form)
            reads, submitted_pixels = [], []
            title = rules.title

            async def switch_during_title():
                reads.append(runner.tabs.page)
                if len(reads) == 1:
                    runner.tabs.select(1)
                return await title()

            async def deltas(self, client, image, text):
                submitted_pixels.append(
                    image_from_request(image).getpixel((20, 700))[0]
                )
                yield "note the form is ready\ndone finished\n"

            monkeypatch.setattr(rules, "title", switch_during_title)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("Check the form") == "finished"
            assert reads[0] is rules
            assert len(submitted_pixels) == 1 and submitted_pixels[0] > 220
            assert runner.notes == [("tab 2: Form", "the form is ready")]
            assert runner.noted == {(form, form.url.partition("#")[0])}

    asyncio.run(run())


CONTROLS = """<body style="margin:0">
<style>input,button{position:absolute;top:380px;height:40px;width:100px;box-sizing:border-box}</style>
{first}<button style="left:840px" onclick="window.other=(window.other||0)+1">Other</button>
</body>"""


@pytest.mark.parametrize("mode", ["focus", "toggle", "counter", "tiles"])
def test_click_batch_only_cuts_for_changed_target(monkeypatch, mode):
    async def run():
        if mode == "tiles":
            html = """<body style="margin:0"><script>
            window.clicks=0;
            for(let i=0;i<5;i++){
                const tile=document.createElement('div');
                tile.style='position:absolute;top:380px;width:40px;height:40px;background:black;left:'+(560+i*40)+'px';
                tile.onclick=()=>{window.clicks++;tile.style.background='white'};
                document.body.append(tile);
            }
            </script></body>"""
            async with browser_page(html) as page:
                runner = runner_for(page)
                turns = 0

                async def deltas(self, client, image, text):
                    nonlocal turns
                    turns += 1
                    if turns == 1:
                        yield "".join(
                            f"click {round((580+i*40)/1280*1000)} 500 Tile\n"
                            for i in range(5)
                        )
                    else:
                        yield "done finished\n"

                monkeypatch.setattr(Executor, "deltas", deltas)
                assert await runner.run("request") == "finished"
                assert await page.evaluate("window.clicks") == 5
                assert await page.locator("div").evaluate_all(
                    "tiles=>tiles.every(tile=>tile.style.background==='white')"
                )
                assert turns == 2

            return
        if mode == "toggle":
            first = (
                '<input type="checkbox" aria-label="Box" style="left:590px" id="first">'
            )
        elif mode == "counter":
            first = '<button style="left:590px" id="first" onclick="this.textContent=&quot;Moves 4&quot;">Moves 3</button>'
        else:
            first = '<input aria-label="Box" style="left:590px" id="first">'
        async with browser_page(CONTROLS.replace("{first}", first)) as page:
            runner = runner_for(page)
            turns = []

            async def deltas(self, client, image, text):
                turns.append(image)
                if len(turns) == 1:
                    assert self.observation_source is not None
                    yield (
                        "click 500 500 Moves\n"
                        if mode == "counter"
                        else "click 500 500 Box\n"
                    ) + (
                        "type hello\nclick 700 500 Other\n"
                        if mode == "focus"
                        else "click 700 500 Other\n"
                    )
                else:
                    yield "done finished\n"

            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("request") == "finished"
            if mode == "toggle":
                assert await page.locator("#first").is_checked()
            elif mode == "counter":
                assert await page.locator("#first").inner_text() == "Moves 4"
            else:
                assert await page.locator("#first").input_value() == "hello"
            assert await page.evaluate("window.other || 0") == (
                0 if mode == "toggle" else 1
            )
            assert len(runner.metrics) == {"toggle": 1, "focus": 3, "counter": 2}[mode]
            assert len(turns) == 2
            assert runner.observation_source is None

    asyncio.run(run())


def test_point_hits_do_not_filter_global_topology(monkeypatch):
    async def run():
        html = """<body style="margin:0"><button style="position:absolute;left:100px;top:100px;width:200px;height:80px">Back</button>
        <button style="position:absolute;left:250px;top:100px;width:100px;height:80px;z-index:2">Front</button></body>"""
        async with browser_page(html) as page:
            runner = runner_for(page)
            async with runner.observing():
                source = runner.observation_source
                back = await source.read([(150, 130)])
                front = await source.read([(270, 130)])
                assert back.semantic.structure == front.semantic.structure
                assert back.hits[0].label == "Back"
                assert front.hits[0].label == "Front"
                await page.get_by_text("Front").evaluate("e=>e.textContent='Moves 3'")
                before = await source.read([(270, 130)])
                await page.get_by_text("Moves 3").evaluate("e=>e.textContent='Moves 4'")
                after = await source.read([(270, 130)])
                assert not hit_changed(before.hits[0], after.hits[0])
                await page.evaluate(
                    """() => {const c=document.createElement('canvas');
                    c.style='position:absolute;left:250px;top:100px;width:100px;height:80px;z-index:5';
                    document.body.append(c)}"""
                )
                covered = await source.read([(270, 130)])
                assert covered.hits[0].kind == "visual"
                assert hit_changed(after.hits[0], covered.hits[0])
                assert not hit_changed(after.hits[0], None)
                assert not hit_changed(covered.hits[0], after.hits[0])
                await page.evaluate(
                    """() => {
                        const native=document.createElement('input');
                        native.type='checkbox';native.checked=true;native.indeterminate=true;
                        native.style='position:absolute;left:400px;top:220px;width:40px;height:40px';
                        const aria=document.createElement('div');
                        aria.setAttribute('role','checkbox');aria.setAttribute('aria-checked','mixed');
                        aria.style='position:absolute;left:500px;top:220px;width:40px;height:40px';
                        document.body.append(native,aria);
                    }"""
                )
                mixed = await source.read([(420, 240), (520, 240)])
                assert all(hit.checked is None for hit in mixed.hits)
                assert all(
                    next(
                        row[2]
                        for row in mixed.semantic.structure
                        if row[0] == hit.identity
                    )
                    is None
                    for hit in mixed.hits
                )
                await page.evaluate(
                    """() => {
                        document.querySelector('input').indeterminate=false;
                        document.querySelector('[role=checkbox]').setAttribute('aria-checked','true');
                    }"""
                )
                definite = await source.read([(420, 240), (520, 240)])
                assert all(hit.checked is True for hit in definite.hits)

    asyncio.run(run())


@pytest.mark.parametrize(
    "mode",
    [
        "clock",
        "slow_clock",
        "loading",
        "pushState",
        "replaceState",
        "navigation",
        "placeholder",
        "dimmed",
        "hover",
        "progress",
    ],
)
@pytest.mark.parametrize("enabled", [False, True])
def test_ambient_navigation_and_delayed_result(monkeypatch, mode, enabled):
    monkeypatch.setattr(executor, "EVENT_DRIVEN", enabled)

    async def run():
        html = """<body style="margin:0;background:black;color:white">
        <span id="clock"></span><span id="loading"></span>
        <button style="position:absolute;left:590px;top:380px;width:100px;height:40px">Go</button>
        <script>
        const mode=MODE;
        window.clicks=Number(sessionStorage.clicks||0);window.goal=false;window.navUpdates=0;
        window.tickAfterClick=false;let tick=0;
        const finish=()=>{
            window.goal=true;document.body.style.background='white';
            document.querySelector('#overlay')?.remove();
            document.querySelector('button').style.boxShadow='';
        };
        const temporary=()=>{
            if(mode==='placeholder'){
                document.body.style.background='#888';
                document.querySelector('#loading').textContent='Loading';
            }
            if(mode==='dimmed'){
                const overlay=document.createElement('div');overlay.id='overlay';
                overlay.style='position:fixed;inset:0;background:rgba(255,255,255,.5);pointer-events:none';
                document.body.append(overlay);
            }
            if(mode==='hover'){
                document.querySelector('button').style.boxShadow='0 0 0 100vmax #888';
            }
        };
        const clock=()=>{
            document.querySelector('#clock').textContent=String(++tick);
            if(mode==='replaceState'){
                history.replaceState({},'','#'+tick);window.navUpdates++;
            }
        };
        if(mode==='clock'||mode==='replaceState')setInterval(clock,25);
        if(location.pathname==='/result'){
            document.querySelector('#loading').textContent='Loading';
            setTimeout(finish,200);
        }
        document.querySelector('button').onclick=()=>{
            window.clicks++;sessionStorage.clicks=String(window.clicks);
            if(window.clicks!==1)return;
            if(mode==='navigation'){location.href='/result';return}
            if(mode==='pushState'){history.pushState({},'','#opened');window.navUpdates++}
            if(['loading','pushState'].includes(mode))
                document.querySelector('#loading').textContent='Loading';
            temporary();
            if(mode==='slow_clock')setTimeout(()=>{
                clock();window.tickAfterClick=true;
            },70);
            setTimeout(finish,250);
        };
        </script></body>""".replace(
            "MODE", repr(mode)
        )
        async with browser_page("") as page:
            errors = []
            page.on("pageerror", errors.append)

            async def route_fixture(route):
                await route.fulfill(status=200, content_type="text/html", body=html)

            await page.route("https://sglive.test/**", route_fixture)
            await page.goto("https://sglive.test/fixture")
            if mode == "replaceState":
                await page.wait_for_function("window.navUpdates >= 2")
                assert page.url != "https://sglive.test/fixture"
            runner = runner_for(page)
            frames, ambient = [], []
            original_ambient = executor.ambient_changes

            def record_ambient(decision, pre_action):
                changes = original_ambient(decision, pre_action)
                ambient.append(changes)
                return changes

            if mode == "progress":
                monkeypatch.setattr(executor, "ambient_changes", record_ambient)

            async def deltas(self, client, image, text):
                frame = image_from_request(image)
                frames.append(frame.getpixel((20, 700))[0])
                if frames[-1] > 220:
                    yield "done finished\n"
                else:
                    if mode == "progress":
                        await page.evaluate(
                            "document.querySelector('#clock').textContent='1'"
                        )
                        yield "progress Checking the application\n"
                    yield "click 500 500 Go\n"

            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("request") == "finished"
            if mode == "progress" and enabled:
                assert len(ambient) == 1 and ambient[0].text
            assert not errors
            assert await page.evaluate("window.clicks") == 1
            assert await page.evaluate("window.goal")
            assert len(frames) == 2 and frames[0] < 30 and frames[1] > 220
            if mode == "slow_clock":
                assert await page.evaluate("window.tickAfterClick")
            if mode == "pushState":
                assert await page.evaluate("window.navUpdates") == 1
                assert page.url.endswith("#opened")
            if mode == "replaceState":
                assert await page.evaluate("window.navUpdates") >= 2
                assert "#" in page.url
            if mode == "navigation":
                assert page.url.endswith("/result")

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["wait", "positive", "ambiguous"])
def test_delayed_change_wakes_and_model_gets_fresh_jpeg(monkeypatch, mode):
    async def run():
        if mode == "positive":
            html = """<body style="margin:0;background:black">
            <style>input{appearance:none;position:absolute;left:590px;top:380px;width:100px;height:40px;background:black}
            input:checked{background:white}</style>
            <input type="checkbox" aria-label="Go" onclick="event.preventDefault();setTimeout(()=>this.checked=true,160)">
            </body>"""
        else:
            html = """<body style="margin:0;background:black">
            <button style="position:absolute;left:590px;top:380px;width:100px;height:40px"
            onclick="setTimeout(()=>{document.body.style.background='white';document.querySelector('p').textContent='Ready'},160)">Go</button>
            <p style="color:red">Busy</p></body>"""
        async with browser_page(html) as page:
            runner = runner_for(page)
            reasons, images, waits = [], [], []
            original = ObservationWindow.wait_for_change

            async def watch(self, anchor, **kwargs):
                outcome = await original(self, anchor, **kwargs)
                reasons.append(outcome.reason)
                return outcome

            async def deltas(self, client, image, text):
                images.append(image_from_request(image))
                if len(images) == 1:
                    if mode == "wait":
                        await page.evaluate(
                            "setTimeout(()=>{document.body.style.background='white';document.querySelector('p').textContent='Ready'},160)"
                        )
                        yield "wait\n"
                    else:
                        yield "click 500 500 Go\n"
                else:
                    yield "done finished\n"

            monkeypatch.setattr(ObservationWindow, "wait_for_change", watch)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("request") == "finished"
            assert len(images) == 2
            if mode == "wait":
                assert reasons == ["text"]
            elif mode == "positive":
                assert reasons == ["visual"]
                assert await page.locator("input").is_checked()
                assert images[1].getpixel((640, 400))[0] > 220
                return
            else:
                assert reasons == [None]
            assert images[0].getpixel((20, 700))[0] < 30
            assert images[1].getpixel((20, 700))[0] > 220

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
                if kwargs.get("purpose") == "wait":
                    waits.append(
                        (outcome.reason, time.monotonic() - kwargs["not_before"])
                    )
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


@pytest.mark.parametrize(
    ("purpose", "invalidation"),
    [
        ("wait", None),
        ("settle", None),
        ("settle", "reversed"),
        ("settle", "reversed_age"),
        ("settle", "reversed_hold"),
        ("settle", "reversed_recovery"),
        ("settle", "reversed_fallback"),
        ("wait", "age"),
        ("wait", "surface"),
        ("wait", "action"),
        ("wait", "hold"),
    ],
)
def test_releasing_frame_is_handed_to_next_decision_once(
    monkeypatch, purpose, invalidation
):
    async def run():
        html = """<body style="background:black">
        <style>input{appearance:none;position:absolute;left:590px;top:380px;width:100px;height:40px;background:black}
        input:checked{background:white}</style><input type="checkbox" aria-label="Go"></body>"""
        async with browser_page(html) as page:
            second = await page.context.new_page()
            await second.set_content('<body style="background:white">Other</body>')
            runner = runner_for(page)
            runner.tabs.pages.append(second)
            runner.tabs.openers[second] = page
            captures, releases, frames = [], [], []
            deadlines, decision_times, progress_flags = [], [], []
            record_decision = ObservationWindow.record_decision

            def record(self, observation, *, action_progress=False):
                progress_flags.append(action_progress)
                record_decision(self, observation, action_progress=action_progress)

            monkeypatch.setattr(ObservationWindow, "record_decision", record)
            prepare = BrowserObservationSource.prepare_surface
            recovery_attempts = []

            async def prepare_surface(self):
                if releases and invalidation in (
                    "reversed_recovery",
                    "reversed_fallback",
                ):
                    recovery_attempts.append(True)
                    if (
                        len(recovery_attempts) == 1
                        or invalidation == "reversed_fallback"
                    ):
                        return None
                return await prepare(self)

            async def stop_loading(self):
                return False

            if invalidation in ("reversed_recovery", "reversed_fallback"):
                monkeypatch.setattr(
                    BrowserObservationSource, "prepare_surface", prepare_surface
                )
                monkeypatch.setattr(Executor, "stop_loading", stop_loading)
            for current in (page, second):
                screenshot = current.screenshot

                async def capture(*args, screenshot=screenshot, **kwargs):
                    image = await screenshot(*args, **kwargs)
                    captures.append(image)
                    return image

                monkeypatch.setattr(current, "screenshot", capture)

            wait = ObservationWindow.wait_for_change

            async def observe(self, anchor, **kwargs):
                assert kwargs.get("purpose", "settle") == purpose
                outcome = await wait(self, anchor, **kwargs)
                assert outcome.reason == "visual" and outcome.visual.jpeg
                releases.append((outcome.visual, len(captures)))
                if purpose == "settle":
                    deadlines.append(kwargs["deadline"])
                    assert time.monotonic() < kwargs["deadline"]
                    assert await page.locator("input").is_checked()
                if invalidation and invalidation.startswith("reversed"):
                    await page.locator("input").uncheck()
                    await page.evaluate("document.body.style.background='#444'")
                if invalidation in ("age", "reversed_age"):
                    return replace(
                        outcome,
                        visual=replace(outcome.visual, started_at=time.monotonic() - 1),
                    )
                if invalidation == "surface":
                    runner.tabs.select(1)
                elif invalidation == "action":
                    await runner.execute({"action": "key", "key": "Shift"})
                elif invalidation in ("hold", "reversed_hold"):
                    runner.may_act.clear()
                    runner.may_act.set()
                return outcome

            async def deltas(self, client, image, text):
                frames.append(base64.b64decode(image.split(",", 1)[1]))
                decision_times.append(time.monotonic())
                if len(frames) == 1:
                    if purpose == "wait":
                        await page.evaluate("document.body.style.background='white'")
                        yield "wait\n"
                    else:
                        yield "progress Checking the control\n"
                        yield "click 500 500 Go\n"
                else:
                    yield "done finished\n"

            monkeypatch.setattr(ObservationWindow, "wait_for_change", observe)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("request") == "finished"
            assert len(releases) == 1 and len(frames) == 2
            visual, count = releases[0]
            assert progress_flags == (
                [False]
                if invalidation == "reversed_fallback"
                else [False, purpose == "settle" and invalidation is None]
            )
            if invalidation is None:
                assert frames[1] == visual.jpeg == captures[-1]
                assert len(captures) == count
            else:
                assert len(captures) > count
                assert frames[1] == captures[-1]
            if invalidation and invalidation.startswith("reversed"):
                assert decision_times[1] >= deadlines[0]
                with Image.open(io.BytesIO(frames[1])) as result:
                    assert result.getpixel((20, 700))[0] == pytest.approx(68, abs=3)
                    assert result.getpixel((640, 400))[0] < 30
                assert not await page.locator("input").is_checked()

    asyncio.run(run())


@pytest.mark.parametrize("recover", [False, True])
@pytest.mark.parametrize("after_click", [False, True])
def test_prepare_surface_recovery_keeps_current_step(monkeypatch, recover, after_click):
    async def run():
        async with browser_page(
            '<button style="position:absolute;left:590px;top:380px;width:100px;height:40px" '
            'onclick="window.clicked=true">Go</button>'
        ) as page:
            runner = runner_for(page)
            attempts, stops, models, feedback = [], [], [], []
            prepare = BrowserObservationSource.prepare_surface
            failure_at = 2 if after_click else 1

            async def prepare_surface(self):
                attempts.append(self.current_surface())
                if len(attempts) == failure_at or (
                    not recover and len(attempts) > failure_at
                ):
                    return None
                return await prepare(self)

            async def stop_loading(self):
                stops.append(True)
                return True

            async def deltas(self, client, image, text):
                models.append(self.observation_source is not None)
                feedback.append(text)
                yield "click 500 500 Go\n" if len(models) == 1 else "done finished\n"

            monkeypatch.setattr(
                BrowserObservationSource, "prepare_surface", prepare_surface
            )
            monkeypatch.setattr(Executor, "stop_loading", stop_loading)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("request") == "finished"
            assert await page.evaluate("window.clicked")
            assert len(attempts) == failure_at + 1 + int(recover and not after_click)
            assert len(stops) == 1
            assert models == ([True, recover] if after_click else [recover, recover])
            if after_click:
                assert executor.STOPPED_NOTE in feedback[1]
            else:
                assert executor.STOPPED_NOTE not in feedback[0]
            assert executor.EVENT_DRIVEN

    asyncio.run(run())


@pytest.mark.parametrize("canvas", [False, True])
def test_visual_change_with_and_without_dom_controls(monkeypatch, canvas):
    async def run():
        html = (
            """<body style="margin:0;background:black"><button>Unrelated</button>"""
            + ('<canvas width="800" height="500"></canvas>' if canvas else "")
            + "</body>"
        )
        async with browser_page(html) as page:
            runner = runner_for(page)
            async with runner.observing():
                source = runner.observation_source
                visual = await source.sample_visual(
                    asyncio.get_running_loop().time() + 2
                )
                semantic = await source.sample_semantic()
                from gateway.observation import Observation

                anchor = Observation(source.current_surface(), semantic, visual)
                if canvas:
                    await page.evaluate(
                        """setTimeout(()=>{const c=document.querySelector('canvas').getContext('2d');c.fillStyle='white';c.fillRect(0,0,800,500)},150)"""
                    )
                else:
                    await page.evaluate(
                        "setTimeout(()=>document.body.style.background='white',150)"
                    )
                reason = await runner.observation_window.wait_for_change(
                    anchor,
                    not_before=0,
                    deadline=asyncio.get_running_loop().time() + 2,
                    purpose="wait",
                )
                assert reason.reason == "visual"

        if canvas:
            html = """<body style="margin:0"><canvas width="1280" height="800"></canvas>
            <script>
            const canvas=document.querySelector('canvas'),c=canvas.getContext('2d');
            c.fillStyle='black';c.fillRect(0,0,1280,800);
            window.paint=(x,color)=>{c.fillStyle=color;c.fillRect(x-55,345,110,110)};
            canvas.onclick=e=>{window.clicks=(window.clicks||0)+1;paint(896,'white')};
            </script></body>"""
            async with browser_page(html) as page:
                runner = runner_for(page)
                turns = []

                async def deltas(self, client, image, text):
                    turns.append(image)
                    if len(turns) == 1:
                        await page.evaluate("paint(640,'red')")
                        yield "click 500 500 Canvas\n"
                    elif len(turns) == 2:
                        await page.evaluate("paint(640,'blue')")
                        yield "click 500 500 Canvas\nclick 700 500 Canvas\n"
                    else:
                        yield "done finished\n"

                monkeypatch.setattr(Executor, "deltas", deltas)
                assert await runner.run("request") == "finished"
                assert await page.evaluate("window.clicks || 0") == 1
                assert len(runner.metrics) == 1
                assert len(turns) == 3

    asyncio.run(run())


@pytest.mark.parametrize(
    "boundary", ["decision", "validation", "semantic", "placement"]
)
def test_navigation_during_reads_discards_old_scope(monkeypatch, boundary):
    async def run():
        html = """<button style="position:absolute;left:590px;top:380px;width:100px;height:40px" onclick="window.hit=1">Go</button>"""
        async with browser_page(html) as page:
            runner = runner_for(page)
            capture, evaluate = page.screenshot, page.evaluate
            captures = 0
            injected = False
            turns = []

            async def navigate():
                nonlocal injected
                injected = True
                await page.goto("data:text/html,<button>New page</button>")

            async def screenshot(**kwargs):
                nonlocal captures
                captures += 1
                if not injected and (
                    (boundary == "decision" and captures == 1)
                    or (boundary == "validation" and captures == 2)
                ):
                    await navigate()
                return await capture(**kwargs)

            async def reading(script, *args, **kwargs):
                if boundary == "semantic" and not injected and script == SEMANTIC_JS:
                    await navigate()
                    raise PlaywrightError("context destroyed")
                result = await evaluate(script, *args, **kwargs)
                if (
                    boundary == "placement"
                    and not injected
                    and "const placed=" in script
                ):
                    await navigate()
                return result

            async def deltas(self, client, image, text):
                turns.append(image)
                if not injected:
                    yield "click 500 500 Go\n"
                else:
                    yield "done finished\n"

            monkeypatch.setattr(page, "screenshot", screenshot)
            monkeypatch.setattr(page, "evaluate", reading)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("request") == "finished"
            assert not runner.metrics
            assert len(turns) == (2 if boundary in ("validation", "placement") else 1)

    asyncio.run(run())


@pytest.mark.parametrize("boundary", ["verify", "read", "placement"])
@pytest.mark.parametrize("same_document", [False, True])
def test_navigation_revision_during_read(monkeypatch, boundary, same_document):
    async def run():
        async with browser_page("") as page:

            async def route_fixture(route):
                await route.fulfill(
                    status=200,
                    content_type="text/html",
                    body='<button id="old">Go</button>',
                )

            await page.route("https://sglive.test/**", route_fixture)
            await page.goto("https://sglive.test/old")
            runner = runner_for(page)
            source = BrowserObservationSource(
                runner.tabs, runner.tabs.observation_pages
            )
            try:
                initial = await source.read([(20, 15)])
                assert initial is not None
                surface = source.current_surface()
                slot = source.registry.slot(page)
                async with page.expect_event("framenavigated"):
                    await page.evaluate("history.replaceState({}, '', '#pending')")
                assert source.navigation_pending(surface)
                evaluate = page.evaluate
                injected = False
                placements = 0

                async def racing(script, *args, **kwargs):
                    nonlocal injected, placements
                    if "const placed=" in script:
                        placements += 1
                    result = await evaluate(script, *args, **kwargs)
                    match = (
                        (boundary == "verify" and script == DOCUMENT_JS)
                        or (boundary == "read" and script == SEMANTIC_JS)
                        or (boundary == "placement" and "const placed=" in script)
                    )
                    if match and not injected:
                        injected = True
                        async with page.expect_event("framenavigated"):
                            if same_document:
                                await evaluate(
                                    """() => {
                                    history.replaceState({}, '', '#new');
                                    const button = document.createElement('button');
                                    button.id = 'new'; button.textContent = 'New target';
                                    document.querySelector('button').replaceWith(button);
                                }"""
                                )
                            else:
                                await page.goto("https://sglive.test/new")
                        if not same_document:
                            await evaluate(SEMANTIC_JS, {"epoch": 0, "points": []})
                    return result

                monkeypatch.setattr(page, "evaluate", racing)
                if boundary == "verify":
                    assert await source.verify_surface(surface) is same_document
                elif boundary == "read":
                    reading = await source.read([(20, 15)])
                    assert reading is None
                else:
                    placed, reading = await source.place_with_observation(
                        "()=>document.querySelector('button').id === 'old'",
                        None,
                        [(20, 15)],
                        False,
                        [(20, 15)],
                    )
                    assert placed is False
                    assert (reading is not None) is same_document
                    assert placements == (2 if same_document else 1)
                    if same_document:
                        assert reading.hits[0].label == "New target"
                        assert "New target" in reading.semantic.text
                assert injected
                if same_document:
                    assert source.current_surface() == surface
                    assert slot.document is not None
                    assert slot.verified_revision == slot.navigation_revision
                    assert await source.verify_surface(surface)
                    fresh = await source.read([(20, 15)])
                    assert fresh.hits[0].label == "New target"
                    assert "New target" in fresh.semantic.text
                else:
                    assert source.current_surface() != surface
                    assert await source.read([]) is not None
            finally:
                source.close()

    asyncio.run(run())


@pytest.mark.parametrize("stop", [False, True])
def test_hold_during_final_check_rechecks_or_stops(monkeypatch, stop):
    async def run():
        html = """<button style="position:absolute;left:590px;top:380px;width:100px;height:40px"
        onclick="window.hit=(window.hit||0)+1">Send</button>"""
        async with browser_page(html) as page:
            runner = runner_for(page)
            captured = asyncio.Event()
            waiting = asyncio.Event()
            wait_for_release = runner.may_act.wait

            async def hold_wait():
                waiting.set()
                return await wait_for_release()

            monkeypatch.setattr(runner.may_act, "wait", hold_wait)
            capture = page.screenshot
            count = 0
            turns = 0

            async def screenshot(**kwargs):
                nonlocal count
                result = await capture(**kwargs)
                count += 1
                if count == 2:
                    runner.may_act.clear()
                    captured.set()
                return result

            async def route():
                await captured.wait()
                await waiting.wait()
                assert await page.evaluate("window.hit || 0") == 0
                await page.evaluate(
                    "document.querySelector('button').style.background='red'"
                )
                if stop:
                    runner.stopped.set()
                runner.may_act.set()

            async def deltas(self, client, image, text):
                nonlocal turns
                turns += 1
                yield "click 500 500 Send\n" if turns == 1 else "done finished\n"

            monkeypatch.setattr(page, "screenshot", screenshot)
            monkeypatch.setattr(Executor, "deltas", deltas)
            routing = asyncio.create_task(route())
            try:
                await asyncio.wait_for(runner.run("request"), 10)
                await routing
                assert waiting.is_set()
                assert await page.evaluate("window.hit || 0") == 0
                assert not runner.irreversible
            finally:
                routing.cancel()
                await asyncio.gather(routing, return_exceptions=True)

    asyncio.run(run())


def test_tab_revisit_cleanup_and_close(monkeypatch):
    async def run():
        async with browser_page("<button>A</button>") as first:
            second = await first.context.new_page()
            await second.set_content("<button>B</button>")
            runner = runner_for(first)
            tabs = runner.tabs
            tabs.pages.append(second)
            tabs.openers[second] = first
            bindings = []
            for page in (first, second):
                original = page.expose_binding

                async def expose(name, callback, original=original):
                    bindings.append(name)
                    await original(name, callback)

                monkeypatch.setattr(page, "expose_binding", expose)
            source = BrowserObservationSource(tabs, tabs.observation_pages)
            await tabs.observation_pages.slot(first).binding
            await source.sample_semantic()
            original_surface = source.current_surface()
            tabs.select(1)
            source.current_surface()
            await tabs.observation_pages.slot(second).binding
            tabs.select(0)
            assert source.current_surface() != original_surface
            await source.sample_semantic()
            assert len(bindings) == 2
            await second.close()
            tabs.select(1)
            tabs.follow()
            assert tabs.page == first
            source.close()
            assert source.subscribed is None

    asyncio.run(run())


def test_late_cleanup_cannot_disconnect_new_subscription(monkeypatch):
    async def run():
        async with browser_page("<button>Go</button>") as page:
            runner = runner_for(page)
            source = BrowserObservationSource(
                runner.tabs, runner.tabs.observation_pages
            )
            slot = runner.tabs.observation_pages.slot(page)
            await slot.binding
            await source.sample_semantic()
            entered = asyncio.Event()
            evaluate = page.evaluate

            async def blocked(script, *args, **kwargs):
                if script == DISCONNECT_JS:
                    entered.set()
                    await asyncio.Event().wait()
                return await evaluate(script, *args, **kwargs)

            monkeypatch.setattr(page, "evaluate", blocked)
            old_epoch = slot.epoch
            source.close()
            await asyncio.wait_for(entered.wait(), 5)
            cleanup = slot.cleanup
            newer = BrowserObservationSource(runner.tabs, runner.tabs.observation_pages)
            await newer.sample_semantic()
            await asyncio.gather(cleanup, return_exceptions=True)
            assert cleanup.cancelled()
            await evaluate(DISCONNECT_JS, old_epoch)
            assert await evaluate("!!window.__sgliveObservation.observer")
            newer.close()
            await asyncio.gather(slot.cleanup, return_exceptions=True)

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
def test_ineligible_modes_do_not_create_source(
    monkeypatch, caplog, flag, prefill, desktop, style, listen, draft
):
    monkeypatch.setattr(executor, "EVENT_DRIVEN", flag)
    monkeypatch.setattr(executor, "PREFILL", prefill)
    monkeypatch.setattr(executor, "DESKTOP", desktop)
    monkeypatch.setattr(executor, "STYLE", style)
    monkeypatch.setattr(executor, "LISTEN_AHEAD", listen)

    async def run():
        if flag and not any((prefill, desktop, style != "line", listen, draft)):
            async with browser_page("<p>Ready</p>") as page:
                runner = runner_for(page)
                async with runner.observing():
                    assert runner.observation_source is not None
                assert not any(
                    "Event-driven observation disabled" in record.message
                    for record in caplog.records
                )
            return
        runner = runner_for(None)
        if draft:
            runner.drafted = asyncio.get_running_loop().create_future()
        async with runner.observing():
            assert runner.observation_source is None
            assert not runner.tabs.observation_pages.pages
        warnings = [
            record.message
            for record in caplog.records
            if "Event-driven observation disabled" in record.message
        ]
        assert len(warnings) == int(flag)
        if flag:
            for active, reason in (
                (prefill, "EXECUTOR_PREFILL=1"),
                (desktop, "DESKTOP=1"),
                (style != "line", f"EXECUTOR_STYLE={style}"),
                (listen, "LISTEN_AHEAD=1"),
                (draft, "active draft"),
            ):
                if active:
                    assert reason in warnings[0]

    asyncio.run(run())


def test_delayed_toggle_fences_later_line(monkeypatch):
    async def run():
        html = """<body style="margin:0">
        <input type="checkbox" aria-label="Box" style="position:absolute;left:590px;top:380px;width:100px;height:40px"
        onclick="event.preventDefault();window.finish=()=>{this.checked=true;window.changed=true}">
        <button style="position:absolute;left:840px;top:380px;width:100px;height:40px" onclick="window.other=1">Other</button>
        </body>"""
        async with browser_page(html) as page:
            runner = runner_for(page)
            turns = 0

            async def deltas(self, client, image, text):
                nonlocal turns
                turns += 1
                if turns == 1:
                    yield "click 500 500 Box\n"
                    await page.evaluate("window.finish()")
                    yield "click 700 500 Other\n"
                else:
                    yield "done finished\n"

            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("request") == "finished"
            assert await page.locator("input").is_checked()
            assert not await page.evaluate("window.other || 0")
            assert len(runner.metrics) == 1
            assert turns == 2

    asyncio.run(run())


@pytest.mark.parametrize("focus_changed", [False, True])
def test_enter_uses_semantic_baseline_without_extra_capture(monkeypatch, focus_changed):
    async def run():
        async with browser_page(
            """<input id="first" autofocus><input id="second"><p>Old</p>
            <script>document.addEventListener('keydown',e=>{if(e.key==='Enter'){
            window.entered=e.target.id;document.querySelector('p').textContent='New'}})</script>"""
        ) as page:
            runner = runner_for(page)
            reasons, turns = [], []
            armed = False
            original_wait = ObservationWindow.wait_for_change
            original_read = BrowserObservationSource.read

            async def watch(self, anchor, **kwargs):
                assert anchor.visual is None
                result = await original_wait(self, anchor, **kwargs)
                reasons.append(result.reason)
                return result

            async def read(self, points, timeout=1):
                nonlocal armed
                if armed and focus_changed and not points:
                    armed = False
                    await page.locator("#second").focus()
                return await original_read(self, points, timeout)

            async def deltas(self, client, image, text):
                nonlocal armed
                turns.append(image)
                if len(turns) == 1:
                    armed = True
                    yield "enter\n"
                else:
                    yield "done finished\n"

            monkeypatch.setattr(executor.BrowserObservationSource, "read", read)
            monkeypatch.setattr(ObservationWindow, "wait_for_change", watch)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("request") == "finished"
            assert await page.evaluate("window.entered || ''") == (
                "" if focus_changed else "first"
            )
            if focus_changed:
                assert not armed
                assert await page.locator("#second").evaluate(
                    "e=>e===document.activeElement"
                )
            assert reasons == ([] if focus_changed else [None])
            assert len(runner.metrics) == (0 if focus_changed else 1)

    asyncio.run(run())


@pytest.mark.parametrize("uncertain", [False, True])
def test_failed_dispatch_keeps_main_history(monkeypatch, uncertain):
    async def run():
        html = """<body style="margin:0">
        <button style="position:absolute;left:590px;top:380px;width:100px;height:40px"
        onclick="window.clicked=(window.clicked||0)+1">Next</button>
        <button style="position:absolute;left:840px;top:380px;width:100px;height:40px">Send</button></body>"""
        async with browser_page(html) as page:
            runner = runner_for(page)
            turns, settles = [], []
            execute = Executor.execute
            settle = Executor.settle

            async def dispatch(self, action, **kwargs):
                if action.get("element") == "Send":
                    if uncertain:
                        raise executor.Unanswered("No answer")
                    raise PlaywrightError("Click failed")
                return await execute(self, action, **kwargs)

            async def wait(self, *args, **kwargs):
                settles.append((kwargs.get("anchor"), kwargs.get("not_before")))
                return await settle(self, *args, **kwargs)

            async def deltas(self, client, image, text):
                turns.append(text)
                yield [
                    "click 500 500 Next\n",
                    "click 700 500 Send\n",
                    "done finished\n",
                ][len(turns) - 1]

            monkeypatch.setattr(Executor, "execute", dispatch)
            monkeypatch.setattr(Executor, "settle", wait)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("request") == "finished"
            assert await page.evaluate("window.clicked || 0") == 1
            assert len(runner.metrics) == 2
            assert len(settles) == 2
            assert all(value is not None for value in settles[0])
            assert settles[1] == (None, None)
            assert ("UNSURE" if uncertain else "FAILED") in turns[2]
            assert bool(runner.irreversible) is uncertain

    asyncio.run(run())


def test_cancel_after_dispatch_emits_action(monkeypatch):
    async def run():
        async with browser_page(
            CONTROLS.replace(
                "{first}",
                '<button style="left:590px" onclick="window.clicked=(window.clicked||0)+1">Go</button>',
            )
        ) as page:
            runner = runner_for(page)
            events = []
            entered = asyncio.Event()
            original = BrowserObservationSource.read

            async def read(self, points, timeout=1):
                if points:
                    assert await page.evaluate("window.clicked || 0") == 1
                    entered.set()
                    await asyncio.Event().wait()
                return await original(self, points, timeout)

            async def emit(event):
                events.append(event)

            async def deltas(self, client, image, text):
                yield "click 500 500 Go\n"

            runner.emit = emit
            monkeypatch.setattr(executor.BrowserObservationSource, "read", read)
            monkeypatch.setattr(Executor, "deltas", deltas)
            task = asyncio.create_task(runner.run("request"))
            try:
                await asyncio.wait_for(entered.wait(), 10)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            assert await page.evaluate("window.clicked || 0") == 1
            assert len(runner.metrics) == 1
            assert len([event for event in events if event["type"] == "action"]) == 1
            assert runner.observation_source is None

    asyncio.run(run())
