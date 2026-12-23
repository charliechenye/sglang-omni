"""Browser evidence, page lifetime notifications and physical capture locks."""

import asyncio
import io
import logging
import re
import time
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from typing import Protocol

from gateway.observation import (
    CompletionEvidence,
    Observation,
    SemanticSample,
    VisualSample,
)
from PIL import Image
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page

logger = logging.getLogger(__name__)
BINDING = "__sgliveObservationWake"
SELECTOR = "a,button,input,select,textarea,[contenteditable],[role=button],[role=checkbox],[role=radio],[role=link],[role=combobox],[role=switch],[role=tab],[role=option],[role=menuitem]"
DOCUMENT_JS = "() => window.__sgliveObservation?.document ?? null"
SEMANTIC_JS = r"""({epoch,points}) => {
    if(document.readyState==='loading')return null;
    const name='__sgliveObservation';
    let state=window[name];
    if (!state) {
        state={document:String(performance.timeOrigin)+':'+Math.random(),
            ids:new WeakMap(),next:0,epoch:0,observer:null,pending:false,last:0};
        window[name]=state;
    }
    if (epoch && epoch>=state.epoch) {
        state.epoch=epoch;
        if (!state.observer && typeof window.__sgliveObservationWake==='function') {
            const wake=()=>{
                if(state.pending || performance.now()-state.last<50) return;
                state.pending=true; state.last=performance.now();
                Promise.resolve(window.__sgliveObservationWake()).catch(()=>{}).finally(()=>state.pending=false);
            };
            state.wake=wake;
            state.observer=new MutationObserver(wake);
            state.observer.observe(document,{subtree:true,childList:true,characterData:true,attributes:true,
                attributeFilter:['hidden','disabled','style','class','aria-disabled','aria-checked','checked','href','aria-label','aria-hidden','inert']});
            document.addEventListener('input',wake,true);
            document.addEventListener('change',wake,true);
        }
    }
    const selector=SELECTOR;
    const identity=e=>{if(!state.ids.has(e))state.ids.set(e,++state.next);return state.ids.get(e)};
    const label=e=>(e.getAttribute('aria-label')||e.innerText||e.getAttribute('placeholder')||'').trim().slice(0,128);
    const enabled=e=>!e.matches(':disabled')&&!e.closest('[aria-disabled=true],[inert]')&&getComputedStyle(e).pointerEvents!=='none';
    const checked=e=>{
        const aria=e.getAttribute('aria-checked');
        if(aria==='mixed'||(e.matches('input[type=checkbox]')&&e.indeterminate))return null;
        if(e.matches('input[type=checkbox],input[type=radio]'))return e.checked;
        return aria==='true'?true:aria==='false'?false:null;
    };
    const nodes=document.querySelectorAll(selector);
    let structure=null,detail=null;
    if(nodes.length<=256) {
        const rows=[];
        for(const e of nodes) {
            const r=e.getBoundingClientRect(),s=getComputedStyle(e);
            if(!r.width||!r.height||r.bottom<=0||r.right<=0||r.top>=innerHeight||r.left>=innerWidth||
                s.visibility!=='visible'||s.display==='none'||e.closest('[inert],[aria-hidden=true]'))continue;
            const hit=document.elementFromPoint(Math.max(0,Math.min(innerWidth-1,r.x+r.width/2)),
                Math.max(0,Math.min(innerHeight-1,r.y+r.height/2)));
            if(!hit||!(e===hit||e.contains(hit)))continue;
            rows.push([identity(e),!!enabled(e),checked(e),label(e),
                ...[r.x,r.y,r.width,r.height].map((v,i)=>Math.round(v*1000/(i%2?innerHeight:innerWidth)/5)*5)]);
        }
        rows.sort((a,b)=>a[0]-b[0]);
        structure=rows.map(r=>r.slice(0,3));
        detail=rows.map(r=>[r[0],...r.slice(3)]);
    }
    const hits=points.map(([x,y])=>{
        const e=document.elementFromPoint(x,y);
        if(!e||e.shadowRoot)return null;
        if(e.matches('iframe,frame,canvas,video'))return [null,'visual','',false,null,null];
        const r=e.getBoundingClientRect(),bounds=[r.left,r.top,r.right,r.bottom];
        const c=e.closest(selector);
        if(!c)return [null, '', '', false, null,bounds];
        return [identity(c),c.localName+':'+(c.getAttribute('role')||c.getAttribute('type')||''),label(c),!!enabled(c),checked(c),bounds];
    });
    return {document:state.document,structure,detail,text:(document.body?.innerText||'').slice(0,4096),hits};
}""".replace(
    "SELECTOR", repr(SELECTOR)
)

DISCONNECT_JS = """epoch=>{
    const s=window.__sgliveObservation;
    if(s&&s.epoch===epoch&&s.observer){
        s.observer.disconnect();document.removeEventListener('input',s.wake,true);
        document.removeEventListener('change',s.wake,true);s.observer=null;
    }
}"""


class ActiveTabs(Protocol):
    tab_generation: int

    @property
    def page(self) -> Page: ...


@dataclass(frozen=True)
class BrowserSurface:
    page: Page
    tab_generation: int
    navigation_generation: int


@dataclass(frozen=True)
class BrowserHit:
    identity: int | None
    kind: str
    label: str
    enabled: bool
    checked: bool | None
    bounds: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class BrowserRead:
    semantic: SemanticSample
    hits: tuple[BrowserHit | None, ...]


@dataclass(frozen=True)
class ActionObservation:
    point: tuple[float, float]
    hit: BrowserHit


def reliable_hit(hit: BrowserHit | None) -> bool:
    return (
        hit is not None and hit.identity is not None and hit.kind not in ("", "visual")
    )


def browser_completion_evidence(
    action: dict,
    anchor: Observation | None,
    hit: BrowserHit | None,
    point: tuple[float, float],
    target_changed: Callable[
        [bytes, bytes, tuple[float, float], tuple[float, float, float, float] | None],
        bool,
    ],
) -> CompletionEvidence | None:
    """Recognize a visible, enabled checkable control changing after a click."""
    if (
        action["action"] != "click"
        or not reliable_hit(hit)
        or not hit.enabled
        or not isinstance(hit.checked, bool)
        or anchor is None
        or anchor.visual is None
        or anchor.visual.jpeg is None
    ):
        return None

    before = anchor.visual.jpeg

    def completed(observation: Observation) -> bool:
        semantic, visual = observation.semantic, observation.visual
        if (
            observation.surface != anchor.surface
            or semantic is None
            or semantic.surface != anchor.surface
            or semantic.structure is None
            or visual is None
            or visual.surface != anchor.surface
            or visual.jpeg is None
        ):
            return False
        return any(
            identity == hit.identity
            and enabled is True
            and isinstance(checked, bool)
            and checked != hit.checked
            for identity, enabled, checked in semantic.structure
        ) and target_changed(before, visual.jpeg, point, hit.bounds)

    return completed


def hit_changed(before: BrowserHit | None, after: BrowserHit | None) -> bool:
    if not reliable_hit(before) or after is None:
        return False
    if after.kind in ("", "visual"):
        return True
    if not reliable_hit(after):
        return False
    return (
        before.kind,
        before.enabled,
        before.checked,
        re.sub(r"\d+", "0", before.label),
    ) != (
        after.kind,
        after.enabled,
        after.checked,
        re.sub(r"\d+", "0", after.label),
    )


def visual_sample(
    surface: Hashable, started_at: float, jpeg: bytes, *, retain_jpeg: bool = False
) -> VisualSample:
    with Image.open(io.BytesIO(jpeg)) as image:
        return VisualSample.from_image(
            surface, started_at, image, jpeg=jpeg if retain_jpeg else None
        )


@dataclass
class PageSlot:
    page: Page
    navigation_generation: int = 0
    document: str | None = None
    navigation_revision: int = 0
    verified_revision: int = 0
    epoch: int = 0
    subscribers: set[asyncio.Event] = field(default_factory=set)
    capture_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    binding: asyncio.Task | None = None
    cleanup: asyncio.Task | None = None

    def notify(self) -> None:
        for event in self.subscribers:
            event.set()

    def navigation_hint(self) -> None:
        self.navigation_revision += 1
        self.notify()

    def navigate(self) -> None:
        self.navigation_generation += 1
        self.document = None
        self.notify()

    def document_seen(self, document: str) -> bool:
        if self.document is not None and self.document != document:
            self.navigate()
            self.document = document
            return False
        self.document = document
        return True

    def subscribe(self, event: asyncio.Event) -> None:
        if not self.subscribers:
            self.epoch += 1
            if self.cleanup is not None:
                self.cleanup.cancel()
                self.cleanup = None
        self.subscribers.add(event)

    def unsubscribe(self, event: asyncio.Event) -> None:
        self.subscribers.discard(event)
        if not self.subscribers and not self.page.is_closed():
            self.cleanup = asyncio.create_task(self.disconnect(self.epoch))
            self.cleanup.add_done_callback(consume_task)

    async def disconnect(self, epoch: int) -> None:
        try:
            async with asyncio.timeout(0.25):
                await self.page.evaluate(DISCONNECT_JS, epoch)
        except (PlaywrightError, TimeoutError):
            pass

    async def register(self) -> None:
        try:
            async with asyncio.timeout(1):
                await self.page.expose_binding(BINDING, self.binding_wake)
        except (PlaywrightError, TimeoutError):
            pass

    def binding_wake(self, source: dict) -> None:
        if source["page"] == self.page:
            self.notify()


def consume_task(task: asyncio.Task) -> None:
    if not task.cancelled():
        exception = task.exception()
        if exception is not None:
            logger.error(f"Browser observation task failed: {exception}")


@dataclass
class PageRegistry:
    pages: dict[Page, PageSlot] = field(default_factory=dict)

    def slot(self, page: Page) -> PageSlot:
        if page not in self.pages:
            slot = PageSlot(page)
            self.pages[page] = slot
            page.on(
                "framenavigated",
                lambda frame: (
                    slot.navigation_hint() if frame == page.main_frame else None
                ),
            )

            def close() -> None:
                self.pages.pop(page, None)
                slot.navigate()
                for task in (slot.binding, slot.cleanup):
                    if task is not None:
                        task.cancel()

            page.on("close", close)
            slot.binding = asyncio.create_task(slot.register())
            slot.binding.add_done_callback(consume_task)
        return self.pages[page]


class BrowserObservationSource:
    def __init__(self, tabs: ActiveTabs, registry: PageRegistry) -> None:
        self.tabs = tabs
        self.registry = registry
        self.wake = asyncio.Event()
        self.subscribed: PageSlot | None = None
        self.current_surface()

    def current_surface(self) -> BrowserSurface:
        page = self.tabs.page
        if page.is_closed():
            if self.subscribed is not None:
                self.subscribed.unsubscribe(self.wake)
                self.subscribed = None
            return BrowserSurface(page, self.tabs.tab_generation, -1)
        slot = self.registry.slot(page)
        if slot is not self.subscribed:
            if self.subscribed is not None:
                self.subscribed.unsubscribe(self.wake)
            self.subscribed = slot
            slot.subscribe(self.wake)
        return BrowserSurface(
            page, self.tabs.tab_generation, slot.navigation_generation
        )

    def close(self) -> None:
        if self.subscribed is not None:
            self.subscribed.unsubscribe(self.wake)
            self.subscribed = None

    def navigation_pending(self, surface: BrowserSurface) -> bool:
        if self.current_surface() != surface or surface.page.is_closed():
            return True
        slot = self.registry.slot(surface.page)
        return (
            slot.document is None or slot.verified_revision != slot.navigation_revision
        )

    async def verify_surface(self, surface: BrowserSurface) -> bool:
        if self.current_surface() != surface or surface.page.is_closed():
            return False
        slot = self.registry.slot(surface.page)
        if (
            slot.document is not None
            and slot.verified_revision == slot.navigation_revision
        ):
            return True
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 0.1
        try:
            async with asyncio.timeout_at(deadline):
                for _ in range(2):
                    if self.current_surface() != surface or surface.page.is_closed():
                        return False
                    revision = slot.navigation_revision
                    document = await surface.page.evaluate(DOCUMENT_JS)
                    if self.current_surface() != surface or surface.page.is_closed():
                        return False
                    if revision != slot.navigation_revision:
                        continue
                    if document is None:
                        return False
                    same_document = slot.document_seen(document)
                    slot.verified_revision = revision
                    return same_document
        except (PlaywrightError, TimeoutError):
            return False
        return False

    async def prepare_surface(self) -> BrowserSurface | None:
        surface = self.current_surface()
        if await self.verify_surface(surface):
            return surface
        # A new document needs its token initialized before its first capture.
        sample = await self.sample_semantic()
        if sample is None and self.current_surface() == surface:
            try:
                await surface.page.wait_for_load_state("domcontentloaded", timeout=5000)
            except PlaywrightError:
                return None
            sample = await self.sample_semantic()
        if (
            sample is not None
            and sample.surface == surface
            and await self.verify_surface(surface)
        ):
            return surface
        return None

    async def read_result(
        self, surface: BrowserSurface, started: float, data: dict | None, revision: int
    ) -> BrowserRead | None:
        if data is None or self.current_surface() != surface:
            return None
        slot = self.registry.slot(surface.page)
        document = data["document"]
        if revision != slot.navigation_revision:
            await self.verify_surface(surface)
            return None
        same_document = slot.document_seen(document)
        slot.verified_revision = revision
        if not same_document:
            return None
        structure = (
            tuple(tuple(row) for row in data["structure"])
            if data["structure"] is not None
            else None
        )
        detail = (
            tuple(tuple(row) for row in data["detail"])
            if data["detail"] is not None
            else None
        )
        return BrowserRead(
            SemanticSample(surface, started, structure, detail, data["text"]),
            tuple(
                (
                    BrowserHit(*hit[:5], tuple(hit[5]) if hit[5] is not None else None)
                    if hit is not None
                    and (hit[1] or hit[5] is not None or structure is not None)
                    else None
                )
                for hit in data["hits"]
            ),
        )

    async def capture_jpeg(
        self, options: dict, evidence: bool
    ) -> tuple[bytes, VisualSample | None]:
        surface = self.current_surface()
        if surface.page.is_closed():
            raise PlaywrightError("The active page closed before capture")
        slot = self.registry.slot(surface.page)
        async with slot.capture_lock:
            if self.current_surface() != surface:
                raise PlaywrightError("The active page changed before capture")
            started = time.monotonic()
            jpeg = await surface.page.screenshot(**options)
        if not await self.verify_surface(surface):
            await self.read([])
            raise PlaywrightError("The active document changed during capture")
        return jpeg, visual_sample(surface, started, jpeg) if evidence else None

    async def place_with_observation(
        self,
        placement_js: str,
        layout,
        points: list,
        eased: bool,
        hit_points: list[tuple[float, float]],
    ) -> tuple[bool | None, BrowserRead | None]:
        surface = self.current_surface()
        if surface.page.is_closed():
            return None, None
        slot = self.registry.slot(surface.page)
        combined = f"""([placement,observation])=>{{
            const placed=({placement_js})(placement);
            let evidence=null;
            try {{ evidence=({SEMANTIC_JS})(observation) }} catch(error) {{}}
            return [placed,evidence];
        }}"""
        try:
            async with asyncio.timeout(1):
                for attempt in range(2):
                    if self.current_surface() != surface:
                        return False, None
                    revision = slot.navigation_revision
                    started = time.monotonic()
                    placed, data = await surface.page.evaluate(
                        combined,
                        [
                            [layout, points, eased],
                            {"epoch": slot.epoch, "points": hit_points},
                        ],
                    )
                    if self.current_surface() != surface:
                        return False, None
                    if revision == slot.navigation_revision:
                        reading = await self.read_result(
                            surface, started, data, revision
                        )
                        if self.current_surface() != surface:
                            return False, None
                        if self.navigation_pending(
                            surface
                        ) and not await self.verify_surface(surface):
                            return False, None
                        if self.current_surface() != surface:
                            return False, None
                        if revision == slot.navigation_revision:
                            if data is not None and reading is None:
                                return False, None
                            return placed, reading
                    if attempt != 0 or not await self.verify_surface(surface):
                        return False, None
                return False, None
        except TimeoutError:
            raise PlaywrightError("The page did not answer") from None

    async def read(
        self, points: list[tuple[float, float]], timeout: float = 1
    ) -> BrowserRead | None:
        surface = self.current_surface()
        if surface.page.is_closed():
            return None
        slot = self.registry.slot(surface.page)
        started = time.monotonic()
        revision = slot.navigation_revision
        try:
            async with asyncio.timeout(timeout):
                data = await surface.page.evaluate(
                    SEMANTIC_JS, {"epoch": slot.epoch, "points": points}
                )
                return await self.read_result(surface, started, data, revision)
        except (PlaywrightError, TimeoutError):
            return None

    async def sample_semantic(self) -> SemanticSample | None:
        result = await self.read([])
        return result.semantic if result else None

    async def sample_visual(self, deadline: float) -> VisualSample | None:
        surface = self.current_surface()
        if surface.page.is_closed():
            return None
        slot = self.registry.slot(surface.page)
        try:
            async with asyncio.timeout_at(deadline):
                async with slot.capture_lock:
                    if self.current_surface() != surface:
                        return None
                    started = time.monotonic()
                    remaining = deadline - started
                    if remaining <= 0:
                        return None
                    jpeg = await surface.page.screenshot(
                        type="jpeg", quality=70, timeout=min(1000, remaining * 1000)
                    )
        except (PlaywrightError, TimeoutError):
            return None
        if not await self.verify_surface(surface):
            return None
        return visual_sample(surface, started, jpeg, retain_jpeg=True)
