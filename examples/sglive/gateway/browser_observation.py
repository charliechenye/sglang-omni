"""Browser WAIT observations and page lifetime notifications."""

import asyncio
import io
import logging
import time
from collections.abc import Hashable
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Protocol

from gateway.observation import SemanticSample, VisualSample
from PIL import Image
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page

logger = logging.getLogger(__name__)
BINDING = "__sgliveObservationWake"
SELECTOR = "a,button,input,select,textarea,[contenteditable],[role=button],[role=checkbox],[role=radio],[role=link],[role=combobox],[role=switch],[role=tab],[role=option],[role=menuitem]"
DOCUMENT_JS = "() => window.__sgliveObservation?.document ?? null"
SEMANTIC_JS = r"""epoch => {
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
    return {document:state.document,structure,detail,text:(document.body?.innerText||'').slice(0,4096)};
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
            if self.binding is None:
                self.binding = asyncio.create_task(self.register())
                self.binding.add_done_callback(consume_task)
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
        return self.pages[page]


class BrowserObservationSource:
    def __init__(self, tabs: ActiveTabs, registry: PageRegistry) -> None:
        self.tabs = tabs
        self.registry = registry
        self.wake = asyncio.Event()
        self.subscribed: PageSlot | None = None
        self.active = False

    @contextmanager
    def observing(self):
        self.active = True
        self.current_surface()
        try:
            yield
        finally:
            self.active = False
            if self.subscribed is not None:
                self.subscribed.unsubscribe(self.wake)
                self.subscribed = None

    def current_surface(self) -> BrowserSurface:
        page = self.tabs.page
        if page.is_closed():
            if self.subscribed is not None:
                self.subscribed.unsubscribe(self.wake)
                self.subscribed = None
            return BrowserSurface(page, self.tabs.tab_generation, -1)
        slot = self.registry.slot(page)
        if self.active and slot is not self.subscribed:
            if self.subscribed is not None:
                self.subscribed.unsubscribe(self.wake)
            self.subscribed = slot
            slot.subscribe(self.wake)
        return BrowserSurface(
            page, self.tabs.tab_generation, slot.navigation_generation
        )

    def capture_stamp(self) -> tuple[BrowserSurface, int]:
        surface = self.current_surface()
        return surface, self.registry.slot(surface.page).navigation_revision

    async def verify_surface(self, surface: BrowserSurface) -> bool:
        if self.current_surface() != surface or surface.page.is_closed():
            return False
        slot = self.registry.slot(surface.page)
        revision = slot.navigation_revision
        if slot.verified_revision == revision:
            return True
        try:
            async with asyncio.timeout(0.1):
                document = await surface.page.evaluate(DOCUMENT_JS)
        except (PlaywrightError, TimeoutError):
            return False
        if (
            document is None
            or self.current_surface() != surface
            or slot.navigation_revision != revision
        ):
            return False
        slot.verified_revision = revision
        return slot.document_seen(document)

    async def sample_semantic(self) -> SemanticSample | None:
        surface = self.current_surface()
        if surface.page.is_closed():
            return None
        slot = self.registry.slot(surface.page)
        revision = slot.navigation_revision
        started = time.monotonic()
        try:
            data = await surface.page.evaluate(
                SEMANTIC_JS, slot.epoch if self.active else 0
            )
        except PlaywrightError:
            return None
        if (
            data is None
            or self.current_surface() != surface
            or slot.navigation_revision != revision
        ):
            return None
        slot.verified_revision = revision
        if not slot.document_seen(data["document"]):
            return None
        structure = data["structure"]
        detail = data["detail"]
        return SemanticSample(
            surface,
            started,
            tuple(map(tuple, structure)) if structure is not None else None,
            tuple(map(tuple, detail)) if detail is not None else None,
            data["text"],
        )

    async def sample_visual(self, deadline: float) -> VisualSample | None:
        surface = self.current_surface()
        started = time.monotonic()
        remaining = deadline - started
        if surface.page.is_closed() or remaining <= 0:
            return None
        try:
            jpeg = await surface.page.screenshot(
                type="jpeg", quality=70, timeout=min(1000, remaining * 1000)
            )
        except PlaywrightError:
            return None
        if not await self.verify_surface(surface):
            return None
        return visual_sample(surface, started, jpeg, retain_jpeg=True)
