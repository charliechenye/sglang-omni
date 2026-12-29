"""Persistent ScreenCaptureKit capture for a native observation session."""

from __future__ import annotations

import math
import threading
import time
from collections import Counter
from concurrent.futures import Future, TimeoutError
from dataclasses import dataclass

import AppKit
import CoreMedia as CM
import libdispatch
import objc
import Quartz as Q
import ScreenCaptureKit as SC
from gateway.executor.screen import PACING_THUMBNAIL_SIZE, VisualSample
from PIL import Image

FRAME_WAIT_S = 0.05
STREAM_FPS = 30
FRAME_STATUS_NAMES = {
    SC.SCFrameStatusComplete: "complete",
    SC.SCFrameStatusIdle: "idle",
    SC.SCFrameStatusBlank: "blank",
    SC.SCFrameStatusSuspended: "suspended",
    SC.SCFrameStatusStarted: "started",
    SC.SCFrameStatusStopped: "stopped",
}


@dataclass
class StreamFrame:
    acquired_at: float
    pixel_buffer: object | None
    owned_image: object | None = None
    features: Image.Image | None = None


class ScreenOutput(AppKit.NSObject, protocols=[objc.protocolNamed("SCStreamOutput")]):
    def stream_didOutputSampleBuffer_ofType_(self, stream, sample, output_type):
        if output_type != SC.SCStreamOutputTypeScreen:
            return
        with self.condition:
            self.raw_callbacks += 1
            if not CM.CMSampleBufferIsValid(sample):
                return
            attachments = CM.CMSampleBufferGetSampleAttachmentsArray(sample, False)
            status = (
                attachments[0].get(SC.SCStreamFrameInfoStatus) if attachments else None
            )
            if status == SC.SCFrameStatusStarted:
                self.latest = None
                self.latest_idle_at = None
                self.status_counts.clear()
                self.raw_callbacks = 1
                self.valid_complete_callbacks = 0
                self.discontinuities += 1
            self.status_counts[FRAME_STATUS_NAMES.get(status, "unknown")] += 1
            if status in (
                SC.SCFrameStatusBlank,
                SC.SCFrameStatusSuspended,
                SC.SCFrameStatusStopped,
            ):
                self.latest = None
                self.latest_idle_at = None
                self.discontinuities += 1
            elif status in (SC.SCFrameStatusComplete, SC.SCFrameStatusIdle):
                timestamp = CM.CMSampleBufferGetPresentationTimeStamp(sample)
                presented = CM.CMTimeGetSeconds(timestamp)
                acquired_at = None
                if timestamp.flags & CM.kCMTimeFlags_Valid and math.isfinite(presented):
                    host_now = CM.CMTimeGetSeconds(
                        CM.CMClockGetTime(CM.CMClockGetHostTimeClock())
                    )
                    acquired_at = time.monotonic() - (host_now - presented)
                if status == SC.SCFrameStatusIdle:
                    self.latest_idle_at = acquired_at
                elif acquired_at is not None:
                    image = CM.CMSampleBufferGetImageBuffer(sample)
                    if image is not None:
                        self.valid_complete_callbacks += 1
                        self.latest = StreamFrame(acquired_at, image)
                        self.latest_idle_at = None
            self.condition.notify_all()


class ScreenStream:
    """Own one bounded stream until the session ends or its configuration changes."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.condition = threading.Condition()
        self.stream = self.output = self.key = self.configuration = None
        self.context = None
        self.queue = libdispatch.dispatch_queue_create(b"sglive.capture", None)
        self.generation = 0
        self.stream_generation = None
        self.missed_fence = None
        self.starts = self.stops = self.reads = 0

    def _stop(self, deadline: float) -> None:
        stream = self.stream
        self.stream = self.output = self.key = self.configuration = None
        self.stream_generation = None
        self.missed_fence = None
        if stream is not None:
            self.stops += 1
            stopped = Future()
            stream.stopCaptureWithCompletionHandler_(
                lambda error: stopped.set_result(error)
            )
            try:
                stopped.result(timeout=max(0, deadline - time.monotonic()))
            except TimeoutError:
                pass

    def invalidate(self, generation: int | None = None) -> int | None:
        if generation is not None and generation != self.generation:
            return None
        expired = self.generation
        self.generation += 1
        return expired

    def close(self, expired: int | None = None) -> None:
        if expired is None:
            expired = self.invalidate()
        with self.lock:
            if self.stream_generation == expired:
                self._stop(time.monotonic() + 2)
        with self.condition:
            self.condition.notify_all()

    def configuration_for(self, key: tuple, generation: int, deadline: float):
        if not self.lock.acquire(timeout=max(0, deadline - time.monotonic())):
            raise TimeoutError("Capture busy")
        try:
            if generation != self.generation:
                raise TimeoutError("Capture session ended")
            if self.key == key and self.stream_generation == generation:
                return self.configuration
            return None
        finally:
            self.lock.release()

    def frame(
        self,
        key: tuple,
        discover,
        not_before: float,
        deadline: float,
        generation: int,
        timings: dict | None = None,
    ):
        if timings is not None:
            timings.update(not_before=not_before, stream_generation=generation)
        if not self.lock.acquire(timeout=max(0, deadline - time.monotonic())):
            raise TimeoutError("Capture busy")
        try:
            if generation != self.generation or time.monotonic() >= deadline:
                raise TimeoutError("Capture session ended")
            if self.key != key or self.stream_generation != generation:
                initialization = time.monotonic()
                if timings is not None:
                    timings["stream_initializations"] = 1
                self._stop(deadline)
                capture, configuration = discover(deadline)
                if generation != self.generation or time.monotonic() >= deadline:
                    raise TimeoutError("Capture session ended")
                stream = SC.SCStream.alloc().initWithFilter_configuration_delegate_(
                    capture, configuration, None
                )
                output = ScreenOutput.alloc().init()
                output.condition, output.latest = self.condition, None
                output.latest_idle_at = None
                output.status_counts = Counter()
                output.raw_callbacks = output.valid_complete_callbacks = 0
                output.discontinuities = 0
                added, error = stream.addStreamOutput_type_sampleHandlerQueue_error_(
                    output, SC.SCStreamOutputTypeScreen, self.queue, None
                )
                if not added:
                    raise RuntimeError(f"Cannot add screen stream output: {error}")
                self.stream, self.output, self.key = stream, output, key
                self.stream_generation = generation
                self.configuration = capture, configuration
                started = Future()
                stream.startCaptureWithCompletionHandler_(
                    lambda error: started.set_result(error)
                )
                try:
                    error = started.result(timeout=max(0, deadline - time.monotonic()))
                    if error is not None:
                        raise RuntimeError(f"Cannot start screen stream: {error}")
                    if generation != self.generation:
                        raise TimeoutError("Capture session ended")
                except (RuntimeError, TimeoutError):
                    self._stop(deadline)
                    raise
                self.starts += 1
                if timings is not None:
                    timings["stream_init_ms"] = (
                        time.monotonic() - initialization
                    ) * 1000
            output = self.output
            waiting = time.monotonic()
            with self.condition:
                waited = False

                def report(outcome):
                    if timings is not None:
                        timings["stream_outcome"] = outcome
                        timings["not_before"] = not_before
                        timings["latest_complete_at"] = (
                            output.latest.acquired_at if output.latest else None
                        )
                        timings["latest_idle_at"] = output.latest_idle_at
                        timings["stream_generation"] = generation
                        timings["frame_status_counts"] = dict(output.status_counts)
                        timings["raw_callbacks"] = output.raw_callbacks
                        timings["valid_complete_callbacks"] = (
                            output.valid_complete_callbacks
                        )
                        timings["stream_wait_ms"] = (time.monotonic() - waiting) * 1000

                until = min(deadline, time.monotonic() + FRAME_WAIT_S)
                while output.latest is None or output.latest.acquired_at < not_before:
                    if generation != self.generation:
                        raise TimeoutError("Capture session ended")
                    if self.missed_fence == not_before:
                        report("miss_skipped")
                        raise TimeoutError("No fresh complete screen frame")
                    remaining = until - time.monotonic()
                    if remaining <= 0:
                        self.missed_fence = not_before
                        report("miss_waited")
                        raise TimeoutError("No fresh complete screen frame")
                    waited = True
                    self.condition.wait(remaining)
                if generation != self.generation:
                    raise TimeoutError("Capture session ended")
                frame = output.latest
                discontinuities = output.discontinuities
                report("hit_waited" if waited else "hit_immediate")
            if frame.owned_image is None:
                materialization = time.monotonic()
                try:
                    frame.owned_image = self.cgimage(frame.pixel_buffer)
                    if frame.owned_image is None:
                        raise RuntimeError("Cannot materialize screen frame")
                    frame.pixel_buffer = None
                finally:
                    if timings is not None:
                        timings["materialization_ms"] = (
                            time.monotonic() - materialization
                        ) * 1000
                if timings is not None:
                    timings["materialization_count"] = 1
            with self.condition:
                if (
                    generation != self.generation
                    or discontinuities != output.discontinuities
                    or time.monotonic() >= deadline
                ):
                    raise TimeoutError("Capture session ended or interrupted")
                self.reads += 1
                self.missed_fence = None
                if timings is not None:
                    timings["stream_frame_hit"] = 1
            return frame.owned_image, frame.acquired_at
        finally:
            self.lock.release()

    def current_frame_id(self, generation: int, display_key: tuple):
        """Return the cached complete frame identity without reading image data."""
        with self.condition:
            if (
                generation != self.generation
                or generation != self.stream_generation
                or self.key is None
                or self.key[:3] != display_key
                or self.output is None
                or self.output.latest is None
            ):
                return None
            return (
                generation,
                self.output.discontinuities,
                self.output.latest.acquired_at,
            )

    def wait_visual(
        self,
        generation: int,
        display_key: tuple,
        after: int,
        not_before: float,
        deadline: float,
    ) -> VisualSample | None:
        """Read cached comparison pixels from the existing stream without changing capture state."""
        with self.condition:
            while (
                generation == self.generation and self.stream_generation == generation
            ):
                output = self.output
                if output is None or self.key is None or self.key[:3] != display_key:
                    return None
                frame = output.latest
                if (
                    output.raw_callbacks != after
                    and frame is not None
                    and frame.acquired_at >= not_before
                ):
                    sequence = output.raw_callbacks
                    discontinuities = output.discontinuities
                    event_at = max(frame.acquired_at, output.latest_idle_at or 0)
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self.condition.wait(remaining)
            else:
                return None
        if time.monotonic() >= deadline:
            return None
        if frame.features is None:
            pixels, image = frame.pixel_buffer, frame.owned_image
            if image is None and pixels is None:
                return None
            with objc.autorelease_pool():
                frame.features = self.visual_features(pixels, image)
        with self.condition:
            if (
                time.monotonic() >= deadline
                or generation != self.generation
                or generation != self.stream_generation
                or output is not self.output
                or discontinuities != output.discontinuities
            ):
                return None
        return VisualSample(
            data=b"",
            acquired_at=frame.acquired_at,
            event_at=event_at,
            sequence=sequence,
            frame_id=(generation, discontinuities, frame.acquired_at),
            pacing_thumbnail=frame.features,
        )

    def visual_features(self, pixels, owned_image) -> Image.Image:
        width, height = PACING_THUMBNAIL_SIZE
        if owned_image is None:
            image = Q.CIImage.imageWithCVPixelBuffer_(pixels)
            extent = image.extent()
            scale = Q.CGAffineTransformMakeScale(
                width / extent.size.width, height / extent.size.height
            )
            image = image.imageByApplyingTransform_(scale)
            if self.context is None:
                self.context = Q.CIContext.contextWithOptions_(None)
            owned_image = self.context.createCGImage_fromRect_(
                image, ((0, 0), (width, height))
            )
            if owned_image is None:
                raise RuntimeError("Cannot create screen comparison image")
        context = Q.CGBitmapContextCreate(
            None,
            width,
            height,
            8,
            width * 4,
            Q.CGColorSpaceCreateDeviceRGB(),
            Q.kCGImageAlphaPremultipliedLast | Q.kCGBitmapByteOrder32Big,
        )
        if context is None:
            raise RuntimeError("Cannot allocate screen comparison bitmap")
        Q.CGContextDrawImage(context, ((0, 0), (width, height)), owned_image)
        raw = Q.CGBitmapContextGetData(context).as_buffer(width * height * 4)
        return Image.frombytes("RGBA", (width, height), bytes(raw)).convert("RGB")

    def cgimage(self, pixel_buffer):
        image = Q.CIImage.imageWithCVPixelBuffer_(pixel_buffer)
        if self.context is None:
            self.context = Q.CIContext.contextWithOptions_(None)
        source = self.context.createCGImage_fromRect_(image, image.extent())
        if source is None:
            raise RuntimeError("Cannot create screen image")
        width, height = Q.CGImageGetWidth(source), Q.CGImageGetHeight(source)
        bitmap = Q.CGBitmapContextCreate(
            None,
            width,
            height,
            8,
            width * 4,
            Q.CGColorSpaceCreateDeviceRGB(),
            Q.kCGImageAlphaPremultipliedLast | Q.kCGBitmapByteOrder32Big,
        )
        if bitmap is None:
            raise RuntimeError("Cannot allocate screen bitmap")
        Q.CGContextDrawImage(bitmap, ((0, 0), (width, height)), source)
        return Q.CGBitmapContextCreateImage(bitmap)
