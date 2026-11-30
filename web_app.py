"""Local browser transport for the frozen SignBridge recognizer."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import asdict
import json
import math
import struct

import cv2
import mediapipe as mp
import numpy as np
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from hand_landmarks import HandLandmarkExtractor
from hand_quality import scale_frame
from recognition import Capture, FROZEN, InferenceEngine, Mode, Prediction, RecognitionSession, State
from train_models import ROOT


DIST = ROOT / "web" / "dist"
HEADER = struct.Struct("<IIId")
MAX_EDGE = 1280
MAX_MESSAGE = HEADER.size + MAX_EDGE * MAX_EDGE * 4

GLOSS_NAMES = {
    "YOU": "You", "YES": "Yes", "EAT1": "Eat", "WANT1": "Want", "OHISEE": "Oh, I see",
    "DEAF1": "Deaf", "BOOK": "Book", "TEACH2": "Teach", "MONEY2": "Money", "THANKYOU": "Thank you",
    "PARENTS": "Parents", "CAR": "Car", "OK": "Okay", "THIS/IT": "This / It", "LETMESEE": "Let me see",
    "WEWILLSEE": "We’ll see", "FRIEND": "Friend", "MORE": "More", "GOOD": "Good", "NO": "No",
    "MUST": "Must", "WHAT2": "What?", "TODAY": "Today", "SCHOOL": "School", "DODO": "What are you doing?",
    "HOLD2": "Hold", "COFFEE": "Coffee", "TIME": "Time", "TOMORROW": "Tomorrow", "SEE": "See",
    "FRIDAY": "Friday", "NOTHING1": "Nothing", "CATEGORY": "Category", "LIGHT": "Light", "HOT": "Hot",
    "BED2": "Bed", "PICTURE": "Picture", "SOON1": "Soon", "DOG1": "Dog", "MILK1": "Milk",
}


def decode_frame(payload: bytes) -> tuple[int, int, np.ndarray]:
    if not HEADER.size <= len(payload) <= MAX_MESSAGE:
        raise ValueError("Invalid frame size.")
    sequence, width, height, time_ms = HEADER.unpack_from(payload)
    if not (
        0 < width <= MAX_EDGE and 0 < height <= MAX_EDGE
        and math.isfinite(time_ms) and 0 <= time_ms < 1e12
        and len(payload) == HEADER.size + width * height * 4
    ):
        raise ValueError("Invalid frame dimensions or time.")
    rgba = np.frombuffer(payload, dtype=np.uint8, offset=HEADER.size).reshape(height, width, 4)
    return sequence, round(time_ms), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


@asynccontextmanager
async def lifespan(app: FastAPI):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    app.state.engine = InferenceEngine()
    if set(GLOSS_NAMES) != set(app.state.engine.glosses):
        raise ValueError("Web dictionary does not match the frozen classes.")
    app.state.evaluation = json.loads((FROZEN.parent / "test" / "evaluation_report.json").read_text())
    if app.state.evaluation["checkpoint_sha256"] != json.loads((FROZEN / "freeze.json").read_text())["sha256"]["model.pt"]:
        raise ValueError("Held-out report does not match the frozen checkpoint.")
    app.state.slot = asyncio.Semaphore(1)
    app.state.connections = 0
    yield


app = FastAPI(lifespan=lifespan, title="SignBridge")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])


@app.get("/api/info")
async def info():
    return {
        "signs": [{"gloss": gloss, "name": GLOSS_NAMES[gloss]} for gloss in app.state.engine.glosses],
        "threshold": app.state.engine.threshold,
        "benchmark": {key: app.state.evaluation[key] for key in (
            "top1_accuracy", "top3_accuracy", "macro_f1", "clips", "unseen_signers", "checkpoint_bytes"
        )},
        "handConnections": [[edge.start, edge.end] for edge in
                            mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS],
    }


class BrowserSession:
    def __init__(self, socket: WebSocket):
        self.socket = socket
        self.engine = app.state.engine
        self.session: RecognitionSession | None = None
        self.pending: asyncio.Task | None = None
        self.lock = asyncio.Lock()
        self.open = True
        self.last_frame = -1
        self.last_sequence = -1
        self.overlay = False
        self.preview = None
        self.preview_at = -150

    def status(self) -> dict:
        return {"state": self.session.state.value, "mode": self.session.mode.value,
                "countdownMs": self.session.countdown_ms, "hasFrame": self.last_frame >= 0}

    async def send(self, message: dict) -> None:
        async with self.lock:
            if not self.open:
                return
            if self.session is not None:
                message["status"] = self.status()
            try:
                await self.socket.send_json(message)
            except (RuntimeError, WebSocketDisconnect, OSError):
                self.open = False

    async def score(self, capture: Capture) -> None:
        slot = app.state.slot
        try:
            if slot.locked():
                result = Prediction(capture.event_id, State.UNCERTAIN, reason="Recognizer is busy. Try again.")
            else:
                async with slot:
                    result = await asyncio.to_thread(self.engine.infer, capture)
        except (RuntimeError, ValueError, cv2.error):
            result = Prediction(capture.event_id, State.UNCERTAIN, reason="Couldn't process this capture. Try again.")
        if not self.open:
            return
        self.session.resolve(result)
        payload = asdict(result)
        payload["gloss"] = result.gloss
        await self.send({"type": "result", "result": payload})

    def submit(self, capture: Capture | None) -> None:
        if capture is not None:
            self.pending = asyncio.create_task(self.score(capture))

    async def command(self, payload: str) -> None:
        if len(payload) > 1024:
            raise ValueError("Invalid control message.")
        message = json.loads(payload)
        if not isinstance(message, dict):
            raise ValueError("Invalid control message.")
        action = message.get("type")
        if action == "init" and self.session is None:
            if message.get("source") not in ("camera", "video"):
                raise ValueError("Invalid capture source.")
            fps = float(message.get("fps", 30))
            if not math.isfinite(fps) or not 1 <= fps <= 120:
                raise ValueError("Invalid source frame rate.")
            live = message["source"] == "camera"
            self.session = RecognitionSession(Mode(message.get("mode", "manual")), fps, edge=self.engine.edge,
                                               live=live, timed=live, track_attempts=True)
            self.overlay = message.get("overlay") is True
        elif self.session is None:
            raise ValueError("Start a recognition session first.")
        elif action == "mode":
            if not self.session.set_mode(Mode(message.get("mode"))):
                raise ValueError("Finish the current capture before switching modes.")
        elif action == "overlay":
            self.overlay = message.get("enabled") is True
            if not self.overlay and self.preview is not None:
                self.preview.__exit__(None, None, None)
                self.preview = None
        elif action == "manual":
            if self.last_frame < 0:
                raise ValueError("Wait for the first video frame.")
            self.submit(self.session.toggle_manual())
        elif action == "end":
            if self.session.live:
                raise ValueError("Only a local clip can end playback.")
            self.submit(self.session.end_video())
        else:
            raise ValueError("Unknown control message.")
        await self.send({"type": "status"})

    async def frame(self, payload: bytes) -> None:
        if self.session is None:
            raise ValueError("Start a recognition session first.")
        seq, then, frame = decode_frame(payload)
        points = None
        event = None
        if then > self.last_frame and seq > self.last_sequence:
            self.last_frame, self.last_sequence = then, seq
            event = self.session.feed(frame, then)
            if self.overlay and then - self.preview_at >= 135 and self.session.state is not State.PROCESSING:
                self.preview_at = then
                try:
                    if self.preview is None:
                        self.preview = HandLandmarkExtractor(video=True).__enter__()
                    detected = await asyncio.to_thread(self.preview.extract, scale_frame(frame, 640), timestamp_ms=then)
                    points = [{"side": hand.handedness, "points": hand.landmarks[:, :2].tolist()}
                              for hand in detected.detections if np.isfinite(hand.landmarks[:, :2]).all()]
                except (RuntimeError, ValueError, cv2.error):
                    points = []
        await self.send({"type": "frame", "sequence": seq, "landmarks": points})
        self.submit(event)

    async def receive(self) -> None:
        while self.open:
            message = await self.socket.receive()
            if message["type"] == "websocket.disconnect":
                break
            try:
                if message.get("bytes") is not None:
                    await self.frame(message["bytes"])
                elif message.get("text") is not None:
                    await self.command(message["text"])
            except (ValueError, TypeError, OverflowError, cv2.error) as error:
                await self.send({"type": "error", "message": str(error)})


@app.websocket("/ws/recognize")
async def recognize(socket: WebSocket):
    origin = socket.headers.get("origin")
    host = socket.headers.get("host", "")
    expected_origin = ("https" if socket.url.scheme == "wss" else "http") + "://" + host
    if origin and origin != expected_origin:
        await socket.close(code=1008)
        return
    if app.state.connections >= 3:
        await socket.close(code=1013)
        return
    app.state.connections += 1
    stream = BrowserSession(socket)
    try:
        await socket.accept()
        await stream.receive()
    except WebSocketDisconnect:
        pass
    finally:
        stream.open = False
        if stream.preview is not None:
            stream.preview.__exit__(None, None, None)
        if stream.pending is not None:
            await stream.pending
        app.state.connections -= 1


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(DIST / "index.html")


app.mount("/assets", StaticFiles(directory=DIST / "assets", check_dir=False), name="frontend-assets")
