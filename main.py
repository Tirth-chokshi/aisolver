import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError, field_validator


BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = BASE_DIR / "templates"

load_dotenv(BASE_DIR / ".env")

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.65"))

app = FastAPI(title="AI MCQ Practice Answerer")

COLOR_MAP = {
    "A": "red",
    "B": "blue",
    "C": "green",
    "D": "yellow",
}


class SolverResult(BaseModel):
    question: str = Field(default="")
    options: dict[str, str] = Field(default_factory=dict)
    answer: Literal["A", "B", "C", "D"]
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(default="")

    @field_validator("options")
    @classmethod
    def normalize_options(cls, value: dict[str, str]) -> dict[str, str]:
        normalized = {str(key).upper(): str(text) for key, text in value.items()}
        return {key: normalized.get(key, "") for key in ("A", "B", "C", "D")}


class DisplayState(BaseModel):
    status: Literal["waiting", "processing", "answer", "error"] = "waiting"
    answer: str | None = None
    color: str = "#111827"
    confidence: float | None = None
    message: str = "Waiting for a question"
    question: str | None = None
    reason: str | None = None


latest_state = DisplayState()


class DisplayHub:
    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._clients.add(websocket)
        await websocket.send_json(latest_state.model_dump())

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(websocket)

    async def broadcast(self, state: DisplayState) -> None:
        async with self._lock:
            clients = list(self._clients)

        stale_clients: list[WebSocket] = []
        for client in clients:
            try:
                await client.send_json(state.model_dump())
            except RuntimeError:
                stale_clients.append(client)

        if stale_clients:
            async with self._lock:
                for client in stale_clients:
                    self._clients.discard(client)


display_hub = DisplayHub()


def get_client() -> genai.Client:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GOOGLE_API_KEY is not configured. Add it to aisolver/.env or your environment.",
        )
    return genai.Client(api_key=api_key)


def order_points(points: np.ndarray) -> np.ndarray:
    pts = points.reshape(4, 2).astype("float32")
    rect = np.zeros((4, 2), dtype="float32")
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(sums)]
    rect[2] = pts[np.argmax(sums)]
    rect[1] = pts[np.argmin(diffs)]
    rect[3] = pts[np.argmax(diffs)]
    return rect


def four_point_transform(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    rect = order_points(points)
    top_left, top_right, bottom_right, bottom_left = rect

    width_a = np.linalg.norm(bottom_right - bottom_left)
    width_b = np.linalg.norm(top_right - top_left)
    max_width = int(max(width_a, width_b))

    height_a = np.linalg.norm(top_right - bottom_right)
    height_b = np.linalg.norm(top_left - bottom_left)
    max_height = int(max(height_a, height_b))

    destination = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype="float32",
    )
    matrix = cv2.getPerspectiveTransform(rect, destination)
    return cv2.warpPerspective(image, matrix, (max_width, max_height))


def crop_document_if_found(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    image_area = image.shape[0] * image.shape[1]

    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4 and cv2.contourArea(approx) > image_area * 0.2:
            return four_point_transform(image, approx)

    return image


def preprocess_image(image_bytes: bytes) -> tuple[bytes, str]:
    source = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(source, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="The uploaded file is not a readable image.")

    max_dimension = 1800
    height, width = image.shape[:2]
    scale = min(1.0, max_dimension / max(height, width))
    if scale < 1.0:
        image = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)

    image = crop_document_if_found(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=12)
    sharpened = cv2.addWeighted(denoised, 1.5, cv2.GaussianBlur(denoised, (0, 0), 2), -0.5, 0)
    thresholded = cv2.adaptiveThreshold(
        sharpened,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )

    ok, encoded = cv2.imencode(".jpg", thresholded, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise HTTPException(status_code=500, detail="Could not prepare image for AI reading.")

    return encoded.tobytes(), "image/jpeg"


def build_prompt() -> str:
    return """
You are solving a practice multiple-choice question from an image.

Tasks:
1. Read the image carefully and transcribe the question.
2. Extract options A, B, C, and D.
3. Solve the question. It may be math-heavy or reasoning-heavy.
4. Return only valid JSON. Do not wrap it in markdown.

JSON schema:
{
  "question": "clean question text",
  "options": {"A": "option text", "B": "option text", "C": "option text", "D": "option text"},
  "answer": "A or B or C or D",
  "confidence": 0.0,
  "reason": "short explanation"
}

Rules:
- If the image is unreadable, still return JSON with your best transcription and confidence below 0.65.
- If more than one answer seems possible, choose the best answer but lower confidence.
- The answer field must be exactly one of A, B, C, or D.
""".strip()


def extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def solve_with_gemini(image_bytes: bytes, mime_type: str) -> SolverResult:
    client = get_client()
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[
            build_prompt(),
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
        ],
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
        ),
    )

    if not response.text:
        raise HTTPException(status_code=502, detail="Gemini returned an empty response.")

    try:
        payload = extract_json(response.text)
        return SolverResult.model_validate(payload)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise HTTPException(status_code=502, detail=f"Gemini returned invalid solver JSON: {exc}") from exc


def answer_state(result: SolverResult) -> DisplayState:
    answer = result.answer.upper()
    color_name = COLOR_MAP[answer]
    return DisplayState(
        status="answer",
        answer=answer,
        color=color_name,
        confidence=result.confidence,
        message=f"Answer {answer}",
        question=result.question,
        reason=result.reason,
    )


def neutral_state(message: str, result: SolverResult | None = None) -> DisplayState:
    return DisplayState(
        status="error",
        answer=result.answer if result else None,
        color="#111827",
        confidence=result.confidence if result else None,
        message=message,
        question=result.question if result else None,
        reason=result.reason if result else None,
    )


@app.get("/")
async def home() -> RedirectResponse:
    return RedirectResponse(url="/capture")


@app.get("/capture")
async def capture_page() -> FileResponse:
    return FileResponse(TEMPLATE_DIR / "capture.html")


@app.get("/display")
async def display_page() -> FileResponse:
    return FileResponse(TEMPLATE_DIR / "display.html")


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "ok": True,
        "model": MODEL_NAME,
        "has_google_api_key": bool(os.getenv("GOOGLE_API_KEY")),
        "min_confidence": MIN_CONFIDENCE,
    }


@app.post("/reset")
async def reset_display() -> dict[str, Any]:
    global latest_state
    latest_state = DisplayState(
        status="waiting",
        color="#111827",
        message="Preparing next capture...",
        confidence=None,
        question=None,
        reason=None,
    )
    await display_hub.broadcast(latest_state)
    return {"ok": True}


@app.post("/solve")
async def solve(file: UploadFile = File(...)) -> JSONResponse:
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload an image file.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")

    global latest_state
    # Broadcast processing state immediately so the screen turns grey
    latest_state = DisplayState(
        status="processing",
        color="grey",
        message="Solving question...",
        confidence=None,
        question=None,
        reason=None,
    )
    await display_hub.broadcast(latest_state)

    try:
        processed, mime_type = preprocess_image(raw)
        result = solve_with_gemini(processed, mime_type)

        if result.confidence < MIN_CONFIDENCE:
            latest_state = neutral_state(
                f"Low confidence ({result.confidence:.2f}). Retake a clearer photo.",
                result,
            )
        else:
            latest_state = answer_state(result)
    except Exception as e:
        latest_state = DisplayState(
            status="error",
            color="#111827",
            message=f"Error: {str(e)}",
            confidence=None,
            question=None,
            reason=None,
        )
        await display_hub.broadcast(latest_state)
        raise

    await display_hub.broadcast(latest_state)
    return JSONResponse(
        {
            "display": latest_state.model_dump(),
            "result": result.model_dump() if 'result' in locals() else None,
            "color_map": COLOR_MAP,
        }
    )


@app.websocket("/ws/display")
async def display_socket(websocket: WebSocket) -> None:
    await display_hub.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        await display_hub.disconnect(websocket)


if __name__ == "__main__":
    import uvicorn
    import socket

    def get_local_ip():
        try:
            # Create a dummy socket connection to get local IP
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except Exception:
            return "127.0.0.1"

    local_ip = get_local_ip()
    print("\n" + "="*60)
    print("           AI MCQ SIGNAL SERVER STARTED")
    print("="*60)
    print(f"Server runs on http://0.0.0.0:8000")
    print(f"1. Open display on Linux Mint PC:  http://{local_ip}:8000/display")
    print(f"2. Open capture on Mobile Phone:   http://{local_ip}:8000/capture")
    print("="*60 + "\n")

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
