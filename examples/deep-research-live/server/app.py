"""FastAPI app for the Deep Research Live demo.

``GET /`` serves ``static/index.html``; ``static/`` is mounted at ``/static``.
``WS /ws`` accepts ``{"type":"start","question":...}`` and drives one research
run via :func:`server.runner.run_research`, streaming wire events back over the
socket with ``ws.send_json``. CORS is unnecessary (same origin).

See PROTOCOL.md section 3 (``server/app.py``).
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from server.config import settings
from server.runner import run_research

# .../examples/deep-research-live/  (this file is .../server/app.py)
_BASE_DIR = Path(__file__).resolve().parent.parent
_STATIC_DIR = _BASE_DIR / "static"
_INDEX_HTML = _STATIC_DIR / "index.html"

app = FastAPI(title="Deep Research Live")

# Mount the static assets (the front-end bundle) at /static.
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    """Serve the single-page front-end."""
    return FileResponse(str(_INDEX_HTML))


@app.websocket("/ws")
async def ws(websocket: WebSocket) -> None:
    """Handle one research session over a WebSocket.

    Waits for a ``{"type":"start","question":...}`` message and drives the run,
    streaming wire events back via ``websocket.send_json``. Ignores any other
    message types. Disconnects are swallowed quietly.
    """
    await websocket.accept()
    try:
        while True:
            message = await websocket.receive_json()
            if not isinstance(message, dict) or message.get("type") != "start":
                continue
            question = str(message.get("question") or "").strip()
            if not question:
                await websocket.send_json(
                    {"type": "error", "message": "Please provide a research question."}
                )
                continue
            await run_research(question, settings, send=websocket.send_json)
    except WebSocketDisconnect:
        return
    except Exception:
        # Best-effort error notice; the socket may already be gone.
        try:
            await websocket.send_json(
                {"type": "error", "message": "The research session ended unexpectedly."}
            )
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port)
