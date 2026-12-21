"""Lightweight stdlib HTTP + SSE API server for mdit static inference recipes."""

from __future__ import annotations

import base64
import io
import json
import queue
import secrets
import threading
import time
import uuid
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image

from . import _native
from .tokenizer import Krea2Tokenizer


@dataclass
class GenerateParams:
    prompt: str
    negative_prompt: str = ""
    width: int = 3840
    height: int = 2160
    steps: int = 8
    cfg_scale: float = 1.0
    shift: float = 1.15
    seed: int | None = None
    vae_tile_size: int = 64
    vae_tile_overlap: int = 8
    use_cuda_graph: bool = True
    stream: bool = True
    image_format: str = "png"
    png_compress: int = 1
    jpeg_quality: int = 95
    return_base64: bool = True
    save_name: str | None = None

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> GenerateParams:
        if not isinstance(data, dict):
            raise ValueError("Request body must be a JSON object.")
        prompt = data.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("'prompt' must be a non-empty string.")

        negative_prompt = data.get("negative_prompt", "")
        if negative_prompt is None:
            negative_prompt = ""
        if not isinstance(negative_prompt, str):
            raise ValueError("'negative_prompt' must be a string.")

        width = int(data.get("width", 3840))
        height = int(data.get("height", 2160))
        if width <= 0 or height <= 0 or (width % 16) != 0 or (height % 16) != 0:
            raise ValueError("'width' and 'height' must be positive multiples of 16.")

        steps = int(data.get("steps", 8))
        if steps <= 0:
            raise ValueError("'steps' must be > 0.")

        cfg_scale = float(data.get("cfg_scale", 1.0))
        shift = float(data.get("shift", 1.15))
        raw_seed = data.get("seed")
        seed = None if raw_seed is None else (int(raw_seed) & 0xFFFFFFFFFFFFFFFF)

        vae_tile_size = int(data.get("vae_tile_size", 64))
        vae_tile_overlap = int(data.get("vae_tile_overlap", 8))
        if vae_tile_size <= 0 or vae_tile_overlap < 0 or vae_tile_overlap >= vae_tile_size:
            raise ValueError("Invalid 'vae_tile_size' / 'vae_tile_overlap'.")

        image_format = str(data.get("image_format", "png")).lower()
        if image_format not in ("png", "jpeg", "jpg", "webp"):
            raise ValueError("'image_format' must be one of: png, jpeg, webp.")

        save_name = data.get("save_name")
        if save_name is not None:
            if not isinstance(save_name, str) or "/" in save_name or "\\" in save_name or ".." in save_name:
                raise ValueError("'save_name' must be a plain filename without path separators.")

        return cls(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            steps=steps,
            cfg_scale=cfg_scale,
            shift=shift,
            seed=seed,
            vae_tile_size=vae_tile_size,
            vae_tile_overlap=vae_tile_overlap,
            use_cuda_graph=bool(data.get("use_cuda_graph", True)),
            stream=bool(data.get("stream", True)),
            image_format="jpeg" if image_format == "jpg" else image_format,
            png_compress=int(data.get("png_compress", 1)),
            jpeg_quality=int(data.get("jpeg_quality", 95)),
            return_base64=bool(data.get("return_base64", True)),
            save_name=save_name,
        )


def build_krea2_request(
    tok: Krea2Tokenizer,
    params: GenerateParams,
) -> tuple[_native.Krea2T2I4KRequest, int]:
    """Pack all per-generation parameters into a single C++ Krea2T2I4KRequest."""
    seed = params.seed if params.seed is not None else secrets.randbits(63)
    pos_ids, pos_strip = tok.encode_krea2(params.prompt)

    req = _native.Krea2T2I4KRequest()
    req.positive_token_ids = pos_ids
    req.positive_strip_prefix = pos_strip

    if abs(params.cfg_scale - 1.0) > 1e-5:
        neg_ids, neg_strip = tok.encode_krea2(params.negative_prompt)
        req.negative_token_ids = neg_ids
        req.negative_strip_prefix = neg_strip

    req.width = params.width
    req.height = params.height
    req.steps = params.steps
    req.cfg_scale = params.cfg_scale
    req.shift = params.shift
    req.seed = seed
    req.vae_tile_size = params.vae_tile_size
    req.vae_tile_overlap = params.vae_tile_overlap
    req.use_cuda_graph = params.use_cuda_graph
    return req, seed


def _encode_image_bytes(
    rgb_u8: bytes,
    width: int,
    height: int,
    image_format: str,
    png_compress: int,
    jpeg_quality: int,
) -> tuple[bytes, str]:
    img = Image.frombytes("RGB", (width, height), rgb_u8)
    buf = io.BytesIO()
    if image_format == "png":
        img.save(buf, format="PNG", compress_level=png_compress)
        return buf.getvalue(), "image/png"
    if image_format == "jpeg":
        img.save(buf, format="JPEG", quality=jpeg_quality)
        return buf.getvalue(), "image/jpeg"
    img.save(buf, format="WEBP", quality=jpeg_quality)
    return buf.getvalue(), "image/webp"


class Krea2RecipeService:
    """Thread-safe holder around a resident Krea2T2I4KRecipe."""

    def __init__(
        self,
        *,
        device_id: int,
        qwen3vl_path: str,
        dit_path: str,
        vae_path: str,
        loras: list[tuple[str, float]],
        residency: str,
        output_dir: Path | None = None,
    ) -> None:
        self.recipe_name = "krea2/t2i_4k"
        self.device_id = device_id
        self.residency = residency
        self.qwen3vl_path = qwen3vl_path
        self.dit_path = dit_path
        self.vae_path = vae_path
        self.loras = loras
        self.output_dir = output_dir.resolve() if output_dir else None
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        self.tokenizer = Krea2Tokenizer()
        self.recipe = _native.Krea2T2I4KRecipe(
            device_id=device_id,
            qwen3vl_path=qwen3vl_path,
            dit_path=dit_path,
            vae_path=vae_path,
            loras=loras,
            residency=residency,
        )
        self._gpu_lock = threading.Lock()
        self._active_requests = 0
        self._state_lock = threading.Lock()

    def info(self) -> dict[str, Any]:
        with self._state_lock:
            busy = self._active_requests > 0
            pending = self._active_requests
        return {
            "status": "ok",
            "recipe": self.recipe_name,
            "device": self.device_id,
            "residency": self.residency,
            "startup_load_ms": round(self.recipe.startup_load_ms, 2),
            "busy": busy,
            "active_requests": pending,
            "models": {
                "text_encoder": Path(self.qwen3vl_path).name,
                "dit": Path(self.dit_path).name,
                "vae": Path(self.vae_path).name,
            },
            "loras": [
                {"name": Path(p).name, "strength": s} for p, s in self.loras
            ],
        }

    def run_request(
        self,
        request_id: str,
        params: GenerateParams,
        emit: Any,
    ) -> dict[str, Any]:
        with self._state_lock:
            self._active_requests += 1
        try:
            if self._gpu_lock.locked():
                emit("queued", {"request_id": request_id})

            with self._gpu_lock:
                req, seed = build_krea2_request(self.tokenizer, params)
                emit(
                    "started",
                    {
                        "request_id": request_id,
                        "width": params.width,
                        "height": params.height,
                        "steps": params.steps,
                        "cfg_scale": params.cfg_scale,
                        "shift": params.shift,
                        "seed": seed,
                        "positive_tokens": len(req.positive_token_ids) - req.positive_strip_prefix,
                        "negative_tokens": (
                            len(req.negative_token_ids) - req.negative_strip_prefix
                            if len(req.negative_token_ids) > 0
                            else 0
                        ),
                    },
                )

                def _on_progress(ev: dict[str, Any]) -> None:
                    payload = dict(ev)
                    payload["request_id"] = request_id
                    emit("progress", payload)

                res = self.recipe.generate(req, on_progress=_on_progress)

            t_enc0 = time.perf_counter()
            img_bytes, mime_type = _encode_image_bytes(
                res["rgb_u8"],
                res["width"],
                res["height"],
                params.image_format,
                params.png_compress,
                params.jpeg_quality,
            )
            encode_img_ms = (time.perf_counter() - t_enc0) * 1000.0

            saved_path: str | None = None
            if params.save_name and self.output_dir is not None:
                dest = (self.output_dir / params.save_name).resolve()
                if dest.parent != self.output_dir:
                    raise ValueError("Resolved save path escapes output directory.")
                dest.write_bytes(img_bytes)
                saved_path = str(dest)

            timings = dict(res["timings"])
            timings["image_encode_ms"] = encode_img_ms
            result_payload: dict[str, Any] = {
                "request_id": request_id,
                "width": res["width"],
                "height": res["height"],
                "seed": seed,
                "mime_type": mime_type,
                "image_bytes": len(img_bytes),
                "timings": timings,
            }
            if saved_path is not None:
                result_payload["saved_path"] = saved_path
            if params.return_base64:
                result_payload["image_base64"] = base64.b64encode(img_bytes).decode("ascii")
            return result_payload
        finally:
            with self._state_lock:
                self._active_requests -= 1


def _format_sse(event: str, payload: dict[str, Any]) -> bytes:
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {body}\n\n".encode("utf-8")


def create_server(
    service: Krea2RecipeService,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> ThreadingHTTPServer:
    class MditHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[mdit-server] {self.address_string()} - {fmt % args}", flush=True)

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Accept")

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path in ("/health", "/v1/recipe", "/v1/models"):
                self._send_json(HTTPStatus.OK, service.info())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {self.path}"})

        def do_POST(self) -> None:
            if self.path != "/v1/generate":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {self.path}"})
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                if content_len <= 0 or content_len > 16 * 1024 * 1024:
                    raise ValueError("Invalid Content-Length.")
                raw_body = self.rfile.read(content_len)
                data = json.loads(raw_body.decode("utf-8"))
                params = GenerateParams.from_json(data)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            request_id = uuid.uuid4().hex[:12]

            if not params.stream:
                try:
                    result = service.run_request(request_id, params, emit=lambda _e, _p: None)
                    self._send_json(HTTPStatus.OK, result)
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            # SSE streaming mode
            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            ev_queue: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()

            def _emit(event: str, payload: dict[str, Any]) -> None:
                ev_queue.put((event, payload))

            def _worker() -> None:
                try:
                    result = service.run_request(request_id, params, emit=_emit)
                    ev_queue.put(("result", result))
                except Exception as exc:
                    ev_queue.put(("error", {"request_id": request_id, "error": str(exc)}))
                finally:
                    ev_queue.put(None)

            worker = threading.Thread(target=_worker, daemon=True)
            worker.start()

            try:
                while True:
                    try:
                        item = ev_queue.get(timeout=15.0)
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        continue
                    if item is None:
                        break
                    ev_name, payload = item
                    self.wfile.write(_format_sse(ev_name, payload))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                worker.join(timeout=1.0)

    ThreadingHTTPServer.allow_reuse_address = True
    return ThreadingHTTPServer((host, port), MditHandler)
