"""Single-owner desktop client for mDiT. Requires websocket-client >= 1.6.

Use from a serial worker, never the GUI event loop. A session owns one loopback
server; it never cancels or unloads another Studio instance's active recipe.
"""

import json
import os
from pathlib import Path
import re
import subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import threading
import time
import urllib.error
import urllib.request
import uuid

import websocket


class Cancelled(Exception):
    pass


def load_spec(request):
    """Parameters like seed, size and prompt don't change model identity."""
    return {k: request[k] for k in ("recipe", "models", "residency")}


class ResidentSession:
    def __init__(self, executable, models, output):
        self.exe = Path(executable).resolve()
        self.models = Path(models).resolve()
        self.output = Path(output).resolve()
        self.child = None
        self.key = None
        self._lines = deque(maxlen=128)
        self._reader = None
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _start(self):
        if self.child and self.child.poll() is None:
            return
        self.close()
        self.output.mkdir(parents=True, exist_ok=True)
        self._lines.clear()
        self.child = subprocess.Popen(
            [
                str(self.exe),
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--models-dir",
                str(self.models),
                "--output-dir",
                str(self.output),
            ],
            cwd=self.exe.parent,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._reader = threading.Thread(
            target=self._drain, args=(self.child.stdout,), daemon=True
        )
        self._reader.start()
        deadline = time.monotonic() + 30
        while self.child.poll() is None and time.monotonic() < deadline:
            match = re.search(r"listening on http://127\.0\.0\.1:([1-9]\d*) ", self.log)
            if match:
                self.address = "127.0.0.1:" + match[1]
                return
            time.sleep(0.05)
        raise RuntimeError(f"mDiT failed to start. {self.log}")

    def _drain(self, stream):
        with stream:
            for line in iter(lambda: stream.readline(8192), b""):
                self._lines.append(line.decode(errors="replace"))

    @property
    def log(self):
        return "".join(self._lines.copy())

    def _post(self, route, data):
        req = urllib.request.Request(
            f"http://{self.address}/v1/{route}",
            json.dumps(data).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            with self.http.open(
                req, timeout=3 if route == "cancel_all" else 300
            ) as response:
                return json.load(response)
        except urllib.error.HTTPError as err:
            raise RuntimeError(err.read().decode(errors="replace")[:1024]) from err

    def unload(self):
        if self.child and self.child.poll() is None and self.key is not None:
            try:
                self._post("recipes/unload", {})
            except Exception:
                self.close()
                raise
        self.key = None

    def close(self):
        self.key = None
        if self.child:
            if self.child.poll() is None:
                self.child.terminate()
                try:
                    self.child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.child.kill()
                    self.child.wait()
            self.child = None

        if self._reader:
            self._reader.join(timeout=2)
            self._reader = None

    def _load(self, spec, cancel):
        if cancel is None:
            self._post("recipes/load", spec)
            return
        # The server cannot cancel a blocking recipe load. Closing our own
        # child also wakes the pending HTTP read before the worker exits.
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(self._post, "recipes/load", spec)
            while not pending.done():
                if cancel.wait(0.05):
                    self.close()
                    raise Cancelled()
            pending.result()

    def generate(self, request, *, cancel=None, progress=None):
        """Return the server result, including filename and stage timings."""
        spec = load_spec(request)
        key = json.dumps(spec, sort_keys=True, allow_nan=False)
        if cancel and cancel.is_set():
            raise Cancelled()
        try:
            self._start()
            if key != self.key:
                self.unload()
                self._load(spec, cancel)
                self.key = key
            if cancel and cancel.is_set():
                raise Cancelled()
            return self._stream(request, cancel, progress)
        except Cancelled:
            self.close()
            raise
        except Exception:
            # A failed load, CUDA error or broken transport must not leave a
            # stale key or a partially allocated recipe in the next request.
            self.close()
            raise

    def _stream(self, request, cancel, progress):
        token = uuid.uuid4().hex
        data = json.dumps(
            dict(
                type="generate",
                id=token,
                recipe=request["recipe"],
                params=request["params"],
                save_name="auto",
                return_base64=False,
            ),
            ensure_ascii=False,
            allow_nan=False,
        )
        if len(data.encode()) >= 64 * 1024 * 1024:
            raise ValueError("The request exceeds the 64 MiB WebSocket limit")
        ws = websocket.create_connection(
            f"ws://{self.address}/v1/ws", timeout=10, http_no_proxy=["127.0.0.1"]
        )
        try:
            ws.send(data)
            ws.settimeout(0.5)
            cancelling = None
            while True:
                if cancel and cancel.is_set() and cancelling is None:
                    try:
                        self._post("cancel_all", {})
                    except Exception as exc:
                        raise Cancelled() from exc
                    cancelling = time.monotonic()
                if cancelling and time.monotonic() - cancelling > 10:
                    self.close()
                    raise Cancelled()
                try:
                    msg = json.loads(ws.recv())
                except websocket.WebSocketTimeoutException:
                    continue
                if msg.get("id") != token:
                    continue
                if cancelling and (
                    msg.get("type") == "error"
                    or msg.get("event") in ("error", "result")
                ):
                    raise Cancelled()
                if msg.get("type") == "error":
                    raise RuntimeError(str(msg))
                if msg.get("type") != "generate_event":
                    continue
                event, body = msg["event"], msg["data"]
                if event == "result":
                    return body
                if event == "cancelled":
                    raise Cancelled()
                if event == "error":
                    raise RuntimeError(str(body))
                if progress:
                    progress(event, body)
        finally:
            ws.close()
