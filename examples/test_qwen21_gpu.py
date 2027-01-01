"""Opt-in native INT8 tests. See docs/residency.md for prerequisites."""

import json
import os
from pathlib import Path
import tempfile
import threading
import unittest

from resident_session import Cancelled, ResidentSession


@unittest.skipUnless(
    os.getenv("MDIT_TEST_EXE") and os.getenv("MDIT_TEST_MODELS"),
    "Requires mDiT, CUDA weights and the Fun-Acc 4-step export",
)
class QwenGpuTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.output = Path(self.tmp.name)
        self.session = ResidentSession(
            os.environ["MDIT_TEST_EXE"], os.environ["MDIT_TEST_MODELS"], self.output
        )
        self.addCleanup(self.session.close)
        source = Path(__file__).with_name("qwen_image21_t2i_request.example.json")
        self.job = json.loads(source.read_text(encoding="utf-8"))
        self.job["params"].update(width=512, height=512, steps=4, seed=42)
        self.job["models"]["loras"] = [
            dict(path="loras/Qwen-Image-2.1-Fun-Acc-4Step.safetensors", strength=1)
        ]

    def test_base_40_step_replay(self):
        from PIL import Image

        self.job["models"]["loras"] = []
        self.job["params"].update(width=768, height=768, steps=40, seed=42)
        # Compare decoded pixels, since metadata contains variable timings.
        first = None
        for _ in range(4):
            result = self.session.generate(self.job)
            with Image.open(self.output / result["filename"]) as image:
                pixels = image.convert("RGB").tobytes()
            if first is None:
                first = pixels
            else:
                self.assertTrue(pixels == first, "40-step replay changed pixels")

    def test_partial_qkv_tile(self):
        from PIL import Image

        # 33 x 33 tokens leave a partial 256-row tile and a partial scale buffer.
        self.job["models"]["loras"] = []
        self.job["params"].update(width=528, height=528, steps=2)
        pixels = []
        for mode in ("dit_resident", "stage_partitioned"):
            self.job["residency"] = mode
            result = self.session.generate(self.job)
            with Image.open(self.output / result["filename"]) as image:
                self.assertEqual(image.size, (528, 528))
                pixels.append(image.convert("RGB").tobytes())
        self.assertTrue(pixels[0] == pixels[1], "partial QKV tile changed pixels")

    def test_seed_and_warm_schedule(self):
        from PIL import Image

        def pixels(seed):
            self.job["params"]["seed"] = seed
            result = self.session.generate(self.job)
            with Image.open(self.output / result["filename"]) as im:
                self.assertEqual(im.size, (512, 512))
                return im.convert("RGB").tobytes()

        first = pixels(42)
        # An XOR of high and low words previously mapped both seeds to 42.
        self.assertNotEqual(first, pixels((1 << 32) + 43))
        self.assertEqual(first, pixels(42))
        self.job["params"]["steps"] = 6
        with self.assertRaisesRegex(RuntimeError, "Fun-Acc"):
            self.session.generate(self.job)
        self.assertIsNone(self.session.key)

    def test_cancel_and_retry(self):
        flag = threading.Event()

        def stop(event, data):
            if event == "progress" and data.get("stage") == "denoise":
                flag.set()

        with self.assertRaises(Cancelled):
            self.session.generate(self.job, cancel=flag, progress=stop)
        self.assertTrue(flag.is_set())
        self.assertIsNone(self.session.child)
        result = self.session.generate(self.job)
        self.assertTrue((self.output / result["filename"]).is_file())
        self.session.unload()
        self.assertIsNone(self.session.key)
