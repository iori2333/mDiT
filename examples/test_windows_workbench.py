"""Desktop-only regression checks, with no GPU or model dependencies."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

try:
    import windows_workbench as ui
except ModuleNotFoundError as exc:
    if exc.name not in {"tkinter", "_tkinter", "PIL"}:
        raise
    raise unittest.SkipTest("Optional desktop dependencies unavailable") from exc


class DesktopTests(unittest.TestCase):
    def test_adaptive_residency(self):
        for model in ui.models.values():
            self.assertEqual(ui.residency(model, 8192), "stage_partitioned")
            self.assertEqual(ui.residency(model, 10240), "dit_resident")
            full = model in ("MOSS", "FLUX3-Klein")
            for free in (12288, 16384):
                self.assertEqual(
                    ui.residency(model, free),
                    "all_resident" if full else "dit_resident",
                )

    def test_current_model_does_not_count_against_itself(self):
        job = dict(recipe="test", models={}, residency="dit_resident")
        session = Mock(key=json.dumps(job))
        with patch.object(ui.subprocess, "check_output") as query:
            self.assertEqual(ui.choose_mode("Qwen21", session, job), "dit_resident")
            query.assert_not_called()

    def test_gallery_output_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "gallery"
            (root / "run").mkdir(parents=True)
            with patch.object(ui, "O", root):
                for name in ("one.png", "run/one.png"):
                    (root / name).touch()
                    self.assertEqual(ui.output_path(name), (root / name).resolve())
                (root.parent / "outside.png").touch()
                for name in ("../outside.png", str(root / "one.png"), "one.png:alt"):
                    with self.assertRaises(ValueError):
                        ui.output_path(name)

    def test_reference_replay(self):
        with tempfile.TemporaryDirectory() as root:
            src = Path(root) / "external.png"
            dst = Path(root) / "gallery"
            dst.mkdir()
            src.write_bytes(b"image")
            with patch.object(ui, "O", dst):
                ref = ui.gallery_ref(src)
                self.assertEqual(ui.gallery_ref(src), ref)
                src.unlink()
                cached = dst / ref.removeprefix("output:")
                self.assertEqual(cached.read_bytes(), b"image")
                cached.write_bytes(b"changed")
                src.write_bytes(b"image")
                with self.assertRaises(ValueError):
                    ui.gallery_ref(src)

    def test_renamed_adapter(self):
        with tempfile.TemporaryDirectory() as root, patch.object(ui, "L", Path(root)):
            f = Path(root) / "adapter.safetensors"
            header = b'{"__metadata__":{"format":"qwenimage21_extracted_prefused_v1"}}'
            f.write_bytes(len(header).to_bytes(8, "little") + header)
            self.assertTrue(ui.pdd(f.name))
