"""No GPU or weights needed. Run unittest discover -s examples."""

from copy import deepcopy
import threading
import unittest
from unittest.mock import Mock

from resident_session import Cancelled, ResidentSession


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.s = ResidentSession("mdit", "models", "output")
        self.s._start = Mock()
        self.s._stream = Mock(return_value={"filename": "image.png"})
        self.s._post = Mock()
        self.s.child = Mock()
        self.s.child.poll.return_value = None
        self.job = dict(
            recipe="qwen_image21/t2i",
            residency="dit_resident",
            models={"loras": [{"path": "loras/test.safetensors", "strength": 1}]},
            params={"seed": 42, "prompt": "blue vase", "width": 512},
        )
        self.addCleanup(self.s.close)

    def test_changed_inputs_reuse_loaded_model(self):
        self.s.generate(self.job)
        self.job["params"].update(seed=43, prompt="red car", width=768)
        self.s.generate(self.job)
        self.assertEqual(self.s._stream.call_count, 2)
        self.assertEqual(self.s._post.call_count, 1)

    def test_switch_releases_before_load(self):
        second = deepcopy(self.job)
        self.s.generate(self.job)
        for change in ("strength", "recipe", "residency"):
            if change == "strength":
                second["models"]["loras"][0]["strength"] = 0.75
            elif change == "recipe":
                second["recipe"] = "qwen_image21/i2i"
            else:
                second["residency"] = "stage_partitioned"
            self.s._post.reset_mock()
            self.s.generate(second)
            self.assertEqual(
                [call.args[0] for call in self.s._post.call_args_list],
                ["recipes/unload", "recipes/load"],
            )

    def test_failure_invalidates_session(self):
        self.s.generate(self.job)
        child = self.s.child
        self.s._stream.side_effect = RuntimeError("failed")
        with self.assertRaises(RuntimeError):
            self.s.generate(self.job)
        child.terminate.assert_called_once()
        self.assertIsNone(self.s.key)
        self.assertIsNone(self.s.child)

    def test_cancel_before_load(self):
        flag = threading.Event()
        flag.set()
        with self.assertRaises(Cancelled):
            self.s.generate(self.job, cancel=flag)
        self.s._post.assert_not_called()

    def test_cancel_during_load(self):
        flag = threading.Event()
        released = threading.Event()
        self.s.child.terminate.side_effect = released.set

        def blocking_load(*args):
            flag.set()
            self.assertTrue(released.wait(2))

        self.s._post.side_effect = blocking_load
        with self.assertRaises(Cancelled):
            self.s.generate(self.job, cancel=flag)
        self.assertTrue(released.is_set())
        self.s._stream.assert_not_called()
        self.assertIsNone(self.s.key)
        self.assertIsNone(self.s.child)

    def test_cancel_stream_invalidates_cache(self):
        self.s._stream.side_effect = Cancelled()
        with self.assertRaises(Cancelled):
            self.s.generate(self.job)
        self.assertIsNone(self.s.key)
        self.assertIsNone(self.s.child)

    def test_bounded_log(self):
        import io

        self.s._drain(io.BytesIO(b"old\n" + b"new\n" * 200))
        self.assertEqual(self.s.log, "new\n" * 128)

    def test_explicit_release_is_idempotent(self):
        self.s.generate(self.job)
        self.s._post.reset_mock()
        self.s.unload()
        self.s.unload()
        self.s._post.assert_called_once_with("recipes/unload", {})


if __name__ == "__main__":
    unittest.main()
