"""HTTP regressions for session-controller and session-radix-cache integration.

Each case guards a distinct externally visible contract.  In particular, the
negative mismatched-ID case and the radix-native-only case prevent the two
routing/validation regressions that normal session-controller happy paths do
not exercise.
"""

import os
import re
import tempfile
import time
import unittest

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=95, stage="base-b", runner_config="1-gpu-small")


class TestSessionRadixCacheIntegration(CustomTestCase):
    """Exercise the patched HTTP boundary with a session-radix-cache server."""

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls._stdout = tempfile.NamedTemporaryFile(mode="w+", delete=False)
        cls._stderr = tempfile.NamedTemporaryFile(mode="w+", delete=False)
        cls.process = popen_launch_server(
            DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--attention-backend",
                "triton",
                "--disable-cuda-graph",
                "--cuda-graph-backend-prefill=disabled",
                "--enable-session-radix-cache",
                "--radix-eviction-policy",
                "priority",
            ],
            env={"SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK": "1"},
            return_stdout_stderr=(cls._stdout, cls._stderr),
        )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "process") and cls.process:
            kill_process_tree(cls.process.pid)
        for stream in (getattr(cls, "_stdout", None), getattr(cls, "_stderr", None)):
            if stream is not None:
                name = stream.name
                stream.close()
                if os.path.exists(name):
                    os.unlink(name)

    def setUp(self):
        deadline = time.monotonic() + 15
        while True:
            response = requests.post(self.base_url + "/flush_cache", timeout=30)
            if response.status_code == 200:
                return
            if time.monotonic() >= deadline:
                self.fail(response.text)
            time.sleep(0.1)

    def open_session(self):
        response = requests.post(
            self.base_url + "/open_session",
            json={"capacity_of_str_len": 4096},
            timeout=30,
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def generate(self, *, text, session_id=None, session_params=None):
        payload = {
            "text": text,
            "sampling_params": {"temperature": 0, "max_new_tokens": 2},
        }
        if session_id is not None:
            payload["session_id"] = session_id
        if session_params is not None:
            payload["session_params"] = session_params
        return requests.post(self.base_url + "/generate", json=payload, timeout=60)

    def close_session(self, session_id):
        response = requests.post(
            self.base_url + "/close_session",
            json={"session_id": session_id},
            timeout=30,
        )
        self.assertEqual(response.status_code, 200, response.text)

    @staticmethod
    def request_id(response):
        return response.json()["meta_info"]["id"]

    def release_stats_after(self, session_id):
        """Read the structured release log emitted by the engine owning tree_cache.

        ``session_radix_stats()`` is engine-local.  The HTTP boundary exposes
        its per-close ``last_release_indexed`` / ``released_nodes`` values in
        this stable log record, so this E2E test never reaches into a server
        implementation object.
        """
        pattern = re.compile(
            rf"release_session {re.escape(session_id)}: indexed (\d+) leaves, freed (\d+) nodes"
        )
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            self._stdout.flush()
            self._stderr.flush()
            for stream in (self._stdout, self._stderr):
                # Use a separate read handle: seeking the handle used by the
                # server-output thread would move its write cursor and corrupt
                # subsequent log capture.
                with open(stream.name) as captured:
                    match = pattern.search(captured.read())
                if match:
                    return {
                        "last_release_indexed": int(match.group(1)),
                        "released_nodes": int(match.group(2)),
                    }
            time.sleep(0.1)
        self.fail(f"missing release statistics for session {session_id}")

    def test_matching_ids_route_to_session_and_release_tagged_kv(self):
        """Matching IDs must use SessionController and tag KV for close."""
        session_id = self.open_session()
        try:
            first = self.generate(
                text="session radix matching identity first turn.",
                session_id=session_id,
                session_params={"id": session_id},
            )
            self.assertEqual(first.status_code, 200, first.text)
            continuation = self.generate(
                text="session radix matching identity continuation.",
                session_id=session_id,
                session_params={"id": session_id, "rid": self.request_id(first)},
            )
            self.assertEqual(continuation.status_code, 200, continuation.text)
        finally:
            self.close_session(session_id)
        stats = self.release_stats_after(session_id)
        self.assertGreater(stats["last_release_indexed"], 0, stats)

    def test_different_ids_in_both_fields_are_rejected(self):
        """A future diff removing the mismatch validation is red, not merely 200-path tests."""
        session_id = self.open_session()
        other_session_id = self.open_session()
        try:
            response = self.generate(
                text="session radix mismatched identity fields.",
                session_id=session_id,
                session_params={"id": other_session_id},
            )
            self.assertNotEqual(response.status_code, 200, response.text)
            self.assertIn("session_id must match session_params.id", response.text)
        finally:
            self.close_session(session_id)
            self.close_session(other_session_id)

    def test_radix_native_top_level_session_id_still_works_without_session_params(self):
        """Routing top-level-only requests into SessionController makes this legacy path red."""
        radix_native_id = "session-radix-native-regression"
        first = self.generate(
            text="session radix radix native prompt with enough tokens for radix reuse.",
            session_id=radix_native_id,
        )
        self.assertEqual(first.status_code, 200, first.text)
        second = self.generate(
            text="session radix radix native prompt with enough tokens for radix reuse.",
            session_id=radix_native_id,
        )
        self.assertEqual(second.status_code, 200, second.text)
        self.assertGreater(second.json()["meta_info"]["cached_tokens"], 0)





if __name__ == "__main__":
    unittest.main()
