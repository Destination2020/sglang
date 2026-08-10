"""CPU regressions for session-radix-cache tagging and release."""

import unittest
from array import array
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import torch

from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.evict_policy import PriorityStrategy
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestSessionRadixCache(CustomTestCase):
    def setUp(self):
        dtype = torch.float16
        kv = MHATokenToKVPool(
            size=64,
            page_size=1,
            dtype=dtype,
            head_num=2,
            head_dim=8,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        allocator = TokenToKVPoolAllocator(
            size=64, dtype=dtype, device="cpu", kvcache=kv, need_sort=False
        )
        req_to_token_pool = ReqToTokenPool(
            size=8, max_context_len=1024, device="cpu", enable_memory_saver=False
        )
        self.cache = RadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=req_to_token_pool,
                token_to_kv_pool_allocator=allocator,
                page_size=1,
                eviction_policy="lru",
                enable_kv_cache_events=False,
                enable_session_radix_cache=True,
            )
        )

    def _insert(self, toks, rid=None):
        idx = self.cache.token_to_kv_pool_allocator.alloc(len(toks))
        self.cache.insert(
            InsertParams(
                key=RadixKey(array("q", toks)), value=idx.to(torch.int64)
            )
        )

    def _tag(self, toks, sid):
        self.cache._tag_session_leaf(
            SimpleNamespace(session_id=sid),
            RadixKey(array("q", toks)),
            node=self._leaf(toks),
        )

    def _cached(self, toks):
        return int(
            self.cache.match_prefix(
                MatchPrefixParams(key=RadixKey(array("q", toks)))
            ).device_indices.numel()
        )

    def _leaf(self, toks):
        return self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", toks)))
        ).last_device_node

    def test_tag_with_known_node_skips_match_prefix(self):
        self._insert([1, 2, 3, 4])
        leaf = self._leaf([1, 2, 3, 4])
        orig_match_prefix = self.cache.match_prefix

        def fail_match_prefix(_params):
            raise AssertionError("match_prefix should not run when node is supplied")

        self.cache.match_prefix = fail_match_prefix
        try:
            self.cache._tag_session_leaf(
                SimpleNamespace(session_id="S"),
                RadixKey(array("q", [1, 2, 3, 4])),
                node=leaf,
            )
        finally:
            self.cache.match_prefix = orig_match_prefix
        self.assertEqual(getattr(leaf, "session_ids", None), {"S"})
        self.assertIn(leaf, self.cache._session_leaves["S"])

    def test_disabled_cache_does_not_tag_session_kv(self):
        self.cache.enable_session_radix_cache = False
        self._insert([1, 2, 3, 4])
        self._tag([1, 2, 3, 4], "S")
        self.assertIsNone(getattr(self._leaf([1, 2, 3, 4]), "session_ids", None))

    def test_shared_prefix_frees_only_unique_tail(self):
        # A/B share prefix [1,2]; close(A) frees only A's tail, B + shared stay.
        self._insert([1, 2, 3, 4])
        self._tag([1, 2, 3, 4], "A")
        self._insert([1, 2, 5, 6])
        self._tag([1, 2, 5, 6], "B")
        self.assertGreater(self.cache.release_radix_session("A"), 0)
        self.assertEqual(self._cached([1, 2, 3, 4]), 2)  # only shared [1,2] left
        self.assertEqual(self._cached([1, 2, 5, 6]), 4)  # B intact

    def test_same_leaf_freed_only_on_last_holder(self):
        # Identical content -> one leaf held by {A,B}; freed only on last close.
        self._insert([1, 2, 3, 4])
        self._tag([1, 2, 3, 4], "A")
        self._insert([1, 2, 3, 4])
        self._tag([1, 2, 3, 4], "B")
        self.assertEqual(
            getattr(self._leaf([1, 2, 3, 4]), "session_ids", None), {"A", "B"}
        )
        self.assertEqual(self.cache.release_radix_session("A"), 0)  # B still holds
        self.assertEqual(self._cached([1, 2, 3, 4]), 4)
        self.assertEqual(self.cache.release_radix_session("B"), 1)  # last holder frees
        self.assertEqual(self._cached([1, 2, 3, 4]), 0)

    def test_legacy_release_does_not_release_radix_session(self):
        self._insert([1, 2, 3, 4])
        self._tag([1, 2, 3, 4], "S")
        self.cache.release_session("S")
        self.assertEqual(self._cached([1, 2, 3, 4]), 4)
        self.assertEqual(self.cache.release_radix_session("S"), 1)

    def test_tag_is_lru_neutral_not_pinned(self):
        # The tag must add no lock/pin: a tagged, never-closed node is evictable.
        self._insert([1, 2, 3, 4])
        self._tag([1, 2, 3, 4], "S")
        leaf = self._leaf([1, 2, 3, 4])
        self.assertEqual(leaf.lock_ref, 0)
        self.assertEqual(self.cache.protected_size(), 0)
        self.assertIn(leaf, self.cache.evictable_leaves)
        self.cache.evict(EvictParams(num_tokens=4))  # LRU reclaims it while open
        self.assertEqual(self._cached([1, 2, 3, 4]), 0)
        self.assertNotIn("S", self.cache._session_leaves)
        self.assertEqual(
            self.cache.release_radix_session("S"), 0
        )  # late close is a no-op

    def test_close_tombstone_blocks_late_finish(self):
        self._insert([1, 2, 3, 4])
        self._tag([1, 2, 3, 4], "S")
        self.assertEqual(self.cache.release_radix_session("S"), 1)

        self._insert([5, 6, 7, 8])
        self._tag([5, 6, 7, 8], "S")  # simulates a finish racing after close
        self.assertIsNone(getattr(self._leaf([5, 6, 7, 8]), "session_ids", None))

    def test_tombstoned_shared_holder_cannot_retag_after_last_holder_close(self):
        self._insert([1, 2, 3, 4])
        self._tag([1, 2, 3, 4], "A")
        self._tag([1, 2, 3, 4], "B")

        self.assertEqual(self.cache.release_radix_session("B"), 0)
        self.assertEqual(getattr(self._leaf([1, 2, 3, 4]), "session_ids", None), {"A"})
        self.assertEqual(self.cache.release_radix_session("A"), 1)

        self._insert([5, 6, 7, 8])
        self._tag([5, 6, 7, 8], "B")
        self.assertIsNone(getattr(self._leaf([5, 6, 7, 8]), "session_ids", None))

    def test_untagged_request_does_not_advance_tag_counter(self):
        """``tagged_leaves`` rises only for requests that carry a session id.

        Guards both branches of ``_tag_session_leaf``'s sid check. The
        sid-is-None branch is the exact failure mode of the session-params path
        before ``Req.session_id`` was propagated: tagging silently no-ops,
        ``_session_leaves`` stays empty, and ``release_radix_session`` can then
        never free anything -- no exception, just KV that is never reclaimed.
        Asserting the tagged case rises to 1 keeps the counter itself honest, so
        the zero assertion cannot pass by the counter simply never moving.
        """
        self._insert([1, 2, 3, 4])
        self.cache._tag_session_leaf(
            SimpleNamespace(session_id=None),
            RadixKey(array("q", [1, 2, 3, 4])),
            node=self._leaf([1, 2, 3, 4]),
        )
        stats = self.cache.session_radix_stats()
        self.assertEqual(stats["tagged_leaves"], 0)
        self.assertEqual(stats["live_tagged_leaves"], 0)
        # Nothing was indexed, so a close cannot free anything.
        self.assertEqual(self.cache.release_radix_session("S"), 0)
        self.assertEqual(self.cache.session_radix_stats()["last_release_indexed"], 0)

        # Same node, same call, only a session id added: the counter must move.
        self._tag([1, 2, 3, 4], "S2")
        self.assertEqual(self.cache.session_radix_stats()["tagged_leaves"], 1)

    def test_stats_survive_shared_leaf_partial_release(self):
        """``live_*`` counters track holder-set shrinkage, not just node deletion.

        With two sessions on one leaf, closing the first frees no node. A counter
        implementation that only decremented on ``_delete_leaf`` would keep
        reporting two live sessions here, hiding a leak of session bookkeeping
        from the eviction policy that will consume these stats.
        """
        self._insert([1, 2, 3, 4])
        self._tag([1, 2, 3, 4], "A")
        self._tag([1, 2, 3, 4], "B")
        self.assertEqual(self.cache.session_radix_stats()["live_sessions"], 2)

        self.assertEqual(self.cache.release_radix_session("A"), 0)  # B still holds
        stats = self.cache.session_radix_stats()
        self.assertEqual(stats["live_sessions"], 1)
        self.assertEqual(stats["released_sessions"], 1)
        self.assertEqual(stats["released_nodes"], 0)

        self.assertEqual(self.cache.release_radix_session("B"), 1)  # last holder
        stats = self.cache.session_radix_stats()
        self.assertEqual(stats["live_sessions"], 0)
        self.assertEqual(stats["released_nodes"], 1)


if __name__ == "__main__":
    unittest.main()
