"""Tests for Late-Interaction MaxSim Index."""
import unittest
from late_interaction_maxsim_index.core import MaxSimIndex, tokenize_code


class TestMaxSimIndex(unittest.TestCase):
    def test_camel_and_snake_tokenization(self):
        tokens = tokenize_code("verifyJWTSignature_v2")
        self.assertEqual(tokens, ["verify", "jwtsignature", "v2"])

    def test_maxsim_ranks_exact_multi_token_code_highest(self):
        idx = MaxSimIndex(dim=48)
        idx.add_document("auth", "def refresh_oauth_token(client_id, refresh_secret): pass")
        idx.add_document("db", "def migrate_postgres_schema(pool_size): pass")
        idx.add_document("ui", "renderButton('oauth') modal dialog")
        hits = idx.search("refresh oauth token", top_k=2)
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0].doc_id, "auth")
        self.assertGreater(hits[0].score, hits[1].score)

    def test_custom_vectors_and_empty_query(self):
        idx = MaxSimIndex(dim=3)
        idx.add_document("v1", "custom", custom_vectors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        self.assertEqual(idx.search("   ", top_k=3), [])
        with self.assertRaises(ValueError):
            idx.add_document("bad", "x", custom_vectors=[[1.0, 2.0]])

    def test_invalid_params_raise(self):
        with self.assertRaises(ValueError):
            MaxSimIndex(dim=0)
        idx = MaxSimIndex()
        with self.assertRaises(ValueError):
            idx.search("query", top_k=0)
