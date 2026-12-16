"""Opt-in contract test against an isolated, disposable PostgreSQL database."""

import os
import unittest
from uuid import uuid4


@unittest.skipUnless(os.getenv("LRP_TEST_DATABASE_URL"), "Requires a disposable pgvector database")
class PostgresTests(unittest.TestCase):
    def test_roundtrip_ties_restart_and_encoder_identity(self):
        import numpy as np

        from learned_retrieval_policy.store import DocumentInput, create_store

        url = os.environ["LRP_TEST_DATABASE_URL"]
        store = create_store(url, dim=2, model_name="first")
        request_id = str(uuid4())
        steps = [{"executed": "retrieve"}, {"executed": "stop"}]
        try:
            self.assertEqual(store.count_documents(), 0, "Use a fresh test database")
            docs = [DocumentInput(str(i), "test") for i in range(3)]
            ids = store.upsert_documents(docs, np.array([[1, 0], [3, 0], [2, 1]]))
            store.save_answer_trace(request_id, {"status": "answered"}, steps)
        finally:
            store.close()
        with self.assertRaisesRegex(ValueError, "model mismatch"):
            create_store(url, dim=2, model_name="second")
        reopened = create_store(url, dim=2, model_name="first")
        try:
            hits = reopened.search(np.array([1, 0]))
            self.assertEqual(
                reopened.answer_trace(request_id), {"status": "answered", "steps": steps}
            )
            self.assertEqual([hit.id for hit in hits], ids)
            np.testing.assert_allclose(hits[1].embedding, [1, 0])
            for doc_id in ids:
                self.assertTrue(reopened.delete_document(doc_id))
        finally:
            reopened.close()
