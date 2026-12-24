import json
import os
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

if not find_spec("numpy"):
    raise unittest.SkipTest("Requires numpy")

import numpy as np

from learned_retrieval_policy.finance import search
from learned_retrieval_policy.search import index
from learned_retrieval_policy.search.cascade import Cascade


def fixture(backend="auto"):
    rng = np.random.default_rng(42)
    docs = rng.standard_normal((97, 384), dtype="f")
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    model = Mock()
    model.encode.return_value = docs[1]
    passages = [{"id": str(i), "text": f"passage {i}"} for i in range(len(docs))]
    return search.FinanceSearch(model, passages, docs, backend)


class FinanceSearchTests(unittest.TestCase):
    def test_prepare_without_cached_vectors_excludes_questions(self):
        docs = fixture("numpy")
        encoder = Mock()
        encoder.encode.return_value = docs.full.matrix
        chunks = [dict(p, split="dev", doc="source") for p in docs.passages]
        spec = {
            "deployment_size": len(chunks),
            "corpus_sha256": search.tatqa.corpus_sha256(chunks),
        }
        with (
            TemporaryDirectory() as folder,
            patch.dict(search.SPEC, spec),
            patch.object(search.tatqa, "load", return_value=(chunks, {"dev": ["private"]})),
            patch.object(search, "encoder", return_value=encoder),
            patch.object(search.artifacts, "download"),
            patch.object(search.shutil, "copyfile"),
        ):
            root = Path(folder) / "snapshot"
            search.prepare(root)
            encoder.encode.assert_called_once_with(
                [p["text"] for p in chunks],
                batch_size=64,
                normalize_embeddings=True,
                show_progress_bar=True,
            )
            manifest = json.loads((root / "corpus.json").read_text())
            self.assertEqual(set(manifest), {"passages", "vectors_sha256"})
            self.assertEqual(manifest["passages"], docs.passages)
            loaded = search.FinanceSearch.load(root, "numpy")
            np.testing.assert_array_equal(loaded.full.matrix, docs.full.matrix)
            with self.assertRaises(FileExistsError):
                search.prepare(root)

    def test_exact_fallback_without_extension_or_vnni(self):
        for extension in (None, Mock(backends=lambda: ("scalar", "avx2"))):
            with patch.object(index, "_retrieval", extension):
                db = fixture()
                self.assertIsNone(db.cascade)
                response = db.search("question")
                self.assertEqual(response["backend"], "numpy_fp32")
                q = db.model.encode.return_value
                expected = np.argsort(-(db.full.matrix @ q), kind="stable")[:5]
                self.assertEqual([p["id"] for p in response["passages"]], list(map(str, expected)))
                with self.assertRaises(RuntimeError):
                    fixture("vnni")
        self.assertIsNone(fixture("numpy").cascade)
        with self.assertRaises(ValueError):
            fixture("unknown")

    @unittest.skipUnless(index._retrieval and "vnni" in index._retrieval.backends(), "Needs VNNI")
    def test_native_matches_selected_configuration(self):
        db = fixture()
        original = db.cascade
        self.assertEqual(db.backend, "int8_128_25_vnni")
        q = db.model.encode.return_value
        expected = Cascade(db.full, "int8", 128).search(q, candidates=25, backend="numpy")
        for _ in range(2):
            hits = db.search("question")["passages"]
            self.assertIs(db.cascade, original)
            self.assertEqual([p["id"] for p in hits], list(map(str, expected)))
            np.testing.assert_allclose([p["score"] for p in hits], db.full.matrix[expected] @ q)

    def test_snapshot_integrity(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "corpus.json"
            manifest.write_text(json.dumps({"passages": []}))
            with self.assertRaisesRegex(ValueError, "corpus"):
                search.FinanceSearch.load(root)
            passages = [{"id": "a", "text": "a"}]
            manifest.write_text(json.dumps({"passages": passages, "vectors_sha256": "stale"}))
            (root / "vectors.npy").write_bytes(b"bad")
            spec = {"deployment_size": 1, "corpus_sha256": search.tatqa.corpus_sha256(passages)}
            with patch.dict(search.SPEC, spec), self.assertRaisesRegex(ValueError, "matrix"):
                search.FinanceSearch.load(root)
            (root / "model.safetensors").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "weights"):
                search.encoder(root)


@unittest.skipUnless(
    all(find_spec(name) for name in ("torch", "httpx", "fastapi")), "Needs app and train extras"
)
class FinanceEndpointTests(unittest.IsolatedAsyncioTestCase):
    async def test_lifespan_and_requests(self):
        import httpx

        from learned_retrieval_policy.api import create_app
        from learned_retrieval_policy.training import experiment

        with TemporaryDirectory() as directory:
            root = Path(directory)
            experiment(root, seed=42, epochs=1)
            env = {
                "POLICY_CHECKPOINT": str(root / "policy.pt"),
                "EMBEDDING_BACKEND": "hash",
                "DATABASE_URL": "",
                "SEED_CORPUS_ON_START": "0",
                "FINANCE_SEARCH_DIR": directory,
                "FINANCE_SEARCH_BACKEND": "numpy",
                "FINANCE_LIVE": "0",
            }
            route = "/v1/finance/search"
            with (
                patch.dict(os.environ, env),
                patch.object(search.FinanceSearch, "load", return_value=fixture("numpy")) as load,
            ):
                app = create_app()
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                ) as client:
                    async with app.router.lifespan_context(app):
                        health = (await client.get("/health")).json()
                        self.assertEqual(health["finance_search_backend"], "numpy_fp32")
                        self.assertFalse(health["finance_live"])
                        page = await client.get("/finance")
                        self.assertIn("Guided examples", page.text)
                        self.assertNotIn("Live answer · OpenRouter", page.text)
                        for mode, status in (("live", 503), ("guided", 422)):
                            response = await client.post(
                                "/v1/finance/answer", json={"mode": mode, "question": "Custom?"}
                            )
                            self.assertEqual(response.status_code, status)
                        for question in (" ", "x" * 1001):
                            self.assertEqual(
                                (await client.post(route, json={"question": question})).status_code,
                                422,
                            )
                        for _ in range(2):
                            result = await client.post(route, json={"question": "Revenue?"})
                            self.assertEqual(result.status_code, 200)
                            self.assertEqual(len(result.json()["passages"]), 5)
                        load.assert_called_once_with(root, "numpy", model_sha256=None)
                    self.assertIsNone(app.state.runtime.finance)
                    env["FINANCE_SEARCH_DIR"] = ""
                    with patch.dict(os.environ, env):
                        async with app.router.lifespan_context(app):
                            response = await client.post(route, json={"question": "Revenue?"})
                            self.assertEqual(response.status_code, 503)
                            self.assertIn("not configured", (await client.get("/finance")).text)
