import json
import os
import unittest
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

if not all(find_spec(name) for name in ("numpy", "pydantic", "filelock")):
    raise unittest.SkipTest("Requires train and app extras")

import numpy as np

from learned_retrieval_policy.finance import artifacts, demo, launch, search


class FinanceReleaseTests(unittest.TestCase):
    def test_published_revision_is_pinned_to_the_study(self):
        self.assertRegex(artifacts.PUBLIC["revision"], r"^[a-f0-9]{40}$")
        self.assertEqual(
            artifacts.PUBLIC["files"][artifacts.WEIGHTS], search.SPEC["weights_sha256"]
        )

    def test_key_and_budget(self):
        for key, mode, enabled in (
            ("", "auto", False),
            ("local", "auto", True),
            ("local", "0", False),
        ):
            with patch.dict(
                os.environ,
                {"OPENROUTER_API_KEY": key, "FINANCE_LIVE": mode, "FINANCE_MAX_USD": "0.25"},
                clear=True,
            ):
                self.assertEqual(launch.configure(), enabled)
                self.assertEqual(os.environ["FINANCE_LIVE"], str(int(enabled)))
                self.assertEqual(demo.budget(), 0.25)
        with (
            patch.dict(os.environ, {"FINANCE_LIVE": "1"}, clear=True),
            self.assertRaises(ValueError),
        ):
            launch.configure()
        for value in ("0", "-1", "nan", "6", "invalid"):
            with patch.dict(os.environ, {"FINANCE_MAX_USD": value}), self.assertRaises(ValueError):
                demo.budget()

    @unittest.skipUnless(find_spec("huggingface_hub"), "Requires Hub")
    def test_download_is_anonymous_atomic_and_cached(self):
        hashes = {
            artifacts.WEIGHTS: sha256(b"weights").hexdigest(),
            "sub/config.json": sha256(b"config").hexdigest(),
        }
        with TemporaryDirectory() as tmp, patch.dict(artifacts.PUBLIC, {"files": hashes}):
            target = Path(tmp) / "checkpoint"

            def fake_download(repo, name, revision, token):
                self.assertEqual(repo, artifacts.PUBLIC["repo"])
                self.assertEqual(revision, artifacts.PUBLIC["revision"])
                self.assertIs(token, False)
                f = Path(tmp) / "payload"
                f.write_bytes(b"weights" if name == artifacts.WEIGHTS else b"config")
                return f

            with patch("huggingface_hub.hf_hub_download", side_effect=fake_download) as fetch:
                artifacts.download(target)
                fetch.reset_mock()
                artifacts.download(target)
                fetch.assert_not_called()
                (target / "sub/config.json").write_text("bad")
                with self.assertRaisesRegex(ValueError, "configuration"):
                    artifacts.download(target)
                fetch.side_effect = OSError("interrupted")
                with self.assertRaises(OSError):
                    artifacts.download(Path(tmp) / "second")
                self.assertFalse((Path(tmp) / "second").exists())

    def test_independent_snapshot_requires_explicit_digest(self):
        chunks = [{"id": str(i), "text": str(i)} for i in range(5)]
        spec = {"deployment_size": 5, "corpus_sha256": search.tatqa.corpus_sha256(chunks)}
        model = Mock()
        model.encode.return_value = np.eye(5, 384, dtype=np.float32)
        with (
            TemporaryDirectory() as tmp,
            patch.dict(search.SPEC, spec),
            patch.object(search.tatqa, "load", return_value=(chunks, {})),
            patch.object(search, "encoder", return_value=model),
            patch.object(artifacts, "download") as fetch,
        ):
            model_dir = Path(tmp) / "model"
            root = Path(tmp) / "snapshot"
            for name in artifacts.PUBLIC["files"]:
                f = model_dir / name
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text("custom")
            (model_dir.parent / "train.json").write_text(
                json.dumps({"seed": 23, "private": "omit"})
            )
            sha = sha256(b"custom").hexdigest()
            with self.assertRaisesRegex(ValueError, "digest"):
                search.prepare(root, model_dir=model_dir, model_sha256="wrong")
            search.prepare(root, model_dir=model_dir, model_sha256=sha)
            fetch.assert_not_called()
            model.encode.assert_called_once()
            with self.assertRaisesRegex(ValueError, "FINANCE_MODEL_SHA256"):
                search.FinanceSearch.load(root)
            with self.assertRaisesRegex(ValueError, "digest"):
                search.FinanceSearch.load(root, model_sha256="wrong")
            loaded = search.FinanceSearch.load(root, model_sha256=sha)
            self.assertEqual(loaded.provenance["training"], {"seed": 23})
            self.assertEqual(loaded.provenance["source"], "independent")
            artifacts.verify(root / "model", loaded.provenance["files"])
