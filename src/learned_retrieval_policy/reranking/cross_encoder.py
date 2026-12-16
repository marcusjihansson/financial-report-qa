from functools import cached_property
from threading import Lock

import numpy as np

from ..store import RetrievedDocument

MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


class CrossEncoder:
    """Optional CPU ONNX model, loaded once on the first rerank."""

    model_id = f"{MODEL}@{REVISION}"

    def __init__(self):
        self.lock = Lock()

    @cached_property
    def resources(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer.json", revision=REVISION))
        tokenizer.enable_truncation(max_length=512)
        tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(
            hf_hub_download(MODEL, "onnx/model.onnx", revision=REVISION),
            options,
            providers=["CPUExecutionProvider"],
        )
        return tokenizer, session

    def rank(self, query: str, docs: list[RetrievedDocument]) -> list[RetrievedDocument]:
        if not docs:
            return []
        with self.lock:
            tokenizer, session = self.resources
        batch = tokenizer.encode_batch([(query, f"{d.title}. {d.content}") for d in docs])
        attrs = {
            "input_ids": "ids",
            "attention_mask": "attention_mask",
            "token_type_ids": "type_ids",
        }
        inputs = {
            i.name: np.array([getattr(b, attrs[i.name]) for b in batch], dtype=np.int64)
            for i in session.get_inputs()
        }
        scores = session.run(None, inputs)[0].reshape(-1)
        if len(scores) != len(docs) or not np.isfinite(scores).all():
            raise ValueError("Invalid cross-encoder output")
        return [docs[i] for i in np.argsort(-scores, kind="stable")]
