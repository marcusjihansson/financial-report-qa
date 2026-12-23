import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

if find_spec("torch") is None:
    raise unittest.SkipTest("Install the train extra for PyTorch tests")

import torch

from learned_retrieval_policy.dataset import generate
from learned_retrieval_policy.model import Policy
from learned_retrieval_policy.training import calibrate, experiment, fit, predict_scores


class TrainingTests(unittest.TestCase):
    def test_adapter_updates_and_merges_without_changing_predictions(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        model = Policy().eval()
        data = generate(128, 9)
        example = data[0][:4]
        initial = model(example).detach()
        model.adapt()
        torch.testing.assert_close(initial, model(example))
        before = {k: v.detach().clone() for k, v in model.named_parameters()}
        fit(model, data, epochs=1, seed=3, lr=0.01)
        for name, param in model.named_parameters():
            changed = not torch.equal(param, before[name])
            self.assertEqual(changed, name.startswith("head.") or ".0." in name, name)
        adapted = model(example).detach()
        model.merge()
        torch.testing.assert_close(adapted, model(example))

    def test_temperature_softens_overconfidence_without_changing_actions(self):
        logits = torch.tensor([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
        temperature = calibrate(logits, torch.tensor([0, 2]))
        self.assertGreater(temperature, 1)
        torch.testing.assert_close(logits.argmax(1), (logits / temperature).argmax(1))

    def test_reload_and_score(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            report = experiment(path, seed=42, epochs=1)
            checkpoint = path / "policy.pt"
            model = Policy()
            model.load_state_dict(torch.load(checkpoint, weights_only=True)["weights"])
            x, y = generate(1024, 45)
            with torch.inference_mode():
                logits = model.eval()(x)
            self.assertEqual(
                int((logits.argmax(1) == y).sum()), report["results"]["lora"]["correct"]
            )
            prediction = predict_scores(checkpoint, x[0].flatten().tolist())
            expected = (logits[0] / report["temperature"]).softmax(0)
            torch.testing.assert_close(
                torch.tensor(list(prediction["probabilities"].values())), expected
            )
            with self.assertRaises(ValueError):
                predict_scores(checkpoint, [float("nan")] * 6)
