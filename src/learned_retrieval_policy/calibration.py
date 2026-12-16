"""Pure-NumPy score calibration mappers bridging real cosine similarities to synthetic policy space.

Synthetic training features in dataset.py follow:
  absent  (present=0): clamp(0.2 + N(0, 0.18), 0, 1)
  present (present=1): clamp(0.8 + N(0, 0.18), 0, 1)

Real dense-encoder cosine similarities occupy a compressed band (e.g. [0.45, 0.88]).
These mappers project raw similarities onto the synthetic conditional expectation
[0.2, 0.8] (or affine-matched range) so the frozen synthetic policy receives
properly calibrated inputs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal

import numpy as np

CalibrationMode = Literal["raw", "affine", "platt", "isotonic"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


@dataclass
class ScoreCalibratorBundle:
    """Holds fitted affine, Platt, and isotonic mappers with JSON serialization."""

    embedding_model: str = "unknown"
    identity: dict[str, Any] = field(default_factory=dict)
    calibration_families: list[str] = field(default_factory=list)
    # Affine parameters: map [mu_absent, mu_present] -> [0.2, 0.8]
    mu_absent: float = 0.2
    mu_present: float = 0.8
    # Platt parameters: p = sigmoid(platt_a * s + platt_b), out = 0.2 + 0.6 * p
    platt_a: float = 10.0
    platt_b: float = -5.0
    # Isotonic PAVA knots: sorted x_knots and non-decreasing y_probs in [0, 1]
    iso_x: list[float] = field(default_factory=lambda: [0.0, 1.0])
    iso_y: list[float] = field(default_factory=lambda: [0.0, 1.0])

    @classmethod
    def fit(
        cls,
        raw_scores: np.ndarray,
        present_labels: np.ndarray,
        *,
        embedding_model: str = "unknown",
        calibration_families: list[str] | None = None,
    ) -> ScoreCalibratorBundle:
        s = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
        y = np.asarray(present_labels, dtype=np.float64).reshape(-1)
        if len(s) == 0 or len(s) != len(y):
            raise ValueError("Calibration requires non-empty matched scores and labels")

        pos = s[y > 0.5]
        neg = s[y <= 0.5]
        mu_present = float(np.mean(pos)) if len(pos) else 0.8
        mu_absent = float(np.mean(neg)) if len(neg) else 0.2
        if abs(mu_present - mu_absent) < 1e-4:
            mu_present = mu_absent + 0.1

        # Fit 1D Platt logistic regression with L2 regularization via Newton-Raphson
        a, b = 6.0, -3.0
        reg = 1e-2
        for _ in range(40):
            p = _sigmoid(a * s + b)
            w = np.clip(p * (1.0 - p), 1e-6, None)
            g_a = float(np.sum((p - y) * s) + reg * a)
            g_b = float(np.sum(p - y) + reg * b)
            h_aa = float(np.sum(w * s * s) + reg)
            h_ab = float(np.sum(w * s))
            h_bb = float(np.sum(w) + reg)
            det = h_aa * h_bb - h_ab * h_ab
            if abs(det) < 1e-12:
                break
            step_a = (h_bb * g_a - h_ab * g_b) / det
            step_b = (-h_ab * g_a + h_aa * g_b) / det
            a -= step_a
            b -= step_b
            if abs(step_a) + abs(step_b) < 1e-7:
                break

        # Fit isotonic regression via Pool-Adjacent-Violators Algorithm (PAVA)
        iso_x, iso_y = _fit_pava(s, y)

        return cls(
            embedding_model=embedding_model,
            calibration_families=list(calibration_families or []),
            mu_absent=mu_absent,
            mu_present=mu_present,
            platt_a=float(a),
            platt_b=float(b),
            iso_x=iso_x,
            iso_y=iso_y,
        )

    def transform(
        self, scores: np.ndarray | list[list[float]], mode: CalibrationMode = "platt"
    ) -> np.ndarray:
        arr = np.asarray(scores, dtype=np.float64)
        if mode == "raw":
            out = np.clip(arr, 0.0, 1.0)
        elif mode == "affine":
            scale = 0.6 / max(self.mu_present - self.mu_absent, 1e-4)
            out = np.clip(0.2 + (arr - self.mu_absent) * scale, 0.0, 1.0)
        elif mode == "platt":
            prob = _sigmoid(self.platt_a * arr + self.platt_b)
            out = np.clip(0.2 + 0.6 * prob, 0.0, 1.0)
        elif mode == "isotonic":
            prob = np.interp(arr, self.iso_x, self.iso_y, left=self.iso_y[0], right=self.iso_y[-1])
            out = np.clip(0.2 + 0.6 * prob, 0.0, 1.0)
        else:
            raise ValueError(f"Unknown calibration mode: {mode!r}")
        return out.astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "embedding_model": self.embedding_model,
            "identity": self.identity,
            "calibration_families": self.calibration_families,
            "mu_absent": self.mu_absent,
            "mu_present": self.mu_present,
            "platt_a": self.platt_a,
            "platt_b": self.platt_b,
            "iso_x": self.iso_x,
            "iso_y": self.iso_y,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScoreCalibratorBundle:
        return cls(
            embedding_model=str(data.get("embedding_model", "unknown")),
            identity=data.get("identity", {}),
            calibration_families=list(data.get("calibration_families", [])),
            mu_absent=float(data["mu_absent"]),
            mu_present=float(data["mu_present"]),
            platt_a=float(data["platt_a"]),
            platt_b=float(data["platt_b"]),
            iso_x=[float(v) for v in data["iso_x"]],
            iso_y=[float(v) for v in data["iso_y"]],
        )

    def save(self, path: Path) -> None:
        atomic_json(path, self.to_dict())

    @classmethod
    def load(cls, path: Path) -> ScoreCalibratorBundle:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(content.encode())
    Path(tmp.name).replace(path)


def _fit_pava(x: np.ndarray, y: np.ndarray) -> tuple[list[float], list[float]]:
    """Pool-Adjacent-Violators Algorithm for non-decreasing isotonic regression."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ys = y[order]

    # Blocks: [sum_y, count, min_x, max_x]
    blocks: list[list[float]] = []
    for xi, yi in zip(xs, ys):
        blocks.append([float(yi), 1.0, float(xi), float(xi)])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (
            blocks[-1][0] / blocks[-1][1]
        ):
            right = blocks.pop()
            left = blocks[-1]
            left[0] += right[0]
            left[1] += right[1]
            left[3] = right[3]

    knots_x: list[float] = []
    knots_y: list[float] = []
    for sum_y, count, min_x, max_x in blocks:
        val = float(np.clip(sum_y / count, 0.0, 1.0))
        mid_x = 0.5 * (min_x + max_x)
        if knots_x and mid_x <= knots_x[-1]:
            knots_y[-1] = val
        else:
            knots_x.append(mid_x)
            knots_y.append(val)
    if len(knots_x) == 1:
        knots_x = [0.0, 1.0]
        knots_y = [knots_y[0], knots_y[0]]
    return knots_x, knots_y
