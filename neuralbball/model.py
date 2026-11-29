"""Small multi-head network. One checkpoint is one player."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from neuralbball.profiles import N_IN

HEADS = ("action", "make", "ft", "usage", "reb", "stl", "blk", "ast")
N_HIDDEN = 48
ACTIONS = ("shot2", "shot3", "turnover", "freethrow")
N_ACTIONS = len(ACTIONS)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class PlayerModel:
    def __init__(self, rng: np.random.Generator | None = None, copy_from: PlayerModel | None = None):
        if copy_from is not None:
            self.w1 = copy_from.w1.copy()
            self.b1 = copy_from.b1.copy()
            self.heads = {name: (weight.copy(), bias.copy()) for name, (weight, bias) in copy_from.heads.items()}
            self.adam = {name: (moment.copy(), velocity.copy(), step) for name, (moment, velocity, step) in copy_from.adam.items()}
            return
        generator = rng or np.random.default_rng(0)
        scale = 0.08
        self.w1 = generator.normal(0.0, scale, (N_IN, N_HIDDEN)).astype(np.float32)
        self.b1 = np.zeros(N_HIDDEN, dtype=np.float32)
        widths = {"action": N_ACTIONS}
        self.heads = {}
        for name in HEADS:
            width = widths.get(name, 1)
            self.heads[name] = (
                generator.normal(0.0, scale, (N_HIDDEN, width)).astype(np.float32),
                np.zeros(width, dtype=np.float32),
            )
        self.adam = {}
        self._reset_adam()

    def _reset_adam(self) -> None:
        self.adam = {
            "w1": (np.zeros_like(self.w1), np.zeros_like(self.w1), 0),
            "b1": (np.zeros_like(self.b1), np.zeros_like(self.b1), 0),
        }
        for name, (weight, bias) in self.heads.items():
            self.adam[f"{name}_w"] = (np.zeros_like(weight), np.zeros_like(weight), 0)
            self.adam[f"{name}_b"] = (np.zeros_like(bias), np.zeros_like(bias), 0)

    def hidden(self, features: np.ndarray) -> np.ndarray:
        return np.maximum(features @ self.w1 + self.b1, 0.0)

    def forward(self, features: np.ndarray) -> dict[str, np.ndarray]:
        hidden = self.hidden(features)
        out = {}
        for name, (weight, bias) in self.heads.items():
            logits = hidden @ weight + bias
            if name == "action":
                out[name] = _softmax(logits)
            else:
                out[name] = _sigmoid(logits).reshape(-1)
            out[f"{name}_logit"] = logits
        out["hidden"] = hidden
        return out

    def fit(
        self,
        features: np.ndarray,
        labels: dict[str, np.ndarray],
        epochs: int,
        lr: float,
        batch: int,
        rng: np.random.Generator,
    ) -> float:
        """Train in place. labels use -1 (action) or NaN (the rest) as a mask."""
        count = features.shape[0]
        if count == 0:
            return 0.0
        last = 0.0
        order = np.arange(count)
        for _ in range(epochs):
            rng.shuffle(order)
            total = 0.0
            seen = 0
            for start in range(0, count, batch):
                index = order[start : start + batch]
                loss, grads = self._loss_and_grad(features[index], {key: value[index] for key, value in labels.items()})
                self._adam(grads, lr)
                total += loss * len(index)
                seen += len(index)
            last = total / max(seen, 1)
        return float(last)

    def _loss_and_grad(self, features: np.ndarray, labels: dict[str, np.ndarray]) -> tuple[float, dict[str, np.ndarray]]:
        pred = self.forward(features)
        hidden = pred["hidden"]
        batch = features.shape[0]
        hidden_grad = np.zeros_like(hidden)
        grads: dict[str, np.ndarray] = {}
        loss = 0.0

        action = labels["action"]
        active = action >= 0
        if np.any(active):
            chosen = action[active].astype(np.int64)
            probs = pred["action"][active]
            picked = probs[np.arange(chosen.size), chosen]
            loss += float(-np.log(np.clip(picked, 1e-8, 1.0)).mean())
            delta = probs.copy()
            delta[np.arange(chosen.size), chosen] -= 1.0
            delta /= max(chosen.size, 1)
            full = np.zeros_like(pred["action_logit"])
            full[active] = delta
            weight, _bias = self.heads["action"]
            grads["action_w"] = hidden.T @ full
            grads["action_b"] = full.sum(axis=0)
            hidden_grad += full @ weight.T

        binary = {
            "make": 1.0,
            "ft": 0.6,
            "usage": 0.7,
            "reb": 0.4,
            "stl": 0.4,
            "blk": 0.4,
            "ast": 0.4,
        }
        for name, weight_loss in binary.items():
            target = labels[name]
            active = ~np.isnan(target)
            if not np.any(active):
                continue
            prob = pred[name][active]
            truth = target[active].astype(np.float32)
            loss += weight_loss * float(np.mean(-(truth * np.log(np.clip(prob, 1e-8, 1.0)) + (1.0 - truth) * np.log(np.clip(1.0 - prob, 1e-8, 1.0)))))
            delta = np.zeros(batch, dtype=np.float32)
            delta[active] = (prob - truth) / max(int(active.sum()), 1)
            weight, _bias = self.heads[name]
            column = delta.reshape(-1, 1)
            grads[f"{name}_w"] = hidden.T @ column
            grads[f"{name}_b"] = column.sum(axis=0)
            hidden_grad += column @ weight.T

        relu = (hidden > 0).astype(np.float32)
        back = hidden_grad * relu
        grads["w1"] = features.T @ back
        grads["b1"] = back.sum(axis=0)
        return loss, grads

    def _adam(self, grads: dict[str, np.ndarray], lr: float) -> None:
        tensors = {
            "w1": self.w1,
            "b1": self.b1,
        }
        for name, (weight, bias) in self.heads.items():
            tensors[f"{name}_w"] = weight
            tensors[f"{name}_b"] = bias
        for name, grad in grads.items():
            moment, velocity, step = self.adam[name]
            step += 1
            moment *= 0.9
            moment += 0.1 * grad
            velocity *= 0.999
            velocity += 0.001 * grad * grad
            corrected_m = moment / (1.0 - 0.9**step)
            corrected_v = velocity / (1.0 - 0.999**step)
            tensors[name] -= lr * corrected_m / (np.sqrt(corrected_v) + 1e-8)
            self.adam[name] = (moment, velocity, step)

    def save(self, path: Path, **meta) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"w1": self.w1, "b1": self.b1}
        for name, (weight, bias) in self.heads.items():
            payload[f"{name}_w"] = weight
            payload[f"{name}_b"] = bias
        for key, value in meta.items():
            payload[key] = np.asarray(value)
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: Path) -> tuple[PlayerModel, dict]:
        with np.load(path, allow_pickle=False) as blob:
            model = cls.__new__(cls)
            model.w1 = blob["w1"].astype(np.float32)
            model.b1 = blob["b1"].astype(np.float32)
            model.heads = {}
            for name in HEADS:
                model.heads[name] = (blob[f"{name}_w"].astype(np.float32), blob[f"{name}_b"].astype(np.float32))
            model._reset_adam()
            meta = {}
            for key in blob.files:
                if key in {"w1", "b1"} or key.endswith("_w") or key.endswith("_b"):
                    continue
                value = blob[key]
                meta[key] = value.item() if value.shape == () else value
        return model, meta
