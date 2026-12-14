import json
import os

import numpy as np

from .layers import Conv2D, Dense, Dropout, Flatten, MaxPool2D, ReLU, Reshape

NUM_CLASSES = 47

class CNN:
    """
    Input (b, 784) -> reshape (b, 28, 28, 1)
    -> conv1 3x3, 16  (b, 28, 28, 16)   160 params
    -> relu -> maxpool 2x2 (b, 14, 14, 16)
    -> conv2 3x3, 32  (b, 14, 14, 32)   4,640 params
    -> optionally relu -> conv3 3x3, 32 (b, 14, 14, 32)  9,248 params
    -> relu -> maxpool 2x2 (b, 7, 7, 32)
    -> flatten (b, 1568)
    -> dense 128      (b, 128)          200,832 params
    -> relu -> dropout 0.25
    -> dense 47       (b, 47)           6,063 params
    -> softmax        (b, 47)
    Total: 211,695 params with two convolutions, 220,943 with three.
    """

    def __init__(self, seed=42, dtype="float32", channels=(16, 32), hidden=128, dropout=0.25,
                 *, conv_layers=2, use_numba=False):
        if conv_layers not in (2, 3):
            raise ValueError("conv_layers must be 2 or 3")
        kernels = None
        if use_numba:
            from . import _numba_kernels as kernels

        self.config = dict(channels=list(channels), hidden=hidden, dropout=dropout)
        if conv_layers == 3:
            self.config["conv_layers"] = conv_layers
        rng = np.random.default_rng(seed)
        dtype = np.dtype(dtype)
        c1, c2 = channels
        self.layers = [
            Reshape((28, 28, 1)),
            Conv2D(1, c1, 3, rng, dtype, name="conv1", kernels=kernels),
            MaxPool2D(relu=True, kernels=kernels),
            Conv2D(c1, c2, 3, rng, dtype, name="conv2", kernels=kernels),
        ]
        if conv_layers == 3:
            self.layers.extend([ReLU(), Conv2D(c2, c2, 3, rng, dtype, name="conv3", kernels=kernels)])
        self.layers.extend([
            MaxPool2D(relu=True, kernels=kernels),
            Flatten(),
            Dense(7 * 7 * c2, hidden, rng, dtype, name="fc1"), ReLU(), Dropout(dropout, rng),
            Dense(hidden, NUM_CLASSES, rng, dtype, name="fc2"),
        ])
        # first layer with parameters: no need to compute the gradient of its input
        self._first = next(i for i, layer in enumerate(self.layers) if layer.params)

    @property
    def params(self):
        return [p for layer in self.layers for p in layer.params]

    @property
    def param_names(self):
        return [f"{layer.name}_{k}" for layer in self.layers for k in layer.param_keys]

    def forward(self, X, training=False):
        out = X
        for layer in self.layers:
            out = layer.forward(out, training)
        out -= out.max(axis=1, keepdims=True)           # stable softmax
        np.exp(out, out=out)
        out /= out.sum(axis=1, keepdims=True)
        self._probs = out
        return out

    def backward(self, Y):
        d = self._probs.copy()                          # dL/dz = (P - onehot(Y)) / b
        d[np.arange(Y.size), Y] -= 1
        d /= Y.size
        for i in range(len(self.layers) - 1, self._first - 1, -1):
            d = self.layers[i].backward(d, need_dx=i > self._first)
        return [g for layer in self.layers for g in layer.grads]

    def predict_proba(self, X, batch_size=500):
        return np.concatenate([self.forward(X[s:s + batch_size])
                               for s in range(0, len(X), batch_size)])

    def num_params(self):
        return int(sum(p.size for p in self.params))

    def get_state(self):
        return [p.copy() for p in self.params]

    def set_state(self, state):
        for p, v in zip(self.params, state):
            p[...] = v                                  # in place: the optimizer keeps its references

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez(path, **dict(zip(self.param_names, self.params)),
                 __config__=np.array(json.dumps(self.config)))

    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            config = json.loads(str(data["__config__"])) if "__config__" in data.files else {}
            model = cls(**config)
            for key, p in zip(model.param_names, model.params):
                if key not in data.files:
                    raise KeyError(f"{path} has no array '{key}'")
                weights = data[key]
                if weights.shape != p.shape:
                    raise ValueError(f"{key}: file has shape {weights.shape}, model expects {p.shape}")
                p[...] = weights
        return model

    def summary(self):
        lines = [f"cnn: {self.num_params():,} parameters"]
        lines += [f"  {layer!r}" for layer in self.layers]
        return "\n".join(lines)
