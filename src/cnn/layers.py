import numpy as np
from numpy.lib.stride_tricks import sliding_window_view 

class Layer:
    name = ""
    param_keys = ()       

    @property
    def params(self):
        return [getattr(self, k) for k in self.param_keys]

    @property
    def grads(self):
        return [getattr(self, "d" + k) for k in self.param_keys]

    def forward(self, x, training=False):
        raise NotImplementedError

    def backward(self, d, need_dx=True):
        raise NotImplementedError

    def __repr__(self):
        return self.__class__.__name__

class Dense(Layer):
    """y = x W + bias,   x: (batch_size, in_dim) -> (batch_size, out_dim)"""
    param_keys = ("W", "b")

    def __init__(self, in_dim, out_dim, rng, dtype=np.float32, name="dense"):
        self.name = name
        # TODO: W (in_dim, out_dim) ~ N(0, 2/in_dim) (He), ép dtype ; b = zeros(out_dim, dtype), dW = zeros(in_dim, out_dim), db = zeros(out_dime)
        self.W = (rng.standard_normal((in_dim, out_dim)) * np.sqrt(2.0 / in_dim)).astype(dtype)
        self.b = np.zeros(out_dim, dtype)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x, training=False):
        self.x = x
        # TODO: return x @ W + b
        return x @ self.W + self.b

    def backward(self, d, need_dx=True):
        self.dW = self.x.T @ d
        self.db = d.sum(axis=0)
        return d @ self.W.T if need_dx else None

    def __repr__(self):
        return f"Dense({self.W.shape[0]} -> {self.W.shape[1]})"


class ReLU(Layer):
    def forward(self, x, training=False):
        self.mask = x > 0
        return x * self.mask

    def backward(self, d, need_dx=True):
        return d * self.mask

class Dropout(Layer):
    """inverted dropout: chỉ bật khi training=True"""

    def __init__(self, p, rng):
        self.p, self.rng = p, rng

    def forward(self, x, training=False):
        if not training or self.p == 0:
            self.mask = None
            return x
        
        self.mask = (self.rng.random(x.shape) >= self.p).astype(x.dtype) / (1 - self.p)
        return x * self.mask

    def backward(self, d, need_dx=True):
        # TODO
        return d if self.mask is None else d * self.mask

    def __repr__(self):
        return f"Dropout({self.p})"

class Reshape(Layer):
    """(b, ...) -> (b, *shape), vd (b, 784) -> (b, 28, 28, 1)"""

    def __init__(self, shape):
        self.shape = tuple(shape)

    def forward(self, x, training=False):
        self.x_shape = x.shape
        return x.reshape((x.shape[0],) + self.shape)

    def backward(self, d, need_dx=True):
        return d.reshape(self.x_shape)

    def __repr__(self):
        return f"Reshape{self.shape}"


class Flatten(Reshape):
    def __init__(self):
        super().__init__((-1,))

    def __repr__(self):
        return "Flatten"


class Conv2D(Layer):
    """
    k x k convolution, stride 1, 'same' zero padding, implemented with im2col:
    x: (b, H, W, C_in) -> (b, H, W, C_out).  W: (C_out, C_in, k, k).
    """
    param_keys = ("W", "b")

    def __init__(self, in_ch, out_ch, k, rng, dtype=np.float32, name="conv"):
        if k % 2 == 0:
            raise ValueError("kernel size must be odd for 'same' padding")
        self.name, self.k = name, k
        fan_in = in_ch * k * k
        self.W = (rng.standard_normal((out_ch, in_ch, k, k)) * np.sqrt(2.0 / fan_in)).astype(dtype)
        self.b = np.zeros(out_ch, dtype)

    def forward(self, x, training=False):
        n, h, w, c = x.shape
        p = self.k // 2
        xp = np.pad(x, ((0, 0), (p, p), (p, p), (0, 0)))
        win = sliding_window_view(xp, (self.k, self.k), axis=(1, 2)) 
        self.cols = win.reshape(n * h * w, c * self.k * self.k)       
        self.x_shape = x.shape
        out = self.cols @ self.W.reshape(self.W.shape[0], -1).T + self.b
        return out.reshape(n, h, w, -1)

    def backward(self, d, need_dx=True):
        n, h, w, c = self.x_shape
        k, p = self.k, self.k // 2
        d2 = d.reshape(-1, self.W.shape[0])
        self.dW = (d2.T @ self.cols).reshape(self.W.shape)
        self.db = d2.sum(axis=0)
        if not need_dx:
            return None
        dxp = np.zeros((n, h + 2 * p, w + 2 * p, c), d.dtype)
        for i in range(k):
            for j in range(k):
                dxp[:, i:i + h, j:j + w, :] += (d2 @ self.W[:, :, i, j]).reshape(n, h, w, c)
        return dxp[:, p:p + h, p:p + w, :]

    def __repr__(self):
        o, i, k, _ = self.W.shape
        return f"Conv2D({i} -> {o}, {k}x{k}, same)"


class MaxPool2D(Layer):
    """2 x 2 max pooling, stride 2. H and W must be even."""
    SLOTS = ((0, 0), (0, 1), (1, 0), (1, 1))

    def forward(self, x, training=False):
        self.x = x
        a, b, c, d = (x[:, i::2, j::2, :] for i, j in self.SLOTS)
        self.out = np.maximum(np.maximum(a, b), np.maximum(c, d))
        return self.out

    def backward(self, d, need_dx=True):
        dx = np.zeros_like(self.x)
        taken = np.zeros(self.out.shape, bool)
        for i, j in self.SLOTS:
            hit = (self.x[:, i::2, j::2, :] == self.out) & ~taken
            dx[:, i::2, j::2, :] = d * hit
            taken |= hit
        return dx

    def __repr__(self):
        return "MaxPool2D(2x2)"
