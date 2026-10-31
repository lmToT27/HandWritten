import math
import numpy as np


class SGD:

    def __init__(self, params):
        self.params = params

    def step(self, grads, lr):
        for p, g in zip(self.params, grads):
            p -= lr * g


class Momentum:

    def __init__(self, params, mu=0.9, nesterov=True):
        self.params = params
        self.mu = mu
        self.nesterov = nesterov
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads, lr):
        for p, g, v in zip(self.params, grads, self.v):
            v *= self.mu
            v -= lr * g
            if self.nesterov:
                p += self.mu * v - lr * g
            else:
                p += v


class Adam:

    def __init__(self, params, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params = params
        self.b1, self.b2, self.eps = beta1, beta2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads, lr):
        self.t += 1
        step = float(lr) * math.sqrt(1 - self.b2 ** self.t) / (1 - self.b1 ** self.t)
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * (g * g)
            p -= step * m / (np.sqrt(v) + self.eps)


def make_optimizer(name, params):
    name = name.lower()
    if name == 'sgd':
        return SGD(params)
    if name == 'momentum':
        return Momentum(params)
    if name == 'adam':
        return Adam(params)
    raise ValueError(f"Unknown optimizer '{name}' (choose sgd, momentum or adam)")