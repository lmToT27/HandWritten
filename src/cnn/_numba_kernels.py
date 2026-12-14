"""Optional CPU kernels for moving data around NumPy's BLAS operations."""

import numpy as np
from numba import njit, prange


@njit(cache=True, parallel=True)
def pack_patches(padded, patches):
    batches, height, width, kernel, _, channels = patches.shape
    for n in prange(batches):
        for y in range(height):
            for x in range(width):
                for i in range(kernel):
                    for j in range(kernel):
                        for c in range(channels):
                            patches[n, y, x, i, j, c] = padded[n, y + i, x + j, c]


@njit(cache=True, parallel=True)
def add_patch_gradients(patches, gradient):
    batches, height, width, kernel, _, channels = patches.shape
    pad = kernel // 2
    # Each worker owns an entire image. Overlapping patches never race.
    for n in prange(batches):
        for i in range(kernel):
            for j in range(kernel):
                for y in range(max(0, pad - i), min(height, height + pad - i)):
                    for x in range(max(0, pad - j), min(width, width + pad - j)):
                        for c in range(channels):
                            gradient[n, y + i - pad, x + j - pad, c] += patches[n, y, x, i, j, c]


@njit(cache=True, parallel=True)
def relu_pool_forward(inputs, pooled, winners):
    batches, height, width, channels = pooled.shape
    for n in prange(batches):
        for y in range(height):
            for x in range(width):
                for c in range(channels):
                    best = inputs[n, 2 * y, 2 * x, c]
                    winner = 0
                    for slot in range(1, 4):
                        value = inputs[n, 2 * y + slot // 2, 2 * x + slot % 2, c]
                        if value > best or np.isnan(value):
                            best = value
                            winner = slot
                    if np.isnan(best):
                        winner = 4
                    elif best <= 0:
                        best = 0
                        winner = 4
                    pooled[n, y, x, c] = best
                    winners[n, y, x, c] = winner


@njit(cache=True, parallel=True)
def relu_pool_backward(upstream, winners, gradient):
    batches, height, width, channels = winners.shape
    for n in prange(batches):
        for y in range(height):
            for x in range(width):
                for c in range(channels):
                    slot = winners[n, y, x, c]
                    if slot < 4:
                        gradient[n, 2 * y + slot // 2, 2 * x + slot % 2, c] = upstream[n, y, x, c]
