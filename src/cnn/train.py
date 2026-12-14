import os
import sys
import time

import numpy as np

from src.data_loader import load_split, train_val_split
from src.optimizers import make_optimizer
from src.cnn.model import CNN


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT, "dataset")
SAVE_PATH = os.path.join(ROOT, "saved_models", "cnn_weights.npz")
BASELINE_SAVE_PATH = os.path.join(ROOT, "saved_models", "cnn_2conv_weights.npz")
DEEP_SAVE_PATH = os.path.join(ROOT, "saved_models", "cnn_3conv_weights.npz")

DEFAULT_LR = {"sgd": 0.1, "momentum": 0.01, "adam": 1e-3}


def to_batch(X_raw):
    # uint8 rows (b, 784) -> float32 rows (b, 784) in [0, 1]
    return X_raw.astype(np.float32) / 255.0

def shift_training_images(images, max_shift, rng):
    """Translate a random half of a batch in expectation, with a zero-filled border."""
    selected = np.flatnonzero(rng.random(len(images)) < 0.5)
    if not selected.size:
        return images

    shifts = rng.integers(-max_shift, max_shift + 1, size=(len(selected), 2))
    padded = np.pad(images[selected].reshape(-1, 28, 28),
                    ((0, 0), (max_shift, max_shift), (max_shift, max_shift)))
    positions = np.arange(28) + max_shift
    rows = positions[None, :, None] - shifts[:, 0, None, None]
    cols = positions[None, None, :] - shifts[:, 1, None, None]
    translated = padded[np.arange(len(selected))[:, None, None], rows, cols]
    augmented = images.copy()
    augmented[selected] = translated.reshape(-1, 784)
    return augmented

def get_predictions(P):
    # P: probabilities (b, 47)
    return np.argmax(P, axis=1)

def get_accuracy(predictions, Y):
    return np.mean(predictions == Y)

def cross_entropy(P, Y):
    # mean cross entropy loss
    p = P[np.arange(Y.size), Y]
    return -np.mean(np.log(np.maximum(p, 1e-12)))

def evaluate(model, X, Y, batch_size=128):
    loss_sum, correct = 0.0, 0
    for s in range(0, len(Y), batch_size):
        P, yb = model.forward(to_batch(X[s:s + batch_size])), Y[s:s + batch_size]
        loss_sum += cross_entropy(P, yb) * yb.size
        correct += int(np.sum(get_predictions(P) == yb))
    return loss_sum / len(Y), correct / len(Y)


def train_model(optimizer="adam", lr=None, epochs=15, batch_size=128,
                val_ratio=0.1, patience=4, lr_patience=3, lr_decay=0.5,
                seed=42, data_dir=DATA_DIR, save_path=None, *, augment_shift=0,
                conv_layers=2, use_numba=False):

    lr = DEFAULT_LR[optimizer.lower()] if lr is None else lr
    if val_ratio <= 0:
        raise ValueError("val_ratio must be > 0")
    if not 0 <= augment_shift < 28:
        raise ValueError("augment_shift must be between 0 and 27")
    if save_path is None:
        save_path = DEEP_SAVE_PATH if conv_layers == 3 else BASELINE_SAVE_PATH

    model = CNN(seed=seed, conv_layers=conv_layers, use_numba=use_numba)

    print("Loading dataset...")
    X, Y = load_split(data_dir, "train")
    if X is None:
        raise FileNotFoundError(f"EMNIST train files not found in {data_dir}")
    X_tr, Y_tr, X_val, Y_val = train_val_split(X, Y, val_ratio, seed=seed)
    X_te, Y_te = load_split(data_dir, "test")
    print(f"  train: {len(Y_tr)}  |  val: {len(Y_val)}"
          f"  |  test: {len(Y_te) if Y_te is not None else 'not found'}")

    opt = make_optimizer(optimizer, model.params)
    rng = np.random.default_rng(seed)
    # A dedicated RNG keeps the batch order the same as the baseline.
    augmentation_rng = np.random.default_rng([seed, 1]) if augment_shift else None
    m = len(Y_tr)
    show_progress = sys.stdout.isatty()

    print(f"\n{model.summary()}")
    backend = "NumPy + Numba" if use_numba else "NumPy"
    print(f"\nTraining: optimizer={optimizer}, lr={lr:g}, batch_size={batch_size}, "
          f"max epochs={epochs}, patience={patience}, backend={backend}")
    if augmentation_rng is not None:
        print(f"Training augmentation: random shifts up to {augment_shift} px per axis, p=0.5")
    print("-" * 84)
    print(f"{'epoch':>10} | {'train loss':>10} {'train acc':>10} | "
          f"{'val loss':>10} {'val acc':>10} | {'lr':>10} | {'time':>10}")
    print("-" * 84)

    best_acc, best_epoch, best_state, bad_epochs = -1.0, 0, None, 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        perm = rng.permutation(m)
        loss_sum, correct = 0.0, 0

        for b, start in enumerate(range(0, m, batch_size)):
            idx = perm[start:start + batch_size]
            raw_batch = X_tr[idx]
            if augmentation_rng is not None:
                raw_batch = shift_training_images(raw_batch, augment_shift, augmentation_rng)
            X_batch, Y_batch = to_batch(raw_batch), Y_tr[idx]

            P = model.forward(X_batch, training=True)
            loss_sum += cross_entropy(P, Y_batch) * Y_batch.size
            correct += int(np.sum(get_predictions(P) == Y_batch))

            opt.step(model.backward(Y_batch), lr)

            if show_progress and b % 50 == 0:      
                done = start + len(idx)
                print(f"\r{epoch:>10} | {loss_sum / done:>10.4f} {correct / done * 100:>9.2f}% "
                      f"| {done * 100 // m:>3d}% ...", end="", flush=True)

        train_loss, train_acc = loss_sum / m, correct / m
        val_loss, val_acc = evaluate(model, X_val, Y_val)
        improved = val_acc > best_acc
        if improved:
            best_acc, best_epoch, bad_epochs = val_acc, epoch, 0
            best_state = model.get_state()
            model.save(save_path)
        else:
            bad_epochs += 1

        print(("\r" if show_progress else "") +
              f"{epoch:>10} | {train_loss:>10.4f} {train_acc * 100:>9.2f}% | "
              f"{val_loss:>10.4f} {val_acc * 100:>9.2f}% | {lr:>10.2g} | "
              f"{time.time() - t0:>9.1f}s" + ("  *" if improved else ""))

        if bad_epochs >= patience:
            print(f"Early stopping: no improvement for {patience} epochs.")
            break
        if bad_epochs and bad_epochs % lr_patience == 0:
            lr *= lr_decay

    print("-" * 84)
    if best_state is None:
        print("No epoch finished, nothing saved.")
        return None

    model.set_state(best_state)
    print(f"Best epoch: {best_epoch}  (val acc {best_acc * 100:.2f}%)")
    if Y_te is not None:
        test_loss, test_acc = evaluate(model, X_te, Y_te)
        print(f"Test: loss {test_loss:.4f}  |  acc {test_acc * 100:.2f}%")
    print(f"Model saved to: {save_path}")
    return model
