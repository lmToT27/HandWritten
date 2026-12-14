import numpy as np
import os
import time
# TODO: Import functions from src.mlp.model (init_params, forward_prop, backward_prop)
from src.mlp.model import init_params, forward_prop, backward_prop
# TODO: Import data loading functions from src.data_loader
from src.data_loader import load_split, train_val_split, to_input
# TODO: Import optimizer
from src.optimizers import make_optimizer


# DATA PATH
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/mlp/train.py -> repo root
DATA_DIR = os.path.join(ROOT, "dataset")
SAVE_PATH = os.path.join(ROOT, "saved_models", "mlp_weights.npz")

# MODEL
PARAM_NAMES = ("W1", "b1", "W2", "b2")
DEFAULT_LR = {"sgd": 0.1, "momentum": 0.01, "adam": 1e-3}

### Using Optimizer instead update params
def update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha):
    # TODO: Update weights using Gradient Descent formula: W = W - alpha * dW
    W1 = W1 - alpha * dW1
    b1 = b1 - alpha * db1
    W2 = W2 - alpha * dW2
    b2 = b2 - alpha * db2
    # TODO: Return updated W1, b1, W2, b2
    return W1, b1, W2, b2

def get_predictions(A2):
    # TODO: Use np.argmax to get the class with the highest probability at the output layer (axis=0)
    return np.argmax(A2, axis=0)

def get_accuracy(predictions, Y):
    # TODO: Calculate the percentage of correct predictions compared to the actual Y
    return np.mean(predictions == Y)

def cross_entropy(A2, Y):
    # mean cross entropy loss calculate
    p = A2[Y, np.arange(Y.size)]
    return -np.mean(np.log(np.maximum(p, 1e-12)))

def evaluate(params, X, Y, batch_size=4096):
    loss_sum, correct = 0.0, 0
    for s in range(0, len(Y), batch_size):
        xb, yb = to_input(X[s:(s + batch_size)]), Y[s:(s + batch_size)]
        A2 = forward_prop(*params, xb)[3]
        loss_sum += cross_entropy(A2, yb) * yb.size
        correct += int(np.sum(get_predictions(A2) == yb))
    return loss_sum / len(Y), correct / len(Y)


def save_params(params, path=SAVE_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **dict(zip(PARAM_NAMES, params)))


def train_model(optimizer = "adam", lr = None, epochs = 50, batch_size = 256,
                val_ratio = 0.1, patience = 8, lr_patience = 3, lr_decay = 0.5,
                seed = 42, data_dir = DATA_DIR, save_path = SAVE_PATH):

    lr = DEFAULT_LR[optimizer.lower()] if lr is None else lr
    if val_ratio <= 0:
        raise ValueError("val_ratio must be > 0")
    # TODO: Call function to load images and labels (X_train, Y_train)
    print("Loading dataset...")

    X, Y = load_split(data_dir, "train")
    X_tr, Y_tr, X_val, Y_val = train_val_split(X, Y, val_ratio, seed=seed)
    X_te, Y_te = load_split(data_dir, "test")

    print(f"  train: {len(Y_tr)}  |  val: {len(Y_val)}"
          f"  |  test: {len(Y_te)}")

    np.random.seed(seed)
    params = [p.astype(np.float32) for p in init_params()]
    opt = make_optimizer(optimizer, params)
    rng = np.random.default_rng(seed)
    m = len(Y_tr)

    print(f"\nTraining: optimizer={optimizer}, lr={lr:g}, batch_size={batch_size}, "
          f"max epochs={epochs}, patience={patience}")
    print("-" * 84)
    print(f"{'epoch':>10} | {'train loss':>10} {'train acc':>10} | "
          f"{'val loss':>10} {'val acc':>10} | {'lr':>10} | {'time':>10}")
    print("-" * 84)

    best_acc, best_epoch, best_params, bad_epochs = -1.0, 0, None, 0
    for epoch in range(1, epochs + 1):
            t0 = time.time()
            perm = rng.permutation(m)
            loss_sum, correct = 0.0, 0

            for start in range(0, m, batch_size):
                idx = perm[start:start + batch_size]
                X_batch, Y_batch = to_input(X_tr[idx]), Y_tr[idx]

                Z1, A1, Z2, A2 = forward_prop(*params, X_batch)
                loss_sum += cross_entropy(A2, Y_batch) * Y_batch.size
                correct += int(np.sum(get_predictions(A2) == Y_batch))

                grads = backward_prop(Z1, A1, Z2, A2, params[0], params[2], X_batch, Y_batch)
                opt.step(grads, lr)  # updates params 

            train_loss, train_acc = loss_sum / m, correct / m
            line = f"{epoch:>10} | {train_loss:>10.4f} {train_acc * 100:>9.2f}% | "

            val_loss, val_acc = evaluate(params, X_val, Y_val)
            improved = val_acc > best_acc
            if improved:
                best_acc, best_epoch, bad_epochs = val_acc, epoch, 0
                best_params = [p.copy() for p in params]
                save_params(best_params, save_path)
            else:
                bad_epochs += 1

            print(line + f"{val_loss:>10.4f} {val_acc * 100:>9.2f}% | {lr:>10.2g} | "
                  f"{time.time() - t0:>9.1f}s" + ("  *" if improved else ""))

            if bad_epochs >= patience:
                print(f"Early stopping: no improvement for {patience} epochs.")
                break
            if bad_epochs and bad_epochs % lr_patience == 0:
                lr *= lr_decay

    print("-" * 84)
    if best_params is None:
        print("No epoch finished, nothing saved.")
        return None

    print(f"Best epoch: {best_epoch}  (val acc {best_acc * 100:.2f}%)")
    test_loss, test_acc = evaluate(best_params, X_te, Y_te)
    print(f"Test: loss {test_loss:.4f}  |  acc {test_acc * 100:.2f}%")
    print(f"Model saved to: {save_path}")
    return best_params