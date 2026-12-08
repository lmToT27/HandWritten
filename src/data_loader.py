import os
import numpy as np
import gzip

def load_emnist_raw(filename):
    """
    read .gz compressed file containing EMNIST images and return them as uint8.
    """
    with gzip.open(filename, 'rb') as f:
        data = np.frombuffer(f.read(), dtype=np.uint8, offset=16) 
    data = data.reshape(-1, 28, 28)
    # EMNIST images are stored transposed: rotate + flip == transpose -> upright image
    data = np.rot90(data, k = 1, axes = (2, 1))
    data = np.flip(data, axis = 2)
    return np.ascontiguousarray(data.reshape(-1, 784))

def load_emnist_images(filename):
    """
    read .gz compressed file containing EMNIST images.
    returns a normalized float matrix of shape (784, m).
    """
    return load_emnist_raw(filename).T / 255.0

def load_emnist_labels(filename):
    """
    read .gz compressed file containing labels.
    """
    with gzip.open(filename, 'rb') as f:
        data = np.frombuffer(f.read(), dtype=np.uint8, offset=8)
    return data

def load_mapping(filename):
    """
    read emnist-balanced-mapping.txt to map from class index to ASCII character
    """
    mapping = {}
    with open(filename, 'r') as f:
        for line in f:
            val = list(map(int, line.strip().split()))
            if len(val) >= 2:
                mapping[val[0]] = chr(val[1])
    return mapping

def split_paths(data_dir, split):
    """
    return (images_path, labels_path) of an EMNIST Balanced split ('train' or 'test').
    """
    return (os.path.join(data_dir, f"emnist-balanced-{split}-images-idx3-ubyte.gz"),
            os.path.join(data_dir, f"emnist-balanced-{split}-labels-idx1-ubyte.gz"))

def load_split(data_dir, split):
    """
    load one split as raw arrays: X uint8 (m, 784), Y uint8 (m,).
    returns (None, None) if the files of that split are missing.
    """
    img_path, lbl_path = split_paths(data_dir, split)
    if not (os.path.exists(img_path) and os.path.exists(lbl_path)):
        return None, None
    X = load_emnist_raw(img_path)
    Y = load_emnist_labels(lbl_path)
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"{split}: {X.shape[0]} images but {Y.shape[0]} labels")
    return X, Y

def train_val_split(X, Y, val_ratio, seed=42):
    """
    stratified split
    """
    if val_ratio <= 0:
        return X, Y, None, None
    rng = np.random.default_rng(seed)
    val_idx = []
    for c in np.unique(Y):
        idx = np.flatnonzero(Y == c)
        rng.shuffle(idx)
        val_idx.append(idx[:int(round(len(idx) * val_ratio))])
    val_idx = np.sort(np.concatenate(val_idx))
    mask = np.ones(len(Y), dtype=bool)
    mask[val_idx] = False
    return X[mask], Y[mask], X[val_idx], Y[val_idx]

def to_input(X_raw, dtype=np.float32):
    """uint8 rows (b, 784) -> normalized model input of shape (784, b)."""
    return X_raw.T.astype(dtype) / 255.0