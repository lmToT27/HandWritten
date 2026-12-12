import os

import numpy as np

from src.mlp.model import forward_prop
from src.mlp.train import SAVE_PATH
from src.preprocess import preprocess_image, show_prediction


def predict_image(image_path, weights=SAVE_PATH):
    if not os.path.exists(weights):
        raise FileNotFoundError(f"No MLP weights at {weights}. "
                                f"Train first: python main.py --model mlp --mode train")
    data = np.load(weights)
    W1, b1, W2, b2 = data["W1"], data["b1"], data["W2"], data["b2"]

    X = preprocess_image(image_path).reshape(784, 1)   # one sample as a column: (784, 1)
    _, _, _, A2 = forward_prop(W1, b1, W2, b2, X)       # A2: (47, 1)
    return show_prediction(A2[:, 0], "mlp")
