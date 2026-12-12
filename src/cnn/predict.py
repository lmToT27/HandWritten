import os

from src.cnn.model import CNN
from src.cnn.train import SAVE_PATH
from src.preprocess import preprocess_image, show_prediction


def predict_image(image_path, weights=SAVE_PATH):
    if not os.path.exists(weights):
        raise FileNotFoundError(f"No CNN weights at {weights}. "
                                f"Train first: python main.py --model cnn --mode train")
    model = CNN.load(weights)

    X = preprocess_image(image_path).reshape(1, 784)    # one sample, same layout as training: (1, 784)
    probs = model.forward(X)[0]                         # probabilities of the 47 classes
    return show_prediction(probs, "cnn")