import os
import numpy as np
import cv2
from src.model import forward_prop
from src.train import get_predictions, DATA_DIR, SAVE_PATH
from src.data_loader import load_mapping

MAPPING_PATH = os.path.join(DATA_DIR, "emnist-balanced-mapping.txt")

MERGED_CASE = set("CIJKLMOPSUVWXYZ")

CONFUSION_GROUPS = ["0OD", "1IL", "Ff", "9gq", "5S", "2Z", "6bG",
                    "Tt", "4Y", "UV", "8B", "Ce", "Qa"]

OTHER_MIN_PROB = 0.05


def label(ch):
    """display name of a class: 'O' -> "'O' / 'o'", '5' -> "'5'"."""
    return f"'{ch}' / '{ch.lower()}'" if ch in MERGED_CASE else f"'{ch}'"


def preprocess_image(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    if np.mean(img) > 127:
        img = cv2.bitwise_not(img)

    _, mask = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        raise ValueError(f"No character found in {image_path}")
    img = np.where(mask > 0, img, 0).astype(np.uint8)

    img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = img.shape
    side = max(h, w)
    square = np.zeros((side, side), np.uint8)
    top, left = (side - h) // 2, (side - w) // 2
    square[top:top + h, left:left + w] = img

    square = cv2.GaussianBlur(square, (0, 0), side / 40)
    small = cv2.resize(square, (24, 24), interpolation=cv2.INTER_AREA)
    out = np.zeros((28, 28), np.float32)
    out[2:26, 2:26] = small
    out /= max(out.max(), 1.0) 

    return out.reshape(784, 1)


def predict_image(image_path):
    data = np.load(SAVE_PATH)
    W1, b1, W2, b2 = data["W1"], data["b1"], data["W2"], data["b2"]

    X = preprocess_image(image_path)
    _, _, _, A2 = forward_prop(W1, b1, W2, b2, X)
    probs = A2[:, 0]
    class_index = int(get_predictions(A2)[0])

    mapping = load_mapping(MAPPING_PATH)
    character = mapping[class_index]
    print(f"Model predicted: {label(character)}  "
          f"(class index: {class_index}, confidence: {probs[class_index] * 100:.2f}%)")

    index_of = {ch: i for i, ch in mapping.items()}
    candidates = {class_index}
    for group in CONFUSION_GROUPS:
        if character in group:
            candidates.update(index_of[ch] for ch in group)
    candidates.update(int(i) for i in np.flatnonzero(probs >= OTHER_MIN_PROB))

    if len(candidates) > 1:
        print("Similar characters:")
        for i in sorted(candidates, key=lambda i: -probs[i]):
            mark = "  <- prediction" if i == class_index else ""
            print(f"  {label(mapping[i]):<12} {probs[i] * 100:6.2f}%{mark}")

    return character
