import os

import numpy as np

from src.data_loader import load_mapping

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAPPING_PATH = os.path.join(ROOT, "dataset", "emnist-balanced-mapping.txt")
MERGED_CASE = set("CIJKLMOPSUVWXYZ")

CONFUSION_GROUPS = ["0OD", "1IL", "Ff", "9gq", "5S", "2Z", "6bG",
                    "Tt", "4Y", "UV", "8B", "Ce", "Qa"]

OTHER_MIN_PROB = 0.05

def label(ch):
    """display name of a class: 'O' -> "'O' / 'o'", '5' -> "'5'"."""
    return f"'{ch}' / '{ch.lower()}'" if ch in MERGED_CASE else f"'{ch}'"


def preprocess_image(image_path):
    """
    any image -> EMNIST-like image (28, 28) float32 in [0, 1], white character on black,
    cropped, centred, aspect ratio kept, 2-pixel border.
    Each model reshapes it to its own input: MLP -> (784, 1), CNN -> (1, 784).
    """
    import cv2

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    if np.mean(img) > 127:                      # light background
        img = cv2.bitwise_not(img)

    _, mask = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        raise ValueError(f"No character found in {image_path}")
    img = np.where(mask > 0, img, 0).astype(np.uint8)

    img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]    # crop to the character
    h, w = img.shape
    side = max(h, w)
    square = np.zeros((side, side), np.uint8)                  # pad to a square: keep aspect ratio
    top, left = (side - h) // 2, (side - w) // 2
    square[top:top + h, left:left + w] = img

    square = cv2.GaussianBlur(square, (0, 0), side / 40)
    small = cv2.resize(square, (24, 24), interpolation=cv2.INTER_AREA)
    out = np.zeros((28, 28), np.float32)
    out[2:26, 2:26] = small                                    # 24x24 inside a 28x28 frame
    out /= max(out.max(), 1.0)
    return out


def show_prediction(probs, model_name=""):
    """print the predicted character and the similar ones from probs (47,); returns the character."""
    mapping = load_mapping(MAPPING_PATH)
    class_index = int(np.argmax(probs))
    character = mapping[class_index]
    prefix = f"[{model_name}] " if model_name else ""
    print(f"{prefix}Model predicted: {label(character)}  "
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
