# EMNIST Handwritten Character Recognition — Pure NumPy

**Course project.** [Final report for Overleaf](docs/PROJECT_REPORT.tex) · [Original v1.0.0 report](docs/PROJECT_REPORT.md)

An **Introduction to Artificial Intelligence** coursework project that implements two neural networks — a **Multi-Layer Perceptron (MLP)** and a **Convolutional Neural Network (CNN)** — entirely from scratch using **NumPy**.

The project performs handwritten character recognition using the **EMNIST Balanced** dataset, supporting **47 character classes**, including digits and English letters.

> **No Deep Learning frameworks are used.**  
> The neural networks, convolution, pooling, forward propagation, backpropagation, optimizers, and activation functions are implemented using mathematical operations with NumPy.

---

## Key Features

- **Pure Mathematics**
  - Matrix-based forward propagation
  - Backpropagation
  - Gradient descent
  - ReLU activation
  - Softmax output layer
  - Cross-entropy loss

- **Memory Optimized**
  - Reads EMNIST data directly from compressed `.gz` files
  - Stores loaded images as `uint8` and converts each mini-batch to normalized `float32` values

- **47 Character Classes**
  - Based on the EMNIST Balanced dataset
  - Supports digits and English alphabet characters

- **Two Models**
  - `--model mlp`: the original MLP (784 → 256 → 47)
  - `--model cnn`: a small CNN (2 convolution blocks + 2 dense layers)
  - Each model lives in its own folder (`src/mlp/`, `src/cnn/`) and exposes the same two functions, `train_model()` and `predict_image()`

- **Command-Line Interface**
  - Easily switch between training and inference modes, and between models
  - Simple commands for running the project

- **Real-World Inference**
  - Predict characters from user-provided `.png` images
  - Supports images drawn using tools such as Microsoft Paint or Excalidraw

- **Interactive Drawing GUI (Tkinter)**
  - Draw characters directly with the mouse and watch predictions update in real time
  - Side-by-side live comparison of **CNN** and **MLP** (predicted character, confidence, inference latency, and Top-8 probability bars)
  - Live `28 × 28` EMNIST-normalized input preview, right-click eraser, stroke undo (`Ctrl+Z`), clear (`Esc`), and external image loader

---

## Project Structure

```text
HandWritten/
├── dataset/
│   ├── emnist-balanced-train-images-idx3-ubyte.gz
│   ├── emnist-balanced-train-labels-idx1-ubyte.gz
│   ├── emnist-balanced-test-images-idx3-ubyte.gz
│   ├── emnist-balanced-test-labels-idx1-ubyte.gz
│   └── emnist-balanced-mapping.txt
│
├── saved_models/
│   ├── mlp_weights.npz
│   └── cnn_weights.npz
│
├── src/
│   ├── app.py              # Interactive Tkinter GUI comparing MLP and CNN live
│   ├── data_loader.py      # Reads EMNIST, train/validation split (shared)
│   ├── optimizers.py       # SGD, Momentum, Adam (shared)
│   ├── preprocess.py       # Image preprocessing and result display for inference (shared)
│   │
│   ├── mlp/                # Multi-Layer Perceptron
│   │   ├── model.py        # Forward / backward propagation
│   │   ├── train.py        # Training loop for the MLP
│   │   └── predict.py      # Inference with the MLP
│   │
│   └── cnn/                # Convolutional Neural Network
│       ├── layers.py       # Conv2D, MaxPool2D, Dense, ReLU, Dropout, Reshape, Flatten
│       ├── model.py        # CNN built from the layers, save / load
│       ├── train.py        # Training loop for the CNN
│       └── predict.py      # Inference with the CNN
│
├── main.py                 # Main CLI entry point (--mode, --model)
├── requirements.txt        # Python dependencies
├── .gitignore              # Git ignore rules
└── README.md               # Project documentation
```

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/lmToT27/HandWritten.git
cd HandWritten
```

### 2. Install Dependencies

Install the required Python packages using:

```bash
pip install -r requirements.txt
```

---

## Dataset Preparation

This project uses the **EMNIST Balanced** dataset.

Download the dataset in `.gz` format from the official NIST repository and place the required files inside the `dataset/` directory.

The following files are required:

```text
dataset/
├── emnist-balanced-train-images-idx3-ubyte.gz
├── emnist-balanced-train-labels-idx1-ubyte.gz
├── emnist-balanced-test-images-idx3-ubyte.gz     # used for the final test accuracy
├── emnist-balanced-test-labels-idx1-ubyte.gz
└── emnist-balanced-mapping.txt
```

> **Note:** The dataset files are not included in this repository because of their size. They should also be excluded from Git using `.gitignore`.

---

## Usage

Every command takes `--model mlp` (default) or `--model cnn`.

### 1. Train the Model

```bash
python main.py --mode train                 # MLP
python main.py --mode train --model cnn     # CNN
```

Each epoch prints the train loss/accuracy and the validation loss/accuracy (10% of the training set).
The best epoch is kept (early stopping), its weights are saved, and the accuracy on the test set is printed at the end:

```text
saved_models/mlp_weights.npz     # --model mlp
saved_models/cnn_2conv_weights.npz  # --model cnn (two-layer training)
```

Optional training settings (options that are not given keep the defaults of the chosen model):

```bash
python main.py --mode train --model cnn --epochs 20 --batch-size 128 --optimizer adam --lr 1e-3
```

| Option | MLP default | CNN default |
|---|---|---|
| `--epochs` | 50 | 15 |
| `--batch-size` | 256 | 128 |
| `--optimizer` | adam | adam |
| `--lr` | 1e-3 (adam) | 1e-3 (adam) |

#### Three-layer CNN and optional Numba acceleration

Training uses two convolution layers by default. `--conv-layers 3` adds a 32-filter, 3 × 3 convolution with same padding before the second pooling step. The three-layer model has 220,943 parameters. The bundled checkpoint at `saved_models/cnn_weights.npz` contains the final three-layer model. A new three-layer training run saves to `saved_models/cnn_3conv_weights.npz` by default.

```bash
python main.py --mode train --model cnn --conv-layers 3 --epochs 25
```

For faster CPU training, install Numba in the same Python environment and enable its optional kernels with `--numba`. Both modes use NumPy arrays and NumPy matrix multiplication. The first accelerated run compiles the kernels and caches them.

```bash
python -m pip install numba
OPENBLAS_NUM_THREADS=4 NUMBA_NUM_THREADS=2 python main.py --mode train --model cnn --conv-layers 3 --epochs 25 --numba
```

For a comparison that isolates depth, use the same settings for both runs except `--conv-layers`. Add `--augment-shift 2` to both runs if you want training-only translations of up to two pixels on either axis. Use `--save-path` to save each experiment separately.

To predict with the bundled three-layer checkpoint, use `python main.py --mode test --model cnn --image path/to/character.png`. Add `--weights saved_models/cnn_3conv_weights.npz` to test a new training run. Checkpoints can be loaded without Numba.

---

### 2. Test the Model

To perform inference on a handwritten character, first create an image containing a single character.

The recommended format is:

- **PNG** image
- White character
- Black background
- One character per image

For example:

```text
       ███
      █   █
      █   █
      █████
      █   █
      █   █
```

Save the image as a `.png` file and run:

```bash
python main.py --mode test --image path/to/your_image.png
python main.py --mode test --model cnn --image path/to/your_image.png
```

Example:

```bash
python main.py --mode test --model cnn --image examples/A.png
```

The image is cropped, centred and resized like the EMNIST images, then the model prints its predicted character
and the similar-looking characters it hesitated between.

---

### 3. Interactive Drawing GUI (Live MLP vs CNN)

Launch the desktop drawing interface to test handwriting interactively and compare both models side by side:

```bash
python main.py --mode app
```

Running `python main.py` without arguments or `python main.py --mode ui` also opens the GUI. The two trained weight files ship with the project, so the GUI and image prediction commands can run before any dataset download. The GUI requires a desktop session and a Python installation with Tkinter. Some Linux distributions package Tkinter separately.

**Controls & Features:**
- **Left mouse drag**: Draw strokes on the canvas (predictions update live as you write)
- **Right mouse drag**: Eraser tool
- **`Ctrl + Z` / `Esc`**: Undo last stroke / Clear canvas
- **Open Image (`Mở ảnh...`)**: Load any `.png` / `.jpg` image file from disk to inspect both models' predictions visually
- **EMNIST Stroke Normalization & `28 × 28` Preview**: Automatically normalizes stroke thickness, crops, centers, and displays the exact `28 × 28` input tensor seen by both networks
- **Side-by-Side Comparison Cards**: Displays the top predicted character (highlighting EMNIST merged upper/lowercase classes such as `O / o`), confidence score, inference time (`ms`), Top-8 class probability bars for **CNN** and **MLP**, and an agreement indicator badge

---

## Model Architecture

Two models are available, both implemented entirely with NumPy.

### MLP (`--model mlp`)

The general pipeline is:

```text
EMNIST Image
     │
     ▼
Image Preprocessing
     │
     ▼
Flatten 28 × 28 → 784
     │
     ▼
Fully Connected Layer
     │
     ▼
ReLU Activation
     │
     ▼
Fully Connected Layer
     │
     ▼
Softmax
     │
     ▼
47 Character Classes
```

### Forward Propagation

The network computes the output using matrix operations:

```text
Z = XW + b
A = ReLU(Z)
```

The final layer applies Softmax to obtain class probabilities:

```text
P(y = i | x) = exp(zᵢ) / Σ exp(zⱼ)
```

### Backpropagation

The model calculates gradients using the chain rule and updates its parameters using gradient descent:

```text
W ← W - η ∂L/∂W
b ← b - η ∂L/∂b
```

where:

- `W` — weight matrix
- `b` — bias vector
- `L` — loss function
- `η` — learning rate

### CNN (`--model cnn`)

```text
Input (batch, 784) → reshape (batch, 28, 28, 1)
     │
Conv 3×3, 16 filters → ReLU → MaxPool 2×2        28×28 → 14×14        160 params
     │
Conv 3×3, 32 filters → ReLU → MaxPool 2×2        14×14 → 7×7        4,640 params
     │
Flatten 7 × 7 × 32 = 1568
     │
Fully Connected 1568 → 128 → ReLU → Dropout 0.25                    200,832 params
     │
Fully Connected 128 → 47 → Softmax                                    6,063 params
                                                          Total:    211,695 params
```

Convolutions use **im2col**: each 3×3 patch becomes a row of a matrix, so a convolution is a single matrix
multiplication. Backpropagation through every layer was checked against numerical gradients.

### Results

All three models were evaluated on the same 18,800-image EMNIST Balanced test set.

| Model | Parameters | Best epoch (val acc) | Correct predictions | Test accuracy |
|---|---:|---|---:|---:|
| MLP (bundled) | 213,039 | 24 (84.44%) | 15,864 | 84.38% |
| Two-layer CNN (v1.0.0 baseline) | 211,695 | 15 (88.46%) | 16,526 | 87.90% |
| Three-layer CNN (bundled) | 220,943 | 8 (88.90%) | 16,600 | **88.30%** |

The three-layer CNN classified 74 more test images correctly than the v1.0.0 CNN. The final report describes the model comparison and error analysis.

### Adding a New Model

1. Create a folder `src/<name>/` whose `__init__.py` exposes `train_model()` and `predict_image(image_path)`.
2. Add `<name>` to the `--model` choices in `main.py` and import it in the matching branch.

---

## Dataset

The project uses the **EMNIST Balanced** dataset.

Each image is:

```text
28 × 28 pixels
```

After flattening:

```text
28 × 28 = 784 input features
```

The output layer contains:

```text
47 classes
```

Each input pixel is normalized before being passed to the neural network.

---

## Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Matrix operations and neural network implementation |
| EMNIST Balanced | Handwritten character dataset |
| OpenCV | Image preprocessing and inference |
| Tkinter | Interactive live drawing GUI (`--mode app`) |
| Git | Version control |

---

## Development Team

| Member | Responsibility |
|---|---|
| **Simon Vanden Auweele** | Data Pipeline & Preprocessing |
| **Nguyen Phuc Khanh & Ha Thanh Tung** | Model Architecture & Algorithms |
| **Hoang Van Tra & Nguyen Tri Dai** | Training Loop & Optimization |
| **Le Minh Tuan & Tri Dai** | Integration, CLI & Inference |

---

## Project Goals

This project aims to demonstrate the fundamental mathematical principles behind neural networks without relying on high-level Deep Learning frameworks.

The main concepts covered include:

- Data preprocessing
- Feature normalization
- Matrix multiplication
- Convolution (im2col) and max pooling
- Forward propagation
- Activation functions
- Softmax classification
- Cross-entropy loss
- Backpropagation
- Gradient descent
- Mini-batch training
- Model serialization
- Image inference

---

## License

This project was developed for educational purposes as part of an **Introduction to Artificial Intelligence** coursework project.
