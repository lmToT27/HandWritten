# Handwritten Character Recognition on EMNIST

**Course:** Introduction to Artificial Intelligence

**Project release:** v1.0.0

**Models:** NumPy Multi-Layer Perceptron and Convolutional Neural Network

| Group member | Student ID |
| --- | --- |
| Hoàng Văn Trà | 202516623 |
| Lê Minh Tuấn | 202516630 |
| Nguyễn Phúc Khánh | 202516576 |
| Nguyễn Trí Đại | 202516531 |
| Hà Thanh Tùng | 202516633 |
| Simon Vanden Auweele | 20260032S |

## Abstract

This project classifies an image of a single handwritten English letter or digit into one of the 47 EMNIST Balanced classes. We implemented two neural networks from scratch in NumPy: a Multi-Layer Perceptron (MLP) and a Convolutional Neural Network (CNN). Release v1.0.0 ships both trained models and a Tkinter application that runs them side by side on the same drawing or imported image. On the official test split of 18,800 images, the MLP achieved **84.38%** top-1 accuracy and the CNN achieved **87.90%**. The CNN correctly classified 662 more test images overall, while both models continued to confuse visually similar characters such as `O` and `0`.

## 1. Problem and objectives

A person may write the same character with a different size, stroke width, or angle. Some distinct classes have similar shapes, especially when the character appears by itself. We treat recognition as supervised image classification. Each labeled image contains one character, and the output is the class with the highest predicted probability. The project has two objectives: implement the mathematics of neural-network training directly and compare the behavior of two architectures on a common benchmark and in an interactive demo. The system assumes the input has already been isolated to one character.

## 2. Dataset and preprocessing

EMNIST Balanced consists of 131,600 grayscale images at 28 × 28 pixels across 47 balanced classes. The original training split contains 112,800 images, and the held-out test split contains 18,800 images. Fifteen pairs of uppercase and lowercase letters share labels, so `O` and `o` belong to the same class while `F` and `f` remain distinct. [1, 2]

| Split used by the training code | Images | Images per class | Role |
| --- | ---: | ---: | --- |
| Training | 101,520 | 2,160 | Update model parameters |
| Validation | 11,280 | 240 | Select a checkpoint and monitor training |
| Official test | 18,800 | 400 | Measure final performance |

The loader reads compressed IDX files, corrects image orientation through rotation and flipping, and stores the images as unsigned 8-bit pixels. Both training pipelines use a stratified 90/10 split of the official training data with seed 42. Pixels are converted to floating-point values in the range 0–1 in each batch. The mapping file connects the class indices to display characters.

External image input is converted to grayscale, inverted when the background is light, and cropped around the foreground identified with Otsu thresholding. Padding preserves the aspect ratio. The image is smoothed and resized to fit a 24 × 24 area inside a 28 × 28 frame. For eligible mouse drawings, the desktop application first redraws the recorded strokes at a standard pen thickness. Both models in the application receive the same resulting image.

## 3. Model design

| Stage | MLP baseline | CNN |
| --- | --- | --- |
| Input | Flattened vector of 784 values | 28 × 28 × 1 image |
| Feature extraction | Dense layer with 256 units and ReLU | Two 3 × 3 convolution blocks with 16 and 32 filters, each followed by ReLU and 2 × 2 max pooling |
| Classification head | Dense layer with 47 outputs | Flatten 7 × 7 × 32 features, then dense layer with 128 units, ReLU, dropout (0.25), and a 47-output dense layer |
| Output | Softmax over 47 classes | Softmax over 47 classes |
| Trainable parameters | 213,039 | 211,695 |

For the MLP, every hidden unit combines all input pixels using learned weights and a bias. ReLU keeps positive activations and sets negative ones to zero. The CNN preserves the spatial layout through both convolution blocks. Each filter uses the same weights at every position, so the network can detect a local pattern such as an edge in different parts of the image. Pooling reduces the spatial dimensions from 28 × 28 to 14 × 14 and then to 7 × 7. [3]

The CNN uses `im2col` to arrange overlapping image patches in a matrix and compute filter responses with a matrix multiplication. The implementation includes the backward passes for convolution, max pooling, dense layers, and the other component layers. Dropout operates during training. At inference, the CNN uses all hidden units.

## 4. Training method

Both models use He initialization and shuffled mini-batches. The forward pass produces scores for 47 classes. Stable softmax subtracts the highest score before exponentiation and turns the scores into probabilities. Categorical cross-entropy averages the negative log probability assigned to the correct class. Backpropagation starts with the difference between the predicted probabilities and the one-hot target, then applies the chain rule to compute the parameter gradients.

| Default setting | MLP | CNN |
| --- | ---: | ---: |
| Optimizer | Adam | Adam |
| Initial learning rate | 0.001 | 0.001 |
| Mini-batch size | 256 | 128 |
| Maximum epochs | 50 | 15 |
| Early-stopping patience | 8 epochs | 4 epochs |

The training loop monitors validation accuracy after each epoch and saves a checkpoint whenever it improves. The learning rate is halved after three consecutive epochs without improvement, provided training continues. The training code also supports SGD and momentum. According to the original training runs documented in the repository, the MLP reached its best validation accuracy at epoch 24 (84.44%), and the CNN reached its best at epoch 15 (88.46%).

## 5. Desktop application

The Tkinter application lets a user draw a character with the mouse or load an image from disk. It shows the 28 × 28 input used by both models, then displays each predicted class, its softmax score, the model inference time, and the eight most probable classes. An indicator shows whether the two predictions agree. The canvas supports erasing, undoing an ordinary pen stroke, and clearing the drawing.

```text
Mouse drawing or imported image → Normalized 28 × 28 preview
                                        ├─ CNN → Prediction and scores
                                        └─ MLP → Prediction and scores
```

The displayed inference time measures each model's forward pass and related array operations. The displayed confidence is the model's softmax score, which can remain high for an incorrect prediction. The interface therefore helps inspect individual cases, while accuracy on labeled data measures aggregate performance.

## 6. Results

The bundled v1.0.0 checkpoints were loaded and evaluated on all 18,800 official test images. Each model was evaluated in inference mode with the same EMNIST orientation correction and pixel normalization. Top-1 accuracy is the proportion of test images whose most probable class matches the label.

| Model | Trainable parameters | Correct test predictions | Test accuracy | Mean test cross-entropy |
| --- | ---: | ---: | ---: | ---: |
| MLP | 213,039 | 15,864 / 18,800 | 84.38% | 0.5136 |
| CNN | 211,695 | 16,526 / 18,800 | **87.90%** | **0.3666** |

The CNN gained **3.52 percentage points** while using a similar number of parameters. Its use of local filters is well suited to images composed of strokes. The comparison measures the released models as trained. Different batch sizes and training schedules limit what can be attributed to the architecture alone.

Some errors persisted even though the CNN improved overall. For example, `O/o` was classified as `0` in 140 test images by the MLP and 158 by the CNN. `L` was classified as `1` in 136 images by the MLP and 139 by the CNN. Misclassifications between `F` and `f` occurred in both directions. These examples show why overall accuracy should be read alongside per-class errors.

The desktop demo was checked for drawing, input preview, predictions from both models, undo, image import, erasing, and clearing. Both command-line models also recognized a generated image of the digit `7`. This checks the end-to-end workflow. The benchmark results above come from the labeled EMNIST test split.

## 7. Reproducing the demo

From the release repository, install the dependencies and open the Tkinter window. Use a Python environment with Tkinter and a graphical desktop.

```bash
python -m pip install -r requirements.txt
python main.py --mode app
```

The trained weights are included. To classify a single image from the terminal, use either model name.

```bash
python main.py --mode test --model cnn --image path/to/character.png
python main.py --mode test --model mlp --image path/to/character.png
```

Retraining requires the EMNIST Balanced training and test IDX files in `dataset/`. The official training entry points are `python main.py --mode train --model mlp` and `python main.py --mode train --model cnn`. Training writes new checkpoints to the model's path in `saved_models/`. Dataset details and all available options are documented in the [project README](../README.md).

## 8. Limitations and conclusion

Release v1.0.0 recognizes one isolated character. Words and lines would require additional segmentation or a model that predicts sequences. EMNIST accuracy also leaves open how well the models generalize to mouse drawings, photographs, or unfamiliar writing styles. A separate labeled set of user-drawn characters, more detailed per-class metrics, and augmentation for small shifts and rotations would support that evaluation.

The project connects a NumPy implementation of supervised learning to a usable desktop demo. The MLP provides a straightforward baseline, and the CNN delivers higher accuracy on the official test split. The side-by-side interface makes it possible to inspect where the two models agree and where visually similar characters still cause errors.

## References

1. National Institute of Standards and Technology. [The EMNIST Dataset](https://www.nist.gov/itl/products-and-services/emnist-dataset).
2. Cohen, G., Afshar, S., Tapson, J., and van Schaik, A. (2017). [EMNIST: An Extension of MNIST to Handwritten Letters](https://arxiv.org/abs/1702.05373).
3. Torralba, A., Isola, P., and Freeman, W. T. [Foundations of Computer Vision, Chapter 24: Convolutional Neural Nets](https://visionbook.mit.edu/convolutional_neural_nets.html).
