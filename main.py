import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="EMNIST Handwritten Recognition System using NumPy")
    parser.add_argument('--mode', type=str, choices=['train', 'test', 'app', 'ui'], default='app',
                        help="Select 'app'/'ui' to open the drawing GUI, 'train' to train, or 'test' to predict an image")
    parser.add_argument('--model', type=str, choices=['mlp', 'cnn'], default='mlp',
                        help="Which model to train / use (default: mlp)")
    parser.add_argument('--image', type=str, default=None,
                        help="Path to the image file (required when --mode is 'test')")

    # optional training options: when not given, each model keeps its own defaults
    parser.add_argument('--optimizer', type=str, choices=['sgd', 'momentum', 'adam'], default=None)
    parser.add_argument('--lr', type=float, default=None, help="learning rate")
    parser.add_argument('--epochs', type=int, default=None, help="max number of epochs")
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--augment-shift', type=int, default=None,
                        help="CNN training only: shift half the training images by up to this many pixels per axis (0–27)")
    parser.add_argument('--conv-layers', type=int, choices=[2, 3],
                        help="CNN training only: number of convolution layers (default: 2)")
    parser.add_argument('--numba', action='store_true', help="CNN training only: use optional Numba CPU kernels")
    parser.add_argument('--save-path', type=Path, default=None, help="output checkpoint path for training")
    parser.add_argument('--weights', type=Path, help="checkpoint path for image prediction")

    args = parser.parse_args()
    uses_cnn_options = args.augment_shift is not None or args.conv_layers is not None or args.numba
    if uses_cnn_options and (args.mode != 'train' or args.model != 'cnn'):
        parser.error("--augment-shift, --conv-layers and --numba require --mode train --model cnn")
    if args.augment_shift is not None and not 0 <= args.augment_shift < 28:
        parser.error("--augment-shift must be between 0 and 27")
    if args.save_path is not None and args.mode != 'train':
        parser.error("--save-path requires --mode train")
    if args.weights is not None and args.mode != 'test':
        parser.error("--weights requires --mode test")

    if args.mode in ('app', 'ui'):
        from src.app import run_app
        run_app()
        return

    # import only the chosen model: an unfinished CNN does not break the MLP and vice versa
    if args.model == 'mlp':
        from src import mlp as model
    else:
        from src import cnn as model

    if args.mode == 'train':
        print(f"Starting training process ({args.model})...")
        options = {"optimizer": args.optimizer, "lr": args.lr,
                   "epochs": args.epochs, "batch_size": args.batch_size}
        if args.save_path is not None:
            options["save_path"] = args.save_path.absolute()
        if args.augment_shift is not None:
            options["augment_shift"] = args.augment_shift
        if args.conv_layers is not None:
            options["conv_layers"] = args.conv_layers
        if args.numba:
            options["use_numba"] = True
        try:
            model.train_model(**{k: v for k, v in options.items() if v is not None})
        except ModuleNotFoundError as exc:
            if args.numba and exc.name == "numba":
                parser.exit(1, "Error: --numba requires Numba. Install it with python -m pip install numba.\n")
            raise
    elif args.mode == 'test':
        if args.image is None:
            parser.error("--mode test needs --image <path>, "
                         "e.g. python main.py --mode test --model cnn --image examples/A.png")
        print(f"Starting inference mode ({args.model})...")
        try:
            options = {"weights": args.weights} if args.weights is not None else {}
            model.predict_image(args.image, **options)
        except FileNotFoundError as e:      # missing image or weights: short message, no traceback
            parser.exit(1, f"Error: {e}\n")


if __name__ == "__main__":
    main()
