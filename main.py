import argparse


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

    args = parser.parse_args()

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
        model.train_model(**{k: v for k, v in options.items() if v is not None})
    elif args.mode == 'test':
        if args.image is None:
            parser.error("--mode test needs --image <path>, "
                         "e.g. python main.py --mode test --model cnn --image examples/A.png")
        print(f"Starting inference mode ({args.model})...")
        try:
            model.predict_image(args.image)
        except FileNotFoundError as e:      # missing image or weights: short message, no traceback
            parser.exit(1, f"Error: {e}\n")


if __name__ == "__main__":
    main()
