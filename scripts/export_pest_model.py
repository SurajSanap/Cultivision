import argparse
from pathlib import Path

import tensorflow as tf
from keras.models import load_model


def main():
    parser = argparse.ArgumentParser(description="Export a trained pest classifier for LiteRT inference.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = load_model(args.checkpoint, compile=False)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    args.output.write_bytes(converter.convert())


if __name__ == "__main__":
    main()
