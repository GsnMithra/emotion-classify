<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/hero-dark.svg">
  <img alt="emotion-classify: facial emotion recognition in PyTorch, a CNN with a spatial transformer." src=".github/readme/hero-light.svg">
</picture>

Facial emotion recognition in PyTorch: a small CNN with a spatial transformer network (STN) that classifies 48×48 grayscale faces into 7 emotions, using a FER-style dataset.

![model](emotion-stn-cnn.svg)

## Files

- `emotionClassify.py`: the model. An STN localisation network and affine grid sampler feed four convolution layers, batch norm and two fully connected layers.
- `datasetLoader.py`: `FERDataset`, which reads a CSV with an `emotion` label column and the matching image folder.
- `trainModel.py`: trains on `./dataset/train.csv` and `./dataset/train/` and validates on `./dataset/val.csv` and `./dataset/val/`.
- `testModel.py`: evaluates a saved model on the validation set.

## Run

```bash
pip install torch torchvision pandas pillow
python trainModel.py
python testModel.py path/to/model.pt
```

The dataset isn't included. Put it under `./dataset` in the layout above.

## License

MIT
