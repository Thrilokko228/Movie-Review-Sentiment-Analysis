from datasets import load_dataset

print("Downloading IMDb dataset...")

dataset = load_dataset("stanfordnlp/imdb")

print("Saving training data...")
dataset["train"].to_pandas().to_csv(
    "dataset/train.csv", index=False
)

print("Saving testing data...")
dataset["test"].to_pandas().to_csv(
    "dataset/test.csv", index=False
)

print("\nDATASET DOWNLOADED SUCCESSFULLY!")
print("Training reviews:", len(dataset["train"]))
print("Testing reviews:", len(dataset["test"]))
