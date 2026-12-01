import pandas as pd
from preprocessing import clean_text

def process_dataset(input_file, output_file):

    print(f"\nProcessing {input_file}...")

    df = pd.read_csv(input_file)

    df["cleaned_text"] = df["text"].apply(clean_text)

    df.to_csv(output_file, index=False)

    print("Saved:", output_file)
    print("Total reviews:", len(df))

    print("\nOriginal review:")
    print(df["text"].iloc[0][:300])

    print("\nCleaned review:")
    print(df["cleaned_text"].iloc[0][:300])


if __name__ == "__main__":

    process_dataset(
        "dataset/train.csv",
        "dataset/train_clean.csv"
    )

    process_dataset(
        "dataset/test.csv",
        "dataset/test_clean.csv"
    )

    print("\nALL REVIEWS PREPROCESSED SUCCESSFULLY!")
