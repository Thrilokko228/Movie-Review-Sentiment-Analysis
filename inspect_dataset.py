import pandas as pd

df = pd.read_csv("dataset/train.csv")

print("\nFIRST 5 MOVIE REVIEWS:")
print(df.head())

print("\nDATASET INFORMATION:")
print(df.info())

print("\nSENTIMENT COUNTS:")
print(df["label"].value_counts())

print("\nSAMPLE MOVIE REVIEW:")
print(df["text"].iloc[0])

print("\nDATASET SHAPE:", df.shape)
