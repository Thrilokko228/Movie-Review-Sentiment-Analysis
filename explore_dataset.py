import pandas as pd

df = pd.read_csv("dataset/train.csv")

print("POSITIVE AND NEGATIVE REVIEW COUNTS:")
print(df["label"].value_counts())

print("\nSAMPLE NEGATIVE REVIEW:")
print(df[df["label"] == 0]["text"].iloc[0])

print("\nSAMPLE POSITIVE REVIEW:")
print(df[df["label"] == 1]["text"].iloc[0])
