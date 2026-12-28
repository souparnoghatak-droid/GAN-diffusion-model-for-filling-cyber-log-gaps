"""Make a sample CSV with blank rows, from synthetic logs the model was not trained on."""
import numpy as np
from train import synthetic

df = synthetic(200_000).iloc[180_000:180_192].reset_index(drop=True)
df.to_csv("sample_complete.csv", index=False)
gaps = df.astype(object)
for start, length in [(10, 1), (30, 3), (70, 6), (120, 1), (150, 4)]:
    gaps.iloc[start:start + length] = None
gaps.to_csv("sample_gaps.csv", index=False)
