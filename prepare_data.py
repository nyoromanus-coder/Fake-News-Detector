import pandas as pd

# Load datasets
fake = pd.read_csv("data/Fake.csv")
real = pd.read_csv("data/True.csv")

# Add labels
fake['label'] = 0
real['label'] = 1

# Combine datasets
data = pd.concat([fake, real])

# Keep only needed columns
data = data[['text', 'label']]

# Save new dataset
data.to_csv("data/news.csv", index=False)

print("Dataset prepared successfully!")