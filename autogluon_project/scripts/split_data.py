import pandas as pd

df = pd.read_csv("../data/synthetic_data.csv", parse_dates=["timestamp"])

TEST_SIZE = 24 * 7  # последняя неделя (168 часов) на тест

train_parts, test_parts = [], []
for item in df["item_id"].unique():
    sub = df[df["item_id"] == item].sort_values("timestamp")
    train_parts.append(sub.iloc[:-TEST_SIZE])
    test_parts.append(sub.iloc[-TEST_SIZE:])

train_df = pd.concat(train_parts)
test_df = pd.concat(test_parts)

train_df.to_csv("../data/train.csv", index=False)
test_df.to_csv("../data/test.csv", index=False)

print(f"Train: {len(train_df)} строк, Test: {len(test_df)} строк")
print("Train по рядам:")
print(train_df.groupby("item_id").size())
print("Test по рядам:")
print(test_df.groupby("item_id").size())