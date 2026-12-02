
import pandas as pd
import numpy as np
import os
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

# List of topics
topic_columns = [
    # "antitrust",
    # "civil_rights",
    "crime",
    # "govt_regulation",
    "labor_movement",
    "politics",
    # "protests", 
    "education"
]

# Load the labeled dataset
df = pd.read_csv("data/faro_1942_auto_labeled_1000.csv")

# Split into training, validation, and testing
from sklearn.model_selection import train_test_split

train_df, temp_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=42
)

# Create a folder for each topic
for topic in topic_columns:

    os.makedirs(f"data/faro_topic_datasets/{topic}", exist_ok=True)

    # Keep article text and the current topic label
    train_topic = train_df[["article", topic]].rename(
        columns={topic: "label"}
    )

    val_topic = val_df[["article", topic]].rename(
        columns={topic: "label"}
    )

    test_topic = test_df[["article", topic]].rename(
        columns={topic: "label"}
    )

    # Save the datasets
    train_topic.to_csv(
        f"data/faro_topic_datasets/{topic}/train.csv",
        index=False
    )

    val_topic.to_csv(
        f"data/faro_topic_datasets/{topic}/eval.csv",
        index=False
    )

    test_topic.to_csv(
        f"data/faro_topic_datasets/{topic}/test.csv",
        index=False
    )

    print(f"\nTopic: {topic}")
    print("Training:", len(train_topic))
    print("Validation:", len(val_topic))
    print("Testing:", len(test_topic))
    print("Positive training examples:", train_topic["label"].sum())

print("\nAll topic datasets created successfully!")

# Check positive and negative examples in every split

for topic in topic_columns:

    print("\nTopic:", topic)

    for split in ["train", "eval", "test"]:

        df = pd.read_csv(
            f"data/faro_topic_datasets/{topic}/{split}.csv"
        )

        positive = int(df["label"].sum())
        negative = len(df) - positive

        print(
            f"{split}: Positive = {positive}, "
            f"Negative = {negative}"
        )
