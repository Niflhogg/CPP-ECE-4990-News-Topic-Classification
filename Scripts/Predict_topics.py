import pandas as pd
import linktransformer as lt

# Load the filtered FARO 1942 dataset
faro_data = pd.read_csv("data/faro_1942_filtered.csv")

# Start with 1,000 articles for testing
faro_data = faro_data.head(1000).copy()

# Define the four trained models
models = {
    "crime": "models/original_crime/checkpoint-870",
    "labor_movement": "models/original_labor_movement/checkpoint-3000",
    "politics": "models/original_politics/checkpoint-1320",
    "education": "models/original_education/checkpoint-9300"
}

# Run each model on the same articles
for topic, model_path in models.items():

    print(f"\nRunning {topic} model...")

    predictions = lt.classify_rows(
        faro_data.copy(),
        on="article",
        model=model_path
    )

    # Save predictions in a separate column
    faro_data[f"{topic}_prediction"] = (
        predictions["clf_preds_article"].values
    )

    # Display prediction counts
    print(f"{topic} predictions:")
    print(faro_data[f"{topic}_prediction"].value_counts())

# Save all predictions
faro_data.to_csv(
    "data/faro_1942_all_topic_predictions.csv",
    index=False
)

print("\nAll predictions completed!")
