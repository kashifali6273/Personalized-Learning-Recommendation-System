# preprocessing.py
import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder

def preprocess_data(input_path="data/processed/assistments_clean.csv",
                    output_path="data/processed/assistments_final.csv"):
    """
    Preprocess ASSISTments dataset:
    - Handle missing values
    - Encode categorical variables
    - Save final clean dataset for modeling
    """

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"❌ Input dataset not found at {input_path}")

    # Load dataset
    df = pd.read_csv(input_path)
    print(f"📥 Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    # 1. Handle missing values
    df = df.dropna(subset=["user_id", "problem_id", "list_skills", "correct"])
    df = df.fillna(0)  # replace any remaining NaNs with 0
    print(f"✅ After handling missing values: {df.shape[0]} rows")

    # 2. Encode categorical variables
    label_encoders = {}
    categorical_cols = ["user_id", "problem_id", "list_skills"]

    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        print(f"🔢 Encoded {col} with {len(le.classes_)} classes")

    # 3. Ensure correct column types
    df["correct"] = df["correct"].astype(int)  # target variable

    # 4. Save final dataset
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"\n✅ Preprocessing complete. Final dataset saved at: {output_path}")
    print(f"📊 Final dataset shape: {df.shape}")
    return df


if __name__ == "__main__":
    preprocess_data()
