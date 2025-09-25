import pandas as pd
import joblib
import os

# ============================================================
# Feature Engineering Helper for Personalized_RS
# ============================================================

# Expected feature sets based on saved Pipeline
NUMERIC_FEATURES = [
    'original', 'attempt_count', 'ms_first_response_time',
    'sequence_id', 'student_class_id', 'position',
    'base_sequence_id', 'list_skills', 'teacher_id', 'school_id'
]

CATEGORICAL_FEATURES = [
    'tutor_mode', 'answer_type', 'problem_set_type', 'list_skill_ids'
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_model(model_path: str):
    """Load the trained pipeline model."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"❌ Model not found: {model_path}")
    model = joblib.load(model_path)
    print(f"✅ Model loaded from: {model_path}")
    return model


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Select and clean features from Assistments dataset
    to match what the pipeline expects.
    """
    # Ensure required columns exist
    missing = [col for col in ALL_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"❌ Missing required columns in dataset: {missing}")

    # Select only required columns
    X = df[ALL_FEATURES].copy()

    # Convert numeric features to numeric (coerce errors → NaN → fill with 0)
    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0)

    # Ensure categorical features are strings
    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].astype(str).fillna("unknown")

    print(f"✅ Features prepared. Shape: {X.shape}")
    return X


def predict_with_model(model, df: pd.DataFrame):
    """
    Run predictions using the trained pipeline model.
    """
    X = prepare_features(df)
    preds = model.predict(X)
    print(f"✅ Predictions generated. Shape: {preds.shape}")
    return preds
