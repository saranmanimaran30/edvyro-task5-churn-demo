"""Train the churn model and save preprocessing + model as ONE file.

    python train_pipeline.py   -> writes churn_pipeline.joblib
"""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = [
    "monthly_fee_inr",
    "tenure_months",
    "books_read_last_30d",
    "avg_session_min",
    "support_tickets_90d",
    "app_rating",
    "days_since_last_login",
]
CATEGORICAL = ["region", "plan", "autopay", "discount_used"]

df = pd.read_csv("../data/subscription-churn-sample.csv")
X, y = df[NUMERIC + CATEGORICAL], df["churned"]

pre = ColumnTransformer([
    ("num", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]), NUMERIC),
    ("cat", Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ]), CATEGORICAL),
])

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=8,
    min_samples_split=5,
    random_state=42,
)

pipeline = Pipeline([("pre", pre), ("model", model)])
pipeline.fit(X, y)

joblib.dump(pipeline, "churn_pipeline.joblib")
print("saved churn_pipeline.joblib successfully!")