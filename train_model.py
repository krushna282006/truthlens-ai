
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# Dataset paths
FAKE_PATH = "dataset/Fake.csv"
REAL_PATH = "dataset/True.csv"

print("Loading datasets...")

if not os.path.exists(FAKE_PATH) or not os.path.exists(REAL_PATH):
    raise FileNotFoundError(
        "Fake.csv or True.csv not found inside the dataset folder."
    )

fake = pd.read_csv(FAKE_PATH)
real = pd.read_csv(REAL_PATH)

# Assign labels
fake["label"] = 0
real["label"] = 1

# Combine datasets
data = pd.concat([fake, real], ignore_index=True)

# Keep only required columns
data["title"] = data["title"].fillna("")
data["text"] = data["text"].fillna("")
data["content"] = data["title"] + " " + data["text"]

data = data[["content", "label"]]

# Remove empty and duplicate articles
data = data[data["content"].str.strip() != ""]
data = data.drop_duplicates(subset=["content"])

# Balanced sample for faster training
fake_data = data[data["label"] == 0].sample(
    n=min(5000, len(data[data["label"] == 0])),
    random_state=42
)

real_data = data[data["label"] == 1].sample(
    n=min(5000, len(data[data["label"] == 1])),
    random_state=42
)

data = pd.concat([fake_data, real_data]).sample(
    frac=1, random_state=42
)

X = data["content"]
y = data["label"]

print("Total articles:", len(data))
print("Fake articles:", (y == 0).sum())
print("Real articles:", (y == 1).sum())

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Build machine learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_features=50000,
        ngram_range=(1, 2),
        sublinear_tf=True
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

print("\nTraining model...")

model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Training Completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Fake News", "Real News"]
))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/fake_news_model.pkl")

print("\nModel saved successfully!")
print("Location: models/fake_news_model.pkl")
