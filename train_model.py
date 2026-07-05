import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ----------------------------
# Load datasets
# ----------------------------

fake = pd.read_csv("dataset/Fake.csv")
true = pd.read_csv("dataset/True.csv")

# ----------------------------
# Add labels
# ----------------------------

fake["label"] = 0
true["label"] = 1

# ----------------------------
# Combine datasets
# ----------------------------

data = pd.concat([fake, true], ignore_index=True)

# Shuffle dataset
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# ----------------------------
# Use title + text together
# ----------------------------

data["content"] = data["title"] + " " + data["text"]

X = data["content"]
y = data["label"]

# ----------------------------
# Convert text into numbers
# ----------------------------

vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)

X_vectorized = vectorizer.fit_transform(X)

# ----------------------------
# Split dataset
# ----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42
)

# ----------------------------
# Train model
# ----------------------------

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# ----------------------------
# Evaluate
# ----------------------------

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"Accuracy: {accuracy*100:.2f}%")

# ----------------------------
# Save model
# ----------------------------

os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/fake_news_model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")

print("Model saved successfully!")