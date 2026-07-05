import joblib

# ----------------------------
# Load Saved Model
# ----------------------------

model = joblib.load("model/fake_news_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")


# ----------------------------
# Prediction Function
# ----------------------------

def predict_news(news_text):
    """
    Predict whether a news article is REAL or FAKE.

    Returns:
        prediction (str): "REAL" or "FAKE"
        confidence (float): Confidence percentage
    """

    # Convert text into TF-IDF features
    text_vector = vectorizer.transform([news_text])

    # Prediction
    prediction = model.predict(text_vector)[0]

    # Probability
    probability = model.predict_proba(text_vector)[0]

    confidence = max(probability) * 100

    if prediction == 1:
        return "REAL", confidence
    else:
        return "FAKE", confidence


# ----------------------------
# Test (Optional)
# ----------------------------

if __name__ == "__main__":

    sample_news = input("Enter News:\n")

    result, confidence = predict_news(sample_news)

    print("\nPrediction :", result)
    print(f"Confidence : {confidence:.2f}%")