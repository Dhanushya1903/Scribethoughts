import joblib
import re
import string

# Load the saved model, TF-IDF vectorizer, and label encoder
model = joblib.load("emoji_emotion_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")
le = joblib.load("label_encoder.pkl")

# Function to clean input text (same as used in training)
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)  # remove URLs
    text = re.sub(r"[0-9]", "", text)           # remove numbers
    text = text.translate(str.maketrans('', '', string.punctuation))  # remove punctuation
    return text.strip()

# Function to predict the emotion
def predict_emotion(text):
    cleaned_text = clean_text(text)
    text_tfidf = tfidf.transform([cleaned_text])  # Transform the text using TF-IDF
    prediction = model.predict(text_tfidf)  # Predict the emotion label
    emotion = le.inverse_transform(prediction)  # Convert numeric label to the original emotion
    return emotion[0]

# Example input text
input_text = "I’m really sorry for being late, I got stuck in traffic"

# Predict the emotion
predicted_emotion = predict_emotion(input_text)
print(f"Input Text: {input_text}")
print(f"Predicted Emotion: {predicted_emotion}")
