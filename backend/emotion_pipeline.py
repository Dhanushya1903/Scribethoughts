# improved_emoji_emotion_train.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.utils import resample
import joblib
import re
import string

df = pd.read_csv("Emotion_detection.csv")
df.columns = df.columns.str.strip()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)  # remove URLs
    text = re.sub(r"[0-9]", "", text)           # remove numbers
    text = text.translate(str.maketrans('', '', string.punctuation))  # remove punctuation
    return text.strip()

df['text'] = df['text'].astype(str).apply(clean_text)

df_majority = df['label'].value_counts().idxmax()
df_balanced = pd.concat([
    resample(df[df['label'] == label], 
             replace=True, 
             n_samples=df['label'].value_counts().max(), 
             random_state=42)
    for label in df['label'].unique()
])

df = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

le = LabelEncoder()
y = le.fit_transform(df['label'])
X = df['text']

joblib.dump(le, "label_encoder.pkl")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

tfidf = TfidfVectorizer(
    max_features=8000,
    ngram_range=(1,3),
    stop_words='english'
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

param_grid = {
    'C': [0.5, 1, 2, 5],
    'penalty': ['l2'],
    'solver': ['liblinear']
}

grid = GridSearchCV(
    LogisticRegression(max_iter=1000, multi_class='ovr'),
    param_grid,
    scoring='accuracy',
    cv=5,
    verbose=1,
    n_jobs=-1
)

grid.fit(X_train_tfidf, y_train)
best_model = grid.best_estimator_

y_pred = best_model.predict(X_test_tfidf)
print("\n Best Parameters:", grid.best_params_)
print("\n Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
joblib.dump(best_model, "emoji_emotion_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")
print("\n Classification Report:\n", classification_report(y_test, y_pred, target_names=le.classes_))

print("\n Model, vectorizer, and label encoder saved successfully!")
