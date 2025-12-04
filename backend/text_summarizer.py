import nltk
import numpy as np
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import sent_tokenize, word_tokenize

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

print(" Enter your journal entry below (press Enter twice to finish):\n")
user_input = ""
while True:
    line = input()
    if line == "":
        break
    user_input += line + " "

text = user_input.strip()

if not text:
    print(" No input detected. Please run again and enter some text.")
    exit()

def preprocess_text(text):
    text = text.lower()

    text = re.sub(f"[{string.punctuation}0-9]", " ", text)

    sentences = sent_tokenize(text)

    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    cleaned_sentences = []
    for sentence in sentences:
        words = word_tokenize(sentence)
        words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words and len(w) > 2]
        cleaned_sentences.append(" ".join(words))

    return sentences, cleaned_sentences

original_sentences, cleaned_sentences = preprocess_text(text)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(cleaned_sentences)

n_components = 2 
svd_model = TruncatedSVD(n_components=n_components, random_state=42)
svd_model.fit(X)

sentence_scores = svd_model.transform(X).sum(axis=1)

summary_ratio = 0.3
n_sentences = max(1, int(len(original_sentences) * summary_ratio))

top_sentence_indices = np.argsort(sentence_scores)[::-1][:n_sentences]
top_sentence_indices.sort()  
summary = [original_sentences[i] for i in top_sentence_indices]

print("\n" + "="*60)
print(" Generated Summary:\n")
for s in summary:
    print(s.strip())

print("\n Summarization completed successfully.")
