import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ==========================
# LOAD DATASET
# ==========================

df = pd.read_excel("Dataset.xlsx")

X = df["Utterance (Variasi Pertanyaan Pelanggan)"].astype(str).tolist()
y_intent = df["Intent (Kategori/Maksud)"].tolist()
y_response = df["Response (Jawaban Chatbot)"].tolist()

# ==========================
# TF-IDF (Character + Word level untuk Bahasa Indonesia)
# ==========================

# Word-level vectorizer
word_vectorizer = TfidfVectorizer(
    analyzer='word',
    ngram_range=(1, 2),       # unigram + bigram
    sublinear_tf=True,
    min_df=1
)

# Character-level vectorizer untuk typo tolerance
char_vectorizer = TfidfVectorizer(
    analyzer='char_wb',
    ngram_range=(3, 4),       # trigram + 4-gram karakter
    sublinear_tf=True,
    min_df=1
)

X_word = word_vectorizer.fit_transform(X)
X_char = char_vectorizer.fit_transform(X)

print(f"Dataset: {len(X)} utterances, {len(set(y_intent))} intents unik")
print("TRAINING SELESAI")

# ==========================
# SIMPAN SEMUA YANG DIPERLUKAN
# ==========================

joblib.dump({
    "utterances": X,
    "intents": y_intent,
    "responses": y_response,
    "X_word": X_word,
    "X_char": X_char,
    "word_vectorizer": word_vectorizer,
    "char_vectorizer": char_vectorizer,
}, "similarity_model.pkl")

print("similarity_model.pkl berhasil dibuat")