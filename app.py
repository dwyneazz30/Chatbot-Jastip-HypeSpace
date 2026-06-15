from flask import Flask, request, jsonify, send_from_directory
import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# ==========================
# LOAD MODEL
# ==========================

data = joblib.load("similarity_model.pkl")

utterances      = data["utterances"]
intents         = data["intents"]
responses       = data["responses"]
X_word          = data["X_word"]
X_char          = data["X_char"]
word_vectorizer = data["word_vectorizer"]
char_vectorizer = data["char_vectorizer"]

# Bobot kombinasi word vs char similarity
WEIGHT_WORD = 0.7
WEIGHT_CHAR = 0.3

# Threshold: jika similarity di bawah ini, jawab dengan pesan fallback
THRESHOLD = 0.15

FALLBACK_RESPONSE = (
    "Maaf Kak, Jastip_HypeSpace belum paham maksud pertanyaannya 🙏 "
    "Bisa dijelaskan lebih detail? Atau ketik 'Hubungi Admin' untuk langsung terhubung ke tim CS kami ya!"
)

# ==========================
# CHATBOT LOGIC
# ==========================

def chatbot(message: str) -> str:
    message = message.strip()

    if not message:
        return FALLBACK_RESPONSE

    # Transformasi input user ke vektor TF-IDF
    q_word = word_vectorizer.transform([message])
    q_char = char_vectorizer.transform([message])

    # Hitung cosine similarity ke semua utterance di dataset
    sim_word = cosine_similarity(q_word, X_word).flatten()
    sim_char = cosine_similarity(q_char, X_char).flatten()

    # Gabungkan dengan bobot
    sim_combined = WEIGHT_WORD * sim_word + WEIGHT_CHAR * sim_char

    # Ambil index dengan skor tertinggi
    best_idx = int(np.argmax(sim_combined))
    best_score = sim_combined[best_idx]

    print(f"PERTANYAAN  : {message}")
    print(f"MATCHED UTT : {utterances[best_idx]}")
    print(f"INTENT      : {intents[best_idx]}")
    print(f"SKOR        : {best_score:.4f}")

    if best_score < THRESHOLD:
        print("→ FALLBACK (skor terlalu rendah)")
        return FALLBACK_RESPONSE

    return responses[best_idx]

# ==========================
# ROUTES
# ==========================

@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    message = data.get("message", "")
    reply = chatbot(message)
    return jsonify({"reply": reply})

# ==========================
# RUN
# ==========================

if __name__ == "__main__":
    app.run(debug=True)