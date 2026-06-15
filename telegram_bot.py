import logging
import numpy as np
import joblib
from sklearn.metrics.pairwise import cosine_similarity
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)

# ==========================
# KONFIGURASI
# ==========================

TOKEN = "8672200357:AAHlyR9AvbmVg2sozPydx0cx9PN3prjv1OU"  # Ganti dengan token dari @BotFather

THRESHOLD   = 0.15
WEIGHT_WORD = 0.7
WEIGHT_CHAR = 0.3

FALLBACK_RESPONSE = (
    "Maaf Kak, Jastip_HypeSpace belum paham maksud pertanyaannya 🙏\n"
    "Bisa dijelaskan lebih detail? Atau ketik /admin untuk langsung "
    "terhubung ke tim CS kami ya!"
)

# ==========================
# LOAD MODEL
# ==========================

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

data            = joblib.load("similarity_model.pkl")
utterances      = data["utterances"]
intents         = data["intents"]
responses       = data["responses"]
X_word          = data["X_word"]
X_char          = data["X_char"]
word_vectorizer = data["word_vectorizer"]
char_vectorizer = data["char_vectorizer"]

# ==========================
# LOGIKA CHATBOT
# ==========================

def chatbot(message: str) -> str:
    message = message.strip()
    if not message:
        return FALLBACK_RESPONSE

    q_word = word_vectorizer.transform([message])
    q_char = char_vectorizer.transform([message])

    sim_word     = cosine_similarity(q_word, X_word).flatten()
    sim_char     = cosine_similarity(q_char, X_char).flatten()
    sim_combined = WEIGHT_WORD * sim_word + WEIGHT_CHAR * sim_char

    best_idx   = int(np.argmax(sim_combined))
    best_score = sim_combined[best_idx]

    logger.info(f"Q: {message} | Match: {utterances[best_idx]} | Score: {best_score:.4f}")

    if best_score < THRESHOLD:
        return FALLBACK_RESPONSE

    return responses[best_idx]

# ==========================
# HANDLER TELEGRAM
# ==========================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    nama = update.effective_user.first_name or "Kak"
    await update.message.reply_text(
        f"Halo {nama}! 👋✨\n\n"
        "Selamat datang di *Jastip HypeSpace* 🛍️\n"
        "Tempat titip barang impianmu tanpa ribet!\n\n"
        "Silakan tanyakan tentang:\n"
        "• 📦 Cara order\n"
        "• 💸 Fee jastip\n"
        "• 💳 Metode pembayaran\n"
        "• 🚚 Estimasi pengiriman\n"
        "• Dan masih banyak lagi!\n\n"
        "Ketik /bantuan untuk melihat semua perintah.",
        parse_mode="Markdown",
    )

async def bantuan(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "📋 *Perintah yang tersedia:*\n\n"
        "/start — Mulai ulang percakapan\n"
        "/bantuan — Tampilkan pesan ini\n"
        "/admin — Hubungi admin manusia\n\n"
        "Atau langsung ketik pertanyaanmu ya Kak! 😊",
        parse_mode="Markdown",
    )

async def admin(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "⏳ Jastip_HypeSpace akan mengalihkan obrolan ini ke admin manusia.\n"
        "Mohon tunggu maksimal 2–5 menit ya Kak, tim CS kami siap membantu! 💕"
    )

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_msg = update.message.text
    reply    = chatbot(user_msg)

    # Kirim "sedang mengetik..." sebelum balas
    await context.bot.send_chat_action(
        chat_id=update.effective_chat.id,
        action="typing",
    )

    await update.message.reply_text(reply)

async def handle_error(update: object, context: ContextTypes.DEFAULT_TYPE):
    logger.error(f"Error: {context.error}")

# ==========================
# JALANKAN BOT
# ==========================

def main():
    app = ApplicationBuilder().token(TOKEN).build()

    app.add_handler(CommandHandler("start",   start))
    app.add_handler(CommandHandler("bantuan", bantuan))
    app.add_handler(CommandHandler("admin",   admin))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.add_error_handler(handle_error)

    logger.info("Bot berjalan... Tekan Ctrl+C untuk berhenti.")
    app.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == "__main__":
    main()