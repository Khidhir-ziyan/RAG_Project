# 🤖 Anki.AI — AI Sales Intelligence untuk UMKM

Chatbot berbasis **RAG (Retrieval-Augmented Generation)** yang membantu Owner, Sales Manager, dan Business Analyst mendapatkan insight dari data bisnis mereka.

## 🚀 Fitur

- 💬 **Chat AI** — Tanyakan insight bisnis dari data yang diupload
- 📊 **Visualisasi Data** — Buat chart interaktif dari file CSV
- 📁 **Multi-Format** — Mendukung CSV, PDF, dan TXT
- 🔍 **Smart Retrieval** — Mengambil data paling relevan secara otomatis

## 🛠️ Tech Stack

| Komponen | Teknologi |
|----------|-----------|
| LLM | Mistral AI (mistral-small-latest) |
| Embedding | HuggingFace (all-MiniLM-L6-v2) |
| Vector Store | ChromaDB |
| Framework | LangChain |
| UI | Streamlit |

## 📦 Instalasi

```bash
# 1. Clone repository
git clone https://github.com/Khidhir-ziyan/RAG_Project.git
cd RAG_Project

# 2. Buat virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Buat file .env dan isi API key
echo MISTRAL_API_KEY=your_api_key_here > .env
```

## ▶️ Cara Menjalankan

**Web UI (Streamlit):**
```bash
streamlit run app.py
```

**CLI (Terminal):**
```bash
python anki_ai_bot.py
```

## 📖 Cara Penggunaan

1. **Upload Data** — Drag & drop file CSV/PDF/TXT di sidebar
2. **Build Database** — Klik tombol "Build Vector Database"
3. **Tanya** — Ketik pertanyaan di kolom chat
4. **Visualisasi** — Buka tab "Visualisasi Data" untuk buat chart

## 📁 Struktur Project

```
├── app.py                  # Streamlit Web UI
├── anki_ai_bot.py          # CLI version
├── test_api.py             # Test API key
├── requirements.txt        # Dependencies
├── .env                    # API key (tidak di-commit)
├── AGENT-WORKFLOW.md       # Dokumentasi workflow
├── Transaksi_Penjualan.csv # Sample data
├── Katalog_Stok.csv        # Sample data
└── Laporan_Performa_Cabang.txt # Sample data
```

## 🔑 API Key

Dapatkan API key gratis di [Mistral AI Console](https://console.mistral.ai/api-keys/)

## 📄 License

MIT License
