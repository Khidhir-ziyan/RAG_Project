# 🤖 Anki.AI — Agent Workflow Documentation

## Overview

Anki.AI menggunakan arsitektur **RAG (Retrieval-Augmented Generation)** dengan beberapa agent yang bekerja sama untuk mengubah data mentah menjadi insight bisnis.

---

## 🔄 Pipeline Workflow

```
┌─────────────────────────────────────────────────────────────────────┐
│                        USER INTERFACE                               │
│                   (Streamlit Web App)                                │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────────┐
│  AGENT 1: DOCUMENT INGESTION AGENT                                  │
│  ─────────────────────────────────                                  │
│  Tugas: Menerima, mem-parsing, dan mem-chunk dokumen                │
│                                                                     │
│  Input:  File CSV / PDF / TXT                                       │
│  Output: List[Document] (chunks)                                    │
│                                                                     │
│  Proses:                                                            │
│  ├─ CSV  → Deteksi encoding → Baca per batch N baris → Document     │
│  ├─ PDF  → PyPDFLoader → Per halaman → Document                    │
│  └─ TXT  → Baca seluruh isi → Document                             │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────────┐
│  AGENT 2: EMBEDDING & INDEXING AGENT                                │
│  ──────────────────────────────────                                 │
│  Tugas: Mengubah teks menjadi vektor dan menyimpannya               │
│                                                                     │
│  Input:  List[Document]                                             │
│  Output: Vector Store (ChromaDB) + Retriever                        │
│                                                                     │
│  Proses:                                                            │
│  ├─ Load model embedding (all-MiniLM-L6-v2) — cached               │
│  ├─ Batch embedding (100 chunks per batch)                          │
│  ├─ Simpan vektor ke ChromaDB                                       │
│  └─ Buat retriever (top-k = 5 chunks paling relevan)               │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
              ┌────────────┴────────────┐
              ▼                         ▼
┌───────────────────────┐  ┌────────────────────────────────────────┐
│  AGENT 3A: CHAT AGENT │  │  AGENT 3B: VISUALIZATION AGENT         │
│  ───────────────────  │  │  ────────────────────────────          │
│  Tugas: Menjawab      │  │  Tugas: Membuat chart dari data        │
│  pertanyaan user      │  │                                        │
│                       │  │  Input:  DataFrame (CSV)                │
│  Input:  Pertanyaan   │  │  Output: Chart interaktif               │
│  Output: Jawaban      │  │                                        │
│                       │  │  Proses:                                │
│  Proses:              │  │  ├─ Deteksi kolom numerik/kategori      │
│  ├─ Retriever cari    │  │  ├─ Agregasi data (group by + sum)     │
│  │  5 chunk relevan   │  │  ├─ Render chart (Bar/Line/Area/Pie)   │
│  ├─ Format konteks    │  │  └─ Tampilkan Top N analysis           │
│  ├─ Kirim ke Gemini   │  │                                        │
│  │  dengan prompt     │  └────────────────────────────────────────┘
│  └─ Return jawaban    │
└───────────────────────┘
```

---

## 📋 Detail Setiap Agent

### Agent 1: Document Ingestion Agent

**File:** `app.py` → `load_csv_file()`, `load_pdf_file()`, `load_txt_file()`

| Aspek | Detail |
|-------|--------|
| **Input** | File upload (CSV, PDF, TXT) |
| **Output** | `List[Document]` dengan metadata |
| **Strategy** | Batch rows untuk CSV (configurable 5-50 baris per chunk) |
| **Encoding** | Auto-detect: UTF-8 → Latin-1 → CP1252 → ISO-8859-1 |
| **Error Handling** | Skip file jika format tidak didukung |

**Metadata yang disimpan:**
```python
{
    "source": "nama_file.csv",
    "type": "CSV",
    "rows": "1-10"  # range baris dalam chunk
}
```

---

### Agent 2: Embedding & Indexing Agent

**File:** `app.py` → `build_rag_chain()`, `get_embeddings()`

| Aspek | Detail |
|-------|--------|
| **Model** | `all-MiniLM-L6-v2` (HuggingFace, gratis) |
| **Vector Store** | ChromaDB (in-memory) |
| **Batch Size** | 100 chunks per batch |
| **Caching** | `@st.cache_resource` untuk model embedding |
| **Retriever** | Top-K = min(5, total chunks) |

**Mengapa batch?**
- Embedding 10.000 baris sekaligus = lambat & memory heavy
- Batch 100 = progress bar update + stabil

---

### Agent 3A: Chat Agent (RAG Chain)

**File:** `app.py` → `build_rag_chain()` (bagian LLM + Prompt)

| Aspek | Detail |
|-------|--------|
| **LLM** | Gemini 2.5 Flash |
| **Temperature** | 0 (deterministic) |
| **Max Retries** | 3 |
| **Timeout** | 60 detik |
| **Prompt Language** | Bahasa Indonesia |

**Prompt Template:**
```
Kamu adalah Anki.AI, AI Sales Intelligence untuk UMKM.

Gunakan HANYA konteks data di bawah ini untuk menjawab pertanyaan user.
Jika data tidak cukup untuk menjawab, katakan jujur bahwa datanya tidak ada.
Berikan insight bisnis yang mudah dipahami, langsung ke intinya.

Konteks Data:
{context}          ← 5 chunks paling relevan dari ChromaDB

Pertanyaan: {question}
Jawaban:
```

**Error Handling:**
| Error | Pesan |
|-------|-------|
| Connection reset | "Koneksi terputus ke Gemini API" |
| Timeout | "Request timeout, coba pertanyaan lebih singkat" |
| Quota 429 | "API quota habis, tunggu beberapa menit" |

---

### Agent 3B: Visualization Agent

**File:** `app.py` → `render_visualisasi()`

| Aspek | Detail |
|-------|--------|
| **Chart Types** | Bar, Line, Area, Pie |
| **Library** | Streamlit native + Plotly (Pie) |
| **Aggregation** | Group by kolom X → Sum kolom Y |
| **Filter** | Multi-select per kolom kategori |
| **Top N** | Slider 3-20 |

---

## 🔗 Cara Kerja RAG (Retrieval-Augmented Generation)

```
User: "Produk apa yang paling laku di Jakarta?"
                │
                ▼
┌───────────────────────────────────────┐
│  1. RETRIEVE (ChromaDB)               │
│     - Ubah pertanyaan jadi vektor     │
│     - Cari 5 vektor paling mirip      │
│     - Return chunk data:              │
│       {'Nama_Produk': 'Kopi Arabica', │
│        'Cabang': 'Jakarta Pusat',     │
│        'Jumlah': 3, 'Total': 135000}  │
└───────────────────┬───────────────────┘
                    │
                    ▼
┌───────────────────────────────────────┐
│  2. AUGMENT (Prompt Template)         │
│     - Masukkan 5 chunk ke {context}   │
│     - Tambahkan pertanyaan user       │
│     - Format jadi prompt lengkap      │
└───────────────────┬───────────────────┘
                    │
                    ▼
┌───────────────────────────────────────┐
│  3. GENERATE (Gemini 2.5 Flash)       │
│     - Baca konteks data               │
│     - Buat jawaban dalam Bahasa Indo  │
│     - Return: "Produk paling laku di  │
│       Jakarta adalah Kopi Arabica     │
│       250gr dengan total 6 unit..."   │
└───────────────────────────────────────┘
```

---

## ⚙️ Konfigurasi yang Bisa Diubah

| Parameter | Lokasi | Default | Fungsi |
|-----------|--------|---------|--------|
| `batch_size` (CSV) | Sidebar slider | 10 | Baris per chunk saat load CSV |
| `k_value` | `build_rag_chain()` | 5 | Jumlah chunk yang di-retrieve |
| `batch_size` (embed) | `build_rag_chain()` | 100 | Chunk per batch saat embedding |
| `model` | `build_rag_chain()` | gemini-2.5-flash | Model LLM |
| `temperature` | `build_rag_chain()` | 0 | Kreativitas jawaban (0-1) |
| `timeout` | `build_rag_chain()` | 60s | Timeout API call |
| `max_retries` | `build_rag_chain()` | 3 | Retry jika gagal |

---

## 📁 Struktur File

```
RAG_UTS/
├── app.py                    ← Streamlit UI + semua agent
├── anki_ai_bot.py            ← CLI version (tanpa UI)
├── .env                      ← API key
├── .gitignore
├── AGENT-WORKFLOW.md         ← Dokumentasi ini
├── Transaksi_Penjualan.csv   ← Sample data
├── Katalog_Stok.csv          ← Sample data
└── Laporan_Performa_Cabang.txt ← Sample data
```

---

## 🚀 Cara Menjalankan

```bash
# Install dependencies
pip install streamlit langchain-chroma langchain-community langchain-google-genai pandas python-dotenv plotly

# Jalankan UI
streamlit run app.py

# Atau jalankan CLI
python anki_ai_bot.py
```

---

## 🔮 Potensi Pengembangan

| Fitur | Deskripsi |
|-------|-----------|
| **Multi-Agent Orchestration** | Pisahkan Chat Agent dan Viz Agent jadi service terpisah |
| **Persistent Vector DB** | Simpan ChromaDB ke disk agar tidak rebuild setiap kali |
| **Document Summarization Agent** | Agent tambahan yang buat ringkasan dokumen sebelum indexing |
| **Query Router Agent** | Deteksi apakah pertanyaan butuh chat atau chart, routing otomatis |
| **Memory Agent** | Simpan percakapan user untuk konteks multi-turn |
| **Export Agent** | Export jawaban + chart ke PDF/Excel |
