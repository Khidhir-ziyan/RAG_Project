import os
import tempfile
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader

load_dotenv(override=True)  # Force reload .env setiap kali

# Verifikasi API Key
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
if not MISTRAL_API_KEY:
    st.error("❌ MISTRAL_API_KEY tidak ditemukan! Edit file `.env` dan isi API key yang valid.")
    st.stop()

# Set API key ke environment (memastikan semua library membaca)
os.environ["MISTRAL_API_KEY"] = MISTRAL_API_KEY

# ==========================================
# CUSTOM CSS
# ==========================================
st.markdown("""
<style>
    /* Chat input */
    .stChatInput textarea {
        min-height: 60px !important;
        font-size: 16px !important;
        border-radius: 12px !important;
        padding: 12px 16px !important;
    }

    /* Chat messages */
    .stChatMessage {
        border-radius: 12px !important;
        padding: 12px 16px !important;
        margin-bottom: 8px !important;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #f8f9fa;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 16px;
        border-radius: 12px;
        color: white;
    }
    [data-testid="stMetric"] label {
        color: rgba(255,255,255,0.8) !important;
    }
    [data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: white !important;
    }

    /* Quick buttons */
    .quick-btn {
        background: #f0f2f6;
        border: 1px solid #dfe3e8;
        border-radius: 20px;
        padding: 8px 16px;
        margin: 4px;
        cursor: pointer;
        font-size: 14px;
        transition: all 0.2s;
    }
    .quick-btn:hover {
        background: #667eea;
        color: white;
        border-color: #667eea;
    }

    /* Status badge */
    .status-ready {
        background: #d4edda;
        color: #155724;
        padding: 4px 12px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: 600;
    }
    .status-not-ready {
        background: #f8d7da;
        color: #721c24;
        padding: 4px 12px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# FUNGSI LOAD DATA
# ==========================================
def load_csv_file(file_path, batch_size=10):
    documents = []
    for encoding in ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']:
        try:
            df = pd.read_csv(file_path, encoding=encoding)
            break
        except (UnicodeDecodeError, UnicodeError):
            continue
    else:
        df = pd.read_csv(file_path, encoding='utf-8', errors='replace')

    filename = os.path.basename(file_path)
    for i in range(0, len(df), batch_size):
        batch = df.iloc[i:i+batch_size]
        rows_text = []
        for _, row in batch.iterrows():
            row_dict = row.dropna().to_dict()
            rows_text.append(str(row_dict))
        combined = "\n".join(rows_text)
        documents.append(Document(
            page_content=combined,
            metadata={"source": filename, "type": "CSV", "rows": f"{i+1}-{min(i+batch_size, len(df))}"}
        ))
    return documents

def load_pdf_file(file_path):
    documents = []
    loader = PyPDFLoader(file_path)
    pdf_pages = loader.load()
    for page in pdf_pages:
        page.metadata["type"] = "PDF"
        page.metadata["source"] = os.path.basename(file_path)
        documents.append(page)
    return documents

def load_txt_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    return [Document(
        page_content=content,
        metadata={"source": os.path.basename(file_path), "type": "TXT"}
    )]

def load_uploaded_files(uploaded_files, batch_size=10):
    documents = []
    for uploaded_file in uploaded_files:
        suffix = os.path.splitext(uploaded_file.name)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        if suffix == '.csv':
            docs = load_csv_file(tmp_path, batch_size=batch_size)
        elif suffix == '.pdf':
            docs = load_pdf_file(tmp_path)
        elif suffix == '.txt':
            docs = load_txt_file(tmp_path)
        else:
            docs = []
        documents.extend(docs)
        os.unlink(tmp_path)
    return documents

# ==========================================
# SETUP RAG
# ==========================================
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def build_rag_chain(documents, progress_callback=None):
    embeddings = get_embeddings()
    batch_size = 100
    total = len(documents)

    if total <= batch_size:
        vector_db = Chroma.from_documents(documents, embeddings)
    else:
        first_batch = documents[:batch_size]
        vector_db = Chroma.from_documents(first_batch, embeddings)
        for i in range(batch_size, total, batch_size):
            batch = documents[i:i+batch_size]
            vector_db.add_documents(batch)
            if progress_callback:
                progress_callback(min(i + batch_size, total), total)

    k_value = min(5, total)
    retriever = vector_db.as_retriever(search_kwargs={"k": k_value})

    # Mistral AI - gunakan model Mistral Small (gratis/cheap) atau Mistral Large
    llm = ChatMistralAI(
        model="mistral-small-latest",
        temperature=0,
        max_retries=3,
        timeout=60
    )

    system_prompt = """Kamu adalah Anki.AI, AI Sales Intelligence untuk UMKM.
    Tugasmu adalah membantu Owner, Sales Manager, dan Business Analyst mendapatkan insight dari data yang diberikan.

    ATURAN KETAT:
    1. Gunakan HANYA konteks data di bawah ini untuk menjawab pertanyaan user.
    2. JANGAN mengarang, menebak, atau menambahkan informasi yang tidak ada di data.
    3. Jika pertanyaan user TIDAK BISA dijawab dari data yang diberikan, jawab dengan tegas:
       "Maaf, pertanyaan Anda tidak dapat dijawab berdasarkan data yang tersedia."
    4. Jangan pernah memberikan jawaban di luar konteks data.

    Konteks Data:
    {context}

    Pertanyaan: {question}
    Jawaban:"""

    prompt = ChatPromptTemplate.from_template(system_prompt)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain

# ==========================================
# FUNGSI VISUALISASI
# ==========================================
def load_csv_as_dataframe(uploaded_file):
    for encoding in ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']:
        try:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding=encoding)
            return df
        except (UnicodeDecodeError, UnicodeError):
            continue
    uploaded_file.seek(0)
    return pd.read_csv(uploaded_file, encoding='utf-8', errors='replace')

def render_visualisasi():
    st.header("📊 Visualisasi Data")

    csv_files = [f for f in (uploaded_files or []) if f.name.endswith('.csv')]

    if not csv_files:
        st.info("📁 Upload file CSV di sidebar untuk melihat visualisasi.")
        return

    selected_csv = st.selectbox("Pilih file CSV:", [f.name for f in csv_files])
    selected_file = [f for f in csv_files if f.name == selected_csv][0]

    df = load_csv_as_dataframe(selected_file)

    with st.expander("📋 Preview Data", expanded=False):
        st.dataframe(df, use_container_width=True, height=300)

    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

    col1, col2, col3 = st.columns(3)
    col1.metric("📊 Total Baris", f"{len(df):,}")
    col2.metric("📈 Kolom Numerik", len(numeric_cols))
    col3.metric("📝 Kolom Kategori", len(categorical_cols))

    st.divider()

    if not numeric_cols:
        st.warning("Tidak ada kolom numerik untuk divisualisasikan.")
        return

    st.subheader("🎨 Buat Chart")

    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        chart_type = st.selectbox("Tipe Chart:", ["Bar Chart", "Line Chart", "Area Chart", "Pie Chart"])
    with col_chart2:
        y_col = st.selectbox("Kolom Nilai (Y):", numeric_cols)

    all_cols = categorical_cols + numeric_cols
    if all_cols:
        x_col = st.selectbox("Kolom Label (X):", all_cols)
    else:
        st.warning("Tidak ada kolom untuk label X.")
        return

    with st.expander("🔍 Filter Data (Opsional)"):
        if categorical_cols:
            filter_col = st.selectbox("Filter berdasarkan:", ["(Tidak ada filter)"] + categorical_cols)
            if filter_col != "(Tidak ada filter)":
                unique_vals = df[filter_col].unique().tolist()
                selected_vals = st.multiselect(f"Pilih {filter_col}:", unique_vals, default=unique_vals[:5])
                df = df[df[filter_col].isin(selected_vals)]

    title = f"{y_col} berdasarkan {x_col}"
    try:
        if chart_type == "Pie Chart":
            import plotly.express as px
            agg_data = df.groupby(x_col)[y_col].sum().reset_index()
            fig = px.pie(agg_data, names=x_col, values=y_col, title=title, hole=0.3)
            st.plotly_chart(fig, use_container_width=True)
        else:
            agg_data = df.groupby(x_col)[y_col].sum().reset_index()
            agg_data = agg_data.sort_values(y_col, ascending=False)
            agg_data = agg_data.set_index(x_col)

            if chart_type == "Bar Chart":
                st.bar_chart(agg_data)
            elif chart_type == "Line Chart":
                st.line_chart(agg_data)
            elif chart_type == "Area Chart":
                st.area_chart(agg_data)

        st.caption(f"📈 Menampilkan {chart_type}: {title}")
    except Exception as e:
        st.error(f"Gagal membuat chart: {e}")

    st.divider()
    st.subheader("🏆 Top Analysis")

    top_n = st.slider("Tampilkan Top N:", 3, 20, 5)

    agg = df.groupby(x_col)[y_col].sum().reset_index()
    agg = agg.sort_values(y_col, ascending=False).head(top_n)

    st.dataframe(
        agg.rename(columns={x_col: "Kategori", y_col: "Total"}),
        use_container_width=True,
        hide_index=True
    )

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="Anki.AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown("### 🤖 Anki.AI")
    st.caption("AI Sales Intelligence untuk UMKM")

    st.divider()

    # Status indicator
    if "rag_chain" in st.session_state:
        st.markdown('<span class="status-ready">✅ Siap Digunakan</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-not-ready">⚠️ Belum Siap</span>', unsafe_allow_html=True)

    st.divider()

    # Clear cache button
    if st.button("🗑️ Clear Cache", use_container_width=True, help="Reset embedding model & vector DB"):
        st.cache_resource.clear()
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.success("✅ Cache dibersihkan!")
        st.rerun()

    st.divider()

    # Upload section
    st.markdown("#### 📁 Upload Data")
    uploaded_files = st.file_uploader(
        "Pilih file CSV, PDF, atau TXT",
        type=["csv", "pdf", "txt"],
        accept_multiple_files=True,
        help="Drag & drop atau klik untuk memilih file",
        label_visibility="collapsed"
    )

    if uploaded_files:
        st.success(f"✅ {len(uploaded_files)} file dipilih")
        for f in uploaded_files:
            size_kb = f.size / 1024
            st.markdown(f"📄 **{f.name}** ({size_kb:.1f} KB)")

    st.markdown("---")

    # Settings
    st.markdown("#### ⚙️ Pengaturan")
    batch_size = st.slider(
        "Batch size (baris/chunk)",
        min_value=5, max_value=50, value=10, step=5,
        help="Semakin besar = lebih cepat, kurang detail"
    )

    st.markdown("---")

    # Build button
    if st.button("🔄 Build Vector Database", use_container_width=True, type="primary"):
        if not uploaded_files:
            st.error("⚠️ Upload file terlebih dahulu!")
        else:
            with st.spinner("Memuat dokumen..."):
                docs = load_uploaded_files(uploaded_files, batch_size=batch_size)
                st.session_state["docs_count"] = len(docs)

            progress_bar = st.progress(0)
            status_text = st.empty()

            def update_progress(current, total):
                pct = current / total
                progress_bar.progress(pct)
                status_text.text(f"Embedding: {current}/{total} ({int(pct*100)}%)")

            st.session_state["rag_chain"] = build_rag_chain(docs, update_progress)
            progress_bar.progress(1.0)
            status_text.text("Selesai!")
            st.success(f"✅ {len(docs)} chunks siap!")
            st.rerun()

    st.divider()
    st.caption("💡 Letakkan file data di folder project ini")

# ==========================================
# MAIN AREA
# ==========================================

# Header
st.markdown("""
# 🤖 Anki.AI
**AI Sales Intelligence untuk UMKM** — Tanyakan insight bisnis dari data Anda
""")

# Status bar
col_status1, col_status2, col_status3 = st.columns(3)
with col_status1:
    if "rag_chain" in st.session_state:
        st.success("🟢 **Status:** Siap")
    else:
        st.warning("🔴 **Status:** Belum siap")
with col_status2:
    docs_count = st.session_state.get("docs_count", 0)
    st.info(f"📦 **Chunks:** {docs_count}")
with col_status3:
    files_count = len(uploaded_files) if uploaded_files else 0
    st.info(f"📁 **Files:** {files_count}")

st.divider()

# Tabs
tab_chat, tab_viz = st.tabs(["💬 Chat", "📊 Visualisasi Data"])

# ==========================================
# TAB CHAT
# ==========================================
with tab_chat:
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Quick questions
    if not st.session_state.messages:
        st.markdown("#### 💡 Contoh Pertanyaan")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("📊 Produk apa yang paling laku?", use_container_width=True):
                st.session_state["quick_query"] = "Produk apa yang paling laku?"
            if st.button("💰 Berapa total pendapatan?", use_container_width=True):
                st.session_state["quick_query"] = "Berapa total pendapatan dari semua transaksi?"
        with col2:
            if st.button("🏪 Cabang mana yang terbaik?", use_container_width=True):
                st.session_state["quick_query"] = "Cabang mana yang pendapatannya tertinggi?"
            if st.button("📦 Stok apa yang hampir habis?", use_container_width=True):
                st.session_state["quick_query"] = "Produk apa saja yang stoknya hampir habis?"

    st.markdown("---")

    # Chat history container
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    # Process quick query if exists
    quick_query = st.session_state.pop("quick_query", None)

    # Chat input
    user_input = st.chat_input(
        "💬 Ketik pertanyaan Anda tentang data bisnis...",
        key="chat_input"
    )

    # Determine which input to process
    prompt = user_input or quick_query

    if prompt:
        if "rag_chain" not in st.session_state:
            st.error("⚠️ Silakan upload data dan klik **Build Vector Database** di sidebar.")
        else:
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with chat_container:
                with st.chat_message("user"):
                    st.markdown(prompt)

            # Generate response
            with chat_container:
                with st.chat_message("assistant"):
                    with st.spinner("🔍 Menganalisis data..."):
                        try:
                            response = st.session_state["rag_chain"].invoke(prompt)
                        except Exception as e:
                            error_msg = str(e)
                            if "10054" in error_msg or "connection" in error_msg.lower():
                                response = "⚠️ Koneksi terputus ke Gemini API. Periksa koneksi internet Anda."
                            elif "timeout" in error_msg.lower():
                                response = "⚠️ Request timeout. Coba pertanyaan yang lebih singkat."
                            elif "quota" in error_msg.lower() or "429" in error_msg:
                                response = "⚠️ API quota habis. Tunggu beberapa menit."
                            elif "503" in error_msg or "UNAVAILABLE" in error_msg:
                                response = "⚠️ Model AI sedang sibuk (503). Tunggu 1-2 menit lalu coba lagi."
                            else:
                                response = f"⚠️ Error: {error_msg[:200]}"
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})

    # Clear chat button
    if st.session_state.messages:
        st.markdown("---")
        if st.button("🗑️ Hapus Riwayat Chat", type="secondary"):
            st.session_state.messages = []
            st.rerun()

# ==========================================
# TAB VISUALISASI
# ==========================================
with tab_viz:
    render_visualisasi()
