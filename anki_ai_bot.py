import os
import pandas as pd
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader

# Load environment variables dari file .env
load_dotenv()

# Pastikan API Key terbaca
if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY tidak ditemukan. Pastikan file .env sudah diisi dengan benar.")

# ==========================================
# 1. FUNGSI LOAD & CHUNK DATA
# ==========================================
def load_and_chunk_my_data(file_transaksi, file_katalog, file_laporan_pdf):
    documents = []
    
    # A. Tabular: Transaksi (Row to JSON)
    if os.path.exists(file_transaksi):
        df_trx = pd.read_csv(file_transaksi)
        for _, row in df_trx.iterrows():
            documents.append(Document(
                page_content=row.to_json(),
                metadata={"source": file_transaksi, "type": "CSV Transaksi"}
            ))

    # B. Tabular: Katalog Stok (Row to JSON)
    if os.path.exists(file_katalog):
        df_kat = pd.read_csv(file_katalog)
        for _, row in df_kat.iterrows():
            documents.append(Document(
                page_content=row.to_json(),
                metadata={"source": file_katalog, "type": "CSV Katalog"}
            ))

    # C. Laporan Cabang (PDF)
    if os.path.exists(file_laporan_pdf):
        loader = PyPDFLoader(file_laporan_pdf)
        pdf_pages = loader.load()
        for page in pdf_pages:
            page.metadata["type"] = "PDF Laporan"
            documents.append(page)

    return documents

# ==========================================
# 2. SETUP VECTOR DATABASE
# ==========================================
def setup_vector_db(documents):
    # Model embedding gratis untuk lokal
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_db = Chroma.from_documents(documents, embeddings)
    retriever = vector_db.as_retriever(search_kwargs={"k": 15}) 
    return retriever

# ==========================================
# 3. SETUP AI CHATBOT (GEMINI)
# ==========================================
def create_anki_ai_bot(retriever):
    # Menggunakan Gemini 2.5 Flash
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    system_prompt = """Kamu adalah Anki.AI, AI Sales Intelligence untuk UMKM.
    Tugasmu adalah membantu Owner, Sales Manager, dan Business Analyst mendapatkan insight dari data yang diberikan.
    
    Gunakan HANYA konteks data di bawah ini untuk menjawab pertanyaan user. 
    Konteks ini berisi baris data JSON (dari tabel) atau potongan paragraf laporan (dari PDF).
    Jika data tidak cukup untuk menjawab, katakan jujur bahwa datanya tidak ada. Jangan mengarang angka atau informasi.
    Berikan insight bisnis yang mudah dipahami, langsung ke intinya, tanpa istilah teknis yang rumit.

    Konteks Data yang Ditemukan:
    {context}

    Pertanyaan User: {question}
    Jawaban Anki.AI:"""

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
# 4. EKSEKUSI, EVALUASI & QA TESTING CHATBOT
# ==========================================
if __name__ == "__main__":
    # Sesuaikan dengan nama file dataset milikmu
    file_trx = "Transaksi_Penjualan.csv"
    file_kat = "Katalog_Stok.csv"
    file_pdf = "Laporan_Performa_Cabang.pdf"

    print("Memuat dokumen dan melakukan chunking...")
    docs = load_and_chunk_my_data(file_trx, file_kat, file_pdf)
    
    if not docs:
        print("Data kosong! Pastikan file CSV/PDF ada di direktori yang sama.")
    else:
        print(f"Berhasil memuat {len(docs)} chunks. Membangun Vector Database...")
        retriever = setup_vector_db(docs)
        
        print("Menyiapkan Anki.AI Chatbot...\n")
        anki_bot = create_anki_ai_bot(retriever)

        print("="*50)
        print("Anki.AI Siap! Mari lakukan pengujian. Ketik 'keluar' untuk berhenti.")
        print("="*50)
        
        while True:
            user_query = input("\nUser: ")
            if user_query.lower() in ['keluar', 'exit', 'quit']:
                break
                
            print("\nAnki.AI sedang menganalisis data...")
            response = anki_bot.invoke(user_query)
            print(f"Anki.AI: {response}")