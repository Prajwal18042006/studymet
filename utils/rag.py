"""
utils/rag.py
─────────────────────────────────────────────────
RAG (Retrieval-Augmented Generation) pipeline.

Flow:
  PDF → Text chunks → Embeddings → FAISS index
  Query → Retrieve similar chunks → LLM Answer

Uses:
  - PyPDFLoader to load PDF files
  - RecursiveCharacterTextSplitter for chunking
  - HuggingFaceEmbeddings (free, no API key needed)
  - FAISS for vector similarity search
  - ChatGroq for final answer generation
─────────────────────────────────────────────────
"""

import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from utils.llm import get_llm

# ── Global vectorstore (kept in memory during session) ───────────────────────
_vectorstore = None

# ── Embedding model (runs locally, no API key needed) ───────────────────────
# Uses sentence-transformers/all-MiniLM-L6-v2 (small and fast)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ── RAG prompt template ──────────────────────────────────────────────────────
RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are StudyMate GPT, an expert study assistant.
Use the following context from the student's uploaded document to answer their question.

Context from document:
{context}

Student's Question: {question}

Instructions:
- Answer ONLY based on the provided context
- If the answer is not in the context, say "I couldn't find this in your document. Try asking a different question."
- Use bullet points and clear formatting
- Highlight key terms in **bold**
- Keep the answer focused and educational

Answer:"""
)


def load_pdf_to_vectorstore(pdf_path: str) -> int:
    """
    Load a PDF file and store its embeddings in FAISS.

    Args:
        pdf_path: Path to the PDF file

    Returns:
        Number of text chunks created, or 0 on failure
    """
    global _vectorstore

    try:
        # Step 1: Load PDF pages
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        print(f"[RAG] Loaded {len(documents)} pages from PDF")

        # Step 2: Split into chunks
        # chunk_size=1000 chars, chunk_overlap=200 for context continuity
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", "!", "?", " "]
        )
        chunks = splitter.split_documents(documents)
        print(f"[RAG] Created {len(chunks)} text chunks")

        # Step 3: Create embeddings using HuggingFace (free, local)
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

        # Step 4: Build FAISS vector store
        _vectorstore = FAISS.from_documents(chunks, embeddings)

        # Optional: Save to disk for persistence
        os.makedirs("vectorstore", exist_ok=True)
        _vectorstore.save_local("vectorstore/faiss_index")

        print(f"[RAG] FAISS index built and saved successfully")
        return len(chunks)

    except Exception as e:
        print(f"[RAG] Error loading PDF: {e}")
        return 0


def get_rag_response(question: str) -> str:
    """
    Answer a question using RAG (document retrieval + LLM).

    Args:
        question: The student's question about the document

    Returns:
        AI-generated answer based on document content
    """
    global _vectorstore

    if _vectorstore is None:
        return "❌ No document loaded. Please upload a PDF first."

    try:
        llm = get_llm(temperature=0.3)  # Lower temp for factual retrieval

        # Create retrieval chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",                  # "stuff" = put all docs into prompt
            retriever=_vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 4}           # Retrieve top 4 most relevant chunks
            ),
            chain_type_kwargs={"prompt": RAG_PROMPT},
            return_source_documents=False
        )

        result = qa_chain.invoke({"query": question})
        return result["result"]

    except Exception as e:
        return f"❌ Error generating answer: {str(e)}"
