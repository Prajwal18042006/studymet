"""
StudyMate GPT – AI Study Assistant
Main Streamlit Application Entry Point
"""

import streamlit as st
from utils.chat import get_chat_response
from utils.rag import load_pdf_to_vectorstore, get_rag_response
from utils.summarizer import summarize_notes
from utils.quiz_generator import generate_quiz
from utils.explainer import explain_eli5
from utils.study_plan import generate_study_plan
import os

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="StudyMate GPT",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');

    :root {
        --primary: #6C63FF;
        --accent: #FF6584;
        --bg: #0F0F1A;
        --card: #1A1A2E;
        --text: #E0E0FF;
        --muted: #7070A0;
    }

    .stApp { background-color: var(--bg); color: var(--text); }

    h1, h2, h3 { font-family: 'Syne', sans-serif !important; }

    .main-title {
        font-family: 'Syne', sans-serif;
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6C63FF, #FF6584);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        color: var(--muted);
        font-family: 'Space Mono', monospace;
        font-size: 0.9rem;
        margin-bottom: 2rem;
    }

    .feature-card {
        background: var(--card);
        border: 1px solid #2A2A4A;
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 1rem;
    }

    .stButton > button {
        background: linear-gradient(135deg, #6C63FF, #9C63FF);
        color: white;
        border: none;
        border-radius: 8px;
        font-family: 'Space Mono', monospace;
        font-weight: 700;
        padding: 0.5rem 1.5rem;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 20px rgba(108,99,255,0.4);
    }

    .stTextArea textarea, .stTextInput input {
        background: var(--card) !important;
        color: var(--text) !important;
        border: 1px solid #2A2A4A !important;
        border-radius: 8px !important;
        font-family: 'Space Mono', monospace !important;
    }

    .result-box {
        background: var(--card);
        border-left: 3px solid var(--primary);
        border-radius: 8px;
        padding: 1.2rem 1.5rem;
        margin-top: 1rem;
        font-family: 'Space Mono', monospace;
        font-size: 0.88rem;
        line-height: 1.8;
    }

    .stSidebar { background: var(--card) !important; }
    .stSidebar .stMarkdown { color: var(--text); }

    .badge {
        display: inline-block;
        background: rgba(108,99,255,0.2);
        color: #6C63FF;
        border: 1px solid #6C63FF;
        border-radius: 20px;
        padding: 2px 12px;
        font-size: 0.75rem;
        font-family: 'Space Mono', monospace;
        margin-bottom: 1rem;
    }

    div[data-testid="stExpander"] {
        background: var(--card);
        border: 1px solid #2A2A4A;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📚 StudyMate GPT")
    st.markdown("---")
    
    # API Key input
    st.markdown("### 🔑 API Configuration")
    groq_api_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Get your free key at console.groq.com"
    )
    
    if groq_api_key:
        os.environ["GROQ_API_KEY"] = groq_api_key
        st.success("✅ API Key set!")
    else:
        st.warning("⚠️ Enter your Groq API key to start")
        st.markdown("[Get Free API Key →](https://console.groq.com)", unsafe_allow_html=False)
    
    st.markdown("---")
    
    # Model selection
    st.markdown("### 🤖 Model")
    model = st.selectbox(
        "Choose LLM",
        ["llama3-8b-8192", "llama3-70b-8192", "mixtral-8x7b-32768", "gemma-7b-it"],
        help="llama3-70b is most capable; llama3-8b is fastest"
    )
    os.environ["GROQ_MODEL"] = model

    st.markdown("---")
    st.markdown("### 📂 Upload Notes / PDF")
    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

    if uploaded_file:
        with st.spinner("🔄 Processing PDF..."):
            save_path = f"uploads/{uploaded_file.name}"
            os.makedirs("uploads", exist_ok=True)
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            result = load_pdf_to_vectorstore(save_path)
            if result:
                st.success(f"✅ PDF loaded! ({result} chunks)")
                st.session_state["pdf_loaded"] = True
                st.session_state["pdf_name"] = uploaded_file.name
            else:
                st.error("❌ Failed to load PDF")
    
    if st.session_state.get("pdf_loaded"):
        st.info(f"📄 Active: {st.session_state.get('pdf_name', 'Document')}")

    st.markdown("---")
    st.markdown("**Made with ❤️ using Groq + LangChain**")

# ─── Main Header ─────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">📚 StudyMate GPT</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">// AI-powered study assistant · Groq + LangChain + FAISS</div>', unsafe_allow_html=True)

# ─── Check API Key ────────────────────────────────────────────────────────────
if not os.environ.get("GROQ_API_KEY"):
    st.info("👈 Enter your **Groq API Key** in the sidebar to get started. It's free!")
    st.markdown("""
    ### 🚀 What can StudyMate GPT do?
    | Feature | Description |
    |---------|-------------|
    | 💬 Chat Assistant | Ask any study question |
    | 📄 PDF Q&A (RAG) | Upload notes and ask questions |
    | 📝 Summarizer | Condense notes into bullet points |
    | 🧠 Quiz Generator | Auto-generate MCQs with answers |
    | 🧒 ELI5 Explainer | Explain topics simply |
    | 📅 Study Planner | Create personalized study plans |
    """)
    st.stop()

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "💬 Chat", "📄 PDF Q&A", "📝 Summarize", "🧠 Quiz", "🧒 ELI5", "📅 Study Plan"
])

# ══════════════════════════════════════════════════════════
# TAB 1: Chat Assistant
# ══════════════════════════════════════════════════════════
with tab1:
    st.markdown("### 💬 Chat with StudyMate")
    st.markdown('<div class="badge">General Study Assistant</div>', unsafe_allow_html=True)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask me anything about your studies...")

    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = get_chat_response(user_input, st.session_state.chat_history[:-1])
            st.markdown(response)
            st.session_state.chat_history.append({"role": "assistant", "content": response})

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

# ══════════════════════════════════════════════════════════
# TAB 2: PDF Q&A (RAG)
# ══════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 📄 Ask Questions from Your PDF")
    st.markdown('<div class="badge">RAG · FAISS · LangChain</div>', unsafe_allow_html=True)

    if not st.session_state.get("pdf_loaded"):
        st.warning("👈 Please upload a PDF in the sidebar first.")
    else:
        rag_question = st.text_input(
            "Ask a question about your uploaded document:",
            placeholder="e.g. What is the main topic of chapter 2?"
        )
        if st.button("🔍 Search Document") and rag_question:
            with st.spinner("Searching through your document..."):
                answer = get_rag_response(rag_question)
            st.markdown('<div class="result-box">', unsafe_allow_html=True)
            st.markdown(answer)
            st.markdown('</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# TAB 3: Summarizer
# ══════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 📝 Summarize Your Notes")
    st.markdown('<div class="badge">Bullet-point summaries</div>', unsafe_allow_html=True)

    notes_input = st.text_area(
        "Paste your notes here:",
        height=250,
        placeholder="Paste your lecture notes, textbook content, or any study material here..."
    )
    col1, col2 = st.columns(2)
    with col1:
        summary_style = st.selectbox("Summary Style", ["Concise Bullets", "Detailed Bullets", "Key Concepts Only"])
    with col2:
        bullet_count = st.slider("Max bullet points", 5, 20, 10)

    if st.button("✨ Summarize") and notes_input.strip():
        with st.spinner("Summarizing your notes..."):
            summary = summarize_notes(notes_input, summary_style, bullet_count)
        st.markdown('<div class="result-box">', unsafe_allow_html=True)
        st.markdown(summary)
        st.markdown('</div>', unsafe_allow_html=True)
        st.download_button("💾 Download Summary", summary, file_name="summary.md")

# ══════════════════════════════════════════════════════════
# TAB 4: Quiz Generator
# ══════════════════════════════════════════════════════════
with tab4:
    st.markdown("### 🧠 Generate Quiz Questions")
    st.markdown('<div class="badge">MCQ with Answers</div>', unsafe_allow_html=True)

    quiz_topic = st.text_input("Enter topic or paste notes:", placeholder="e.g. Photosynthesis, World War II, Newton's Laws...")
    col1, col2 = st.columns(2)
    with col1:
        num_questions = st.slider("Number of questions", 3, 15, 5)
    with col2:
        difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"])

    if st.button("🎯 Generate Quiz") and quiz_topic.strip():
        with st.spinner("Generating your quiz..."):
            quiz = generate_quiz(quiz_topic, num_questions, difficulty)
        st.markdown('<div class="result-box">', unsafe_allow_html=True)
        st.markdown(quiz)
        st.markdown('</div>', unsafe_allow_html=True)
        st.download_button("💾 Download Quiz", quiz, file_name="quiz.md")

# ══════════════════════════════════════════════════════════
# TAB 5: ELI5 Explainer
# ══════════════════════════════════════════════════════════
with tab5:
    st.markdown("### 🧒 Explain Like I'm 5 (ELI5)")
    st.markdown('<div class="badge">Simple explanations with examples</div>', unsafe_allow_html=True)

    explain_topic = st.text_input(
        "What topic should I explain?",
        placeholder="e.g. Quantum entanglement, Derivatives, DNA replication..."
    )
    audience = st.selectbox("Explain for:", ["A 5-year-old (super simple)", "A 10-year-old (basic)", "A high schooler", "A college beginner"])

    if st.button("💡 Explain It!") and explain_topic.strip():
        with st.spinner("Crafting a simple explanation..."):
            explanation = explain_eli5(explain_topic, audience)
        st.markdown('<div class="result-box">', unsafe_allow_html=True)
        st.markdown(explanation)
        st.markdown('</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# TAB 6: Study Plan
# ══════════════════════════════════════════════════════════
with tab6:
    st.markdown("### 📅 Create a Personalized Study Plan")
    st.markdown('<div class="badge">Goal-based scheduling</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        subject = st.text_input("Subject / Topic:", placeholder="e.g. Machine Learning, UPSC History, Organic Chemistry")
        days_available = st.number_input("Days available:", min_value=1, max_value=365, value=30)
    with col2:
        hours_per_day = st.number_input("Hours per day:", min_value=1, max_value=16, value=3)
        level = st.selectbox("Current level:", ["Complete Beginner", "Some Knowledge", "Intermediate", "Advanced"])

    goal = st.text_area("What's your goal?", placeholder="e.g. Clear GATE exam, get job in data science, pass semester exams...")

    if st.button("📋 Create Study Plan") and subject.strip():
        with st.spinner("Building your personalized study plan..."):
            plan = generate_study_plan(subject, days_available, hours_per_day, level, goal)
        st.markdown('<div class="result-box">', unsafe_allow_html=True)
        st.markdown(plan)
        st.markdown('</div>', unsafe_allow_html=True)
        st.download_button("💾 Download Plan", plan, file_name="study_plan.md")
