# 📚 StudyMate GPT – AI Study Assistant

> **Built with:** Groq API · LangChain · Streamlit · FAISS · HuggingFace Embeddings

A complete AI-powered study assistant that helps students learn smarter — chat with AI, upload PDFs, get summaries, generate quizzes, and build study plans.

---

## 🚀 Features

| Feature | Description |
|---------|-------------|
| 💬 **Chat Assistant** | General-purpose AI tutor with memory |
| 📄 **PDF Q&A (RAG)** | Upload notes → ask questions → get answers |
| 📝 **Summarizer** | Convert long notes into bullet-point summaries |
| 🧠 **Quiz Generator** | Auto-generate MCQs with explanations |
| 🧒 **ELI5 Explainer** | Explain any topic in simple language |
| 📅 **Study Planner** | Create week-by-week personalized study plans |

---

## 🏗️ Project Structure

```
studymate/
│
├── app.py                    # Main Streamlit application
│
├── utils/
│   ├── __init__.py
│   ├── llm.py                # Groq LLM configuration (central)
│   ├── chat.py               # Chat with history
│   ├── rag.py                # PDF loading + FAISS + RAG pipeline
│   ├── summarizer.py         # Notes summarization
│   ├── quiz_generator.py     # MCQ generation
│   ├── explainer.py          # ELI5 explanations
│   └── study_plan.py         # Study plan creation
│
├── uploads/                  # Uploaded PDF files (auto-created)
├── vectorstore/              # FAISS index (auto-created)
├── .env.example              # Environment variable template
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

---

## ⚡ Quick Start (5 Minutes)

### Step 1: Get a FREE Groq API Key
1. Go to **https://console.groq.com**
2. Sign up (free, takes 1 minute)
3. Click **"Create API Key"**
4. Copy the key (starts with `gsk_...`)

### Step 2: Clone & Setup
```bash
# Clone the repo (or create the folder)
git clone <your-repo-url>
cd studymate

# Create a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

### Step 3: Configure API Key

**Option A – .env file (recommended):**
```bash
cp .env.example .env
# Open .env and replace "your_groq_api_key_here" with your actual key
```

**Option B – Streamlit sidebar:**
Just paste your API key directly in the app's sidebar when it opens.

### Step 4: Run the App
```bash
streamlit run app.py
```

The app opens at **http://localhost:8501** 🎉

---

## 🔧 How Each Feature Works

### 💬 Chat Assistant
- Maintains full conversation history
- System prompt tuned for educational responses
- Uses LangChain message format (Human/AI/System)

### 📄 PDF Q&A (RAG Pipeline)
```
PDF File
  ↓ PyPDFLoader
Text Documents
  ↓ RecursiveCharacterTextSplitter (1000 chars, 200 overlap)
Text Chunks
  ↓ HuggingFace Embeddings (all-MiniLM-L6-v2, runs locally)
Vector Embeddings
  ↓ FAISS Index (similarity search)
Retrieved Chunks (top 4)
  ↓ Groq LLM + Custom Prompt
Answer
```

### 🧠 Quiz Generator
- Generates MCQs with 4 options each
- Includes correct answer + explanation
- Adjusts difficulty (Easy/Medium/Hard)

---

## 🤖 Available Groq Models

| Model | Speed | Quality | Context |
|-------|-------|---------|---------|
| `llama3-8b-8192` | ⚡⚡⚡ Fast | ⭐⭐⭐ Good | 8K tokens |
| `llama3-70b-8192` | ⚡⚡ Medium | ⭐⭐⭐⭐⭐ Best | 8K tokens |
| `mixtral-8x7b-32768` | ⚡⚡ Medium | ⭐⭐⭐⭐ Great | 32K tokens |
| `gemma-7b-it` | ⚡⚡⚡ Fast | ⭐⭐⭐ Good | 8K tokens |

> **Tip:** Use `mixtral-8x7b-32768` for large PDFs (32K context window)

---

## 📡 Sample Groq API Call (Direct)

```python
from groq import Groq

client = Groq(api_key="gsk_YOUR_API_KEY_HERE")

response = client.chat.completions.create(
    model="llama3-8b-8192",
    messages=[
        {"role": "system", "content": "You are a helpful study assistant."},
        {"role": "user", "content": "Explain Newton's 3rd law simply."}
    ],
    temperature=0.5,
    max_tokens=1000
)

print(response.choices[0].message.content)
```

## 📡 Sample LangChain + Groq Call

```python
from langchain_groq import ChatGroq
from langchain.schema import HumanMessage, SystemMessage

llm = ChatGroq(groq_api_key="gsk_YOUR_KEY", model_name="llama3-8b-8192")

messages = [
    SystemMessage(content="You are a study assistant."),
    HumanMessage(content="What is photosynthesis?")
]

response = llm.invoke(messages)
print(response.content)
```

---

## 🚀 Improvements for Resume / Placement

### ⭐ Level 1 (Easy Wins)
- [ ] Add user authentication (Streamlit-Authenticator)
- [ ] Save chat history to JSON files
- [ ] Add dark/light mode toggle
- [ ] Support DOCX and TXT file uploads

### ⭐⭐ Level 2 (Impressive)
- [ ] Deploy to **Streamlit Cloud** (free, one-click)
- [ ] Add **text-to-speech** for explanations
- [ ] Add **flashcard mode** from quiz questions
- [ ] Multiple PDF support in one session

### ⭐⭐⭐ Level 3 (Standout)
- [ ] Replace FAISS with **ChromaDB** (persistent storage)
- [ ] Build **FastAPI backend** + React frontend
- [ ] Add **voice input** using Whisper API
- [ ] Add **progress tracking** with SQLite
- [ ] Multi-language support

---

## 🧯 Troubleshooting

| Error | Solution |
|-------|----------|
| `GROQ_API_KEY not found` | Set it in `.env` or sidebar |
| `ModuleNotFoundError: langchain_groq` | Run `pip install langchain-groq` |
| `FAISS not found` | Run `pip install faiss-cpu` |
| PDF not loading | Ensure file is not password-protected |
| Slow embeddings | First run downloads the model (~90MB), subsequent runs are fast |

---

## 📄 License
MIT License – Free to use, modify, and distribute.

---

**Made with ❤️ using Groq + LangChain + Streamlit**
