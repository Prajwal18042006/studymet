"""
utils/llm.py
─────────────────────────────────────────────────
Central LLM configuration using Groq + LangChain.
All other modules import get_llm() from here.
─────────────────────────────────────────────────
"""

import os
from langchain_groq import ChatGroq

def get_llm(temperature: float = 0.5):
    """
    Returns a configured ChatGroq LLM instance.

    Args:
        temperature: Controls creativity (0.0 = focused, 1.0 = creative)

    Returns:
        ChatGroq instance ready for use

    NOTE: Reads GROQ_API_KEY and GROQ_MODEL from environment variables.
          Set them in your .env file or via the Streamlit sidebar.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    model   = os.environ.get("GROQ_MODEL", "llama3-8b-8192")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set!\n"
            "→ Set it in .env file OR enter it in the Streamlit sidebar.\n"
            "→ Get a free key at: https://console.groq.com"
        )

    llm = ChatGroq(
        groq_api_key=api_key,
        model_name=model,
        temperature=temperature,
    )
    return llm
