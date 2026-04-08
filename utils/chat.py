"""
utils/chat.py
─────────────────────────────────────────────────
General chat functionality for StudyMate GPT.
Maintains conversation context using LangChain
message history format.
─────────────────────────────────────────────────
"""

from langchain.schema import SystemMessage, HumanMessage, AIMessage
from utils.llm import get_llm

# ── System prompt that defines StudyMate's personality ──────────────────────
SYSTEM_PROMPT = """You are StudyMate GPT, an expert AI study assistant designed to help students learn effectively.

Your personality:
- Friendly, encouraging, and patient
- Clear and structured in explanations
- Use bullet points, headings, and examples
- Always relate complex ideas to real-world scenarios
- Celebrate student effort and curiosity

Your capabilities:
- Answer academic questions across all subjects
- Break down complex topics step-by-step
- Provide memory tips and mnemonics
- Suggest resources and study strategies
- Give examples and analogies

Format your responses with:
## Headings for main sections
- **Bold** for key terms
- Bullet points for lists
- Numbered steps for processes
- 💡 Tip boxes for extra insights

Always end with a follow-up question or encouragement to keep the student engaged."""


def get_chat_response(user_message: str, history: list = []) -> str:
    """
    Generate a chat response from StudyMate GPT.

    Args:
        user_message: The student's latest question
        history: Previous conversation turns (list of dicts with 'role' and 'content')

    Returns:
        AI response as a string
    """
    llm = get_llm(temperature=0.6)

    # Build message list starting with system prompt
    messages = [SystemMessage(content=SYSTEM_PROMPT)]

    # Add conversation history (last 10 messages to avoid token overflow)
    for msg in history[-10:]:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            messages.append(AIMessage(content=msg["content"]))

    # Add the current user message
    messages.append(HumanMessage(content=user_message))

    # Call the LLM
    response = llm.invoke(messages)
    return response.content
