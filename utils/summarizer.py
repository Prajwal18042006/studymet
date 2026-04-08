"""
utils/summarizer.py
─────────────────────────────────────────────────
Summarize study notes into structured bullet points.
─────────────────────────────────────────────────
"""

from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from utils.llm import get_llm


def summarize_notes(notes: str, style: str = "Concise Bullets", max_bullets: int = 10) -> str:
    """
    Summarize notes into structured bullet points.

    Args:
        notes: Raw study notes or text to summarize
        style: Summary style ("Concise Bullets", "Detailed Bullets", "Key Concepts Only")
        max_bullets: Maximum number of bullet points to generate

    Returns:
        Formatted summary as markdown string
    """
    llm = get_llm(temperature=0.3)  # Low temp = more faithful summaries

    # Adjust instructions based on chosen style
    style_instructions = {
        "Concise Bullets": "Create very short, punchy bullet points (1 line each)",
        "Detailed Bullets": "Create detailed bullet points with sub-bullets for important details",
        "Key Concepts Only": "Extract only the most critical concepts, definitions, and formulas"
    }

    prompt = ChatPromptTemplate.from_template("""
You are an expert study assistant that creates perfect study summaries.

Task: Summarize the following notes using {style} style.

Instructions:
- Generate at most {max_bullets} bullet points
- {style_instruction}
- Start with a one-line overview of what the notes cover
- Organize bullets by topic/theme where possible
- **Bold** all key terms, formulas, and important names
- Add 📌 emoji for the most critical points
- End with a "🔑 Key Takeaway" section (1-2 sentences)

Notes to Summarize:
{notes}

Output your summary in clean markdown format:
""")

    # Build the LangChain pipeline (LCEL: prompt | llm | parser)
    chain = prompt | llm | StrOutputParser()

    result = chain.invoke({
        "notes": notes,
        "style": style,
        "max_bullets": max_bullets,
        "style_instruction": style_instructions.get(style, style_instructions["Concise Bullets"])
    })

    return result
