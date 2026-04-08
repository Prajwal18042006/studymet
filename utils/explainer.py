"""
utils/explainer.py
─────────────────────────────────────────────────
Explain complex topics in simple, beginner-friendly language.
ELI5 = Explain Like I'm 5
─────────────────────────────────────────────────
"""

from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from utils.llm import get_llm


def explain_eli5(topic: str, audience: str = "A 5-year-old (super simple)") -> str:
    """
    Explain a topic in simple, age-appropriate language with analogies.

    Args:
        topic: The concept or topic to explain
        audience: Who the explanation is for (determines complexity level)

    Returns:
        Simple, structured explanation with analogies and examples
    """
    llm = get_llm(temperature=0.65)

    # Map audience to vocabulary and complexity guidelines
    audience_guide = {
        "A 5-year-old (super simple)":
            "Use very simple words (max 6th grade vocabulary). Use toys, animals, candy as analogies. No jargon at all.",
        "A 10-year-old (basic)":
            "Use everyday language. Use sports, games, school as analogies. Introduce 1-2 technical words with simple definitions.",
        "A high schooler":
            "Use moderate vocabulary. Use pop culture, social media as analogies. Can include some technical terms with explanations.",
        "A college beginner":
            "Use proper terminology but explain each term. Use relatable college-life analogies. Build from basics to complexity."
    }

    prompt = ChatPromptTemplate.from_template("""
You are the world's best teacher who can explain anything simply.

Topic to Explain: {topic}
Audience: {audience}
Language Guide: {audience_guide}

Structure your explanation like this:

## 🧒 {topic} — Simply Explained

### 🤔 What Is It?
[Simple 2-3 sentence definition using the audience's vocabulary]

### 🎯 Real-World Analogy
[One super relatable analogy or story that makes it click]

### 🔍 How It Works (Step by Step)
[3-5 simple steps, each 1-2 sentences]

### 📦 Everyday Examples
[2-3 concrete real-world examples the audience can relate to]

### 💡 Why Does It Matter?
[1 paragraph on why this topic is important or useful]

### 🧠 Remember It This Way
[A memorable trick, rhyme, or mnemonic to recall the concept]

Keep everything fun, engaging, and encouraging. Use emojis sparingly but effectively.
""")

    chain = prompt | llm | StrOutputParser()

    result = chain.invoke({
        "topic": topic,
        "audience": audience,
        "audience_guide": audience_guide.get(audience, audience_guide["A high schooler"])
    })

    return result
