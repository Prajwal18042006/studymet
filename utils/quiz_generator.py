"""
utils/quiz_generator.py
─────────────────────────────────────────────────
Generate MCQ quiz questions with answers from any topic.
─────────────────────────────────────────────────
"""

from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from utils.llm import get_llm


def generate_quiz(topic: str, num_questions: int = 5, difficulty: str = "Medium") -> str:
    """
    Generate multiple-choice quiz questions on a topic.

    Args:
        topic: The subject/topic or raw notes to generate questions from
        num_questions: How many MCQ questions to generate
        difficulty: "Easy", "Medium", or "Hard"

    Returns:
        Formatted quiz with questions, options, and answers
    """
    llm = get_llm(temperature=0.7)  # Higher temp for varied questions

    # Difficulty-based guidance
    difficulty_guide = {
        "Easy":   "Focus on definitions, basic facts, and recall questions",
        "Medium": "Include application questions, comparisons, and cause-effect",
        "Hard":   "Include analysis, edge cases, and multi-concept integration questions"
    }

    prompt = ChatPromptTemplate.from_template("""
You are an expert educator creating a quiz for students.

Topic / Notes: {topic}
Number of Questions: {num_questions}
Difficulty: {difficulty}
Difficulty Guidance: {difficulty_guide}

Create exactly {num_questions} Multiple Choice Questions (MCQs).

Format EACH question exactly like this:

---
**Q[N]. [Question text]**

- A) [Option A]
- B) [Option B]
- C) [Option C]
- D) [Option D]

✅ **Answer: [Correct letter]) [Correct option]**
💡 **Explanation:** [Brief 1-2 sentence explanation of why this is correct]

---

Rules:
- Make all 4 options plausible (no obviously wrong options)
- Vary question types (What is, Which of, Why does, How does)
- Cover different aspects of the topic
- Keep language clear and unambiguous

Begin the quiz with:
## 📝 Quiz: {topic}
**Difficulty:** {difficulty} | **Questions:** {num_questions}

Generate the quiz now:
""")

    chain = prompt | llm | StrOutputParser()

    result = chain.invoke({
        "topic": topic,
        "num_questions": num_questions,
        "difficulty": difficulty,
        "difficulty_guide": difficulty_guide.get(difficulty, difficulty_guide["Medium"])
    })

    return result
