"""
utils/study_plan.py
─────────────────────────────────────────────────
Generate personalized, structured study plans based
on the student's subject, time, and goals.
─────────────────────────────────────────────────
"""

from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from utils.llm import get_llm


def generate_study_plan(
    subject: str,
    days: int,
    hours_per_day: float,
    level: str,
    goal: str = ""
) -> str:
    """
    Create a personalized study plan.

    Args:
        subject: What the student wants to study
        days: Total number of days available
        hours_per_day: Study hours available each day
        level: Student's current knowledge level
        goal: What the student wants to achieve

    Returns:
        Detailed, week-by-week study plan as markdown
    """
    llm = get_llm(temperature=0.5)

    total_hours = days * hours_per_day
    weeks = max(1, days // 7)

    prompt = ChatPromptTemplate.from_template("""
You are an expert academic advisor and study coach.

Create a detailed, actionable study plan for a student.

Student Profile:
- Subject: {subject}
- Current Level: {level}
- Total Days: {days} days ({weeks} weeks)
- Study Time: {hours_per_day} hours/day = {total_hours} total hours
- Goal: {goal}

Generate a structured study plan with:

## 📅 Study Plan: {subject}

### 🎯 Goal & Overview
[State the goal and high-level strategy in 2-3 sentences]

### 📊 Study Statistics
- Total Study Time: {total_hours} hours over {days} days
- Daily Commitment: {hours_per_day} hours/day

### 📚 Phase Breakdown
[Divide into 3 phases: Foundation → Core → Mastery]

**Phase 1 – Foundation (First {phase1_days} days)**
Topics to cover:
- [List key topics]
Resources: [Suggest 2-3 free resources: YouTube channels, websites, books]
Daily tasks:
- [Concrete daily activities]

**Phase 2 – Core Learning (Next {phase2_days} days)**
Topics to cover:
- [List key topics]
Practice tasks:
- [Projects, exercises, problem sets]

**Phase 3 – Mastery & Revision (Last {phase3_days} days)**
Activities:
- [Mock tests, revision, projects]

### 🗓️ Week-by-Week Schedule
[Create a week-by-week breakdown with specific topics per week]

| Week | Focus Area | Daily Task | Time |
|------|-----------|------------|------|
[Fill the table]

### ⚡ Daily Routine Template
```
[Time] – Warm up / Review previous day (15 min)
[Time] – Core learning session (X hours)
[Time] – Practice problems / exercises (Y hours)
[Time] – Summary notes (15 min)
```

### 📈 Milestones & Checkpoints
[Define 3-4 measurable milestones to track progress]

### 🛠️ Recommended Resources
**Free:**
- [List 3 free resources]

**Books:**
- [List 2 key books]

**Practice:**
- [List 2 practice platforms]

### 💪 Motivation Tips
[3 short tips to stay consistent]

Be specific, realistic, and encouraging. Tailor everything to the {level} level student.
""")

    # Calculate phase durations
    phase1_days = max(1, days // 4)
    phase2_days = max(1, days // 2)
    phase3_days = max(1, days - phase1_days - phase2_days)

    chain = prompt | llm | StrOutputParser()

    result = chain.invoke({
        "subject": subject,
        "level": level,
        "days": days,
        "weeks": weeks,
        "hours_per_day": hours_per_day,
        "total_hours": total_hours,
        "goal": goal if goal else f"Master {subject}",
        "phase1_days": phase1_days,
        "phase2_days": phase2_days,
        "phase3_days": phase3_days
    })

    return result
