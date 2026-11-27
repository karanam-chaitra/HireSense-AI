"""Dictionary-based skill detection with whole-token matching."""
import re

SKILL_CATEGORIES = {
    "Programming": ["Python", "Java", "C++", "JavaScript", "SQL"],
    "Data Analytics": ["Excel", "Power BI", "Tableau", "Pandas", "NumPy", "Statistics"],
    "AI and Machine Learning": ["Machine Learning", "Deep Learning", "NLP", "Scikit-learn", "TensorFlow", "PyTorch"],
    "Web Development": ["HTML", "CSS", "JavaScript", "React", "Django", "Flask"],
    "Cloud and Tools": ["AWS", "Azure", "Git", "GitHub", "Docker"],
}

def _pattern(skill):
    return r"(?<![\w+#])" + re.escape(skill).replace(r"\ ", r"\s+") + r"(?![\w+#])"

def extract_skills(text, dictionary=None):
    text = text or ""
    catalog = dictionary or SKILL_CATEGORIES
    found = []
    for skills in catalog.values():
        for skill in skills:
            if re.search(_pattern(skill), text, flags=re.I) and skill not in found:
                found.append(skill)
    return found

def categorize_skills(skills, dictionary=None):
    catalog = dictionary or SKILL_CATEGORIES
    return {category: [s for s in skills if s in values] for category, values in catalog.items() if any(s in values for s in skills)}

def compare_skills(candidate_skills, required_skills):
    have = {s.casefold() for s in candidate_skills}
    matches = [s for s in required_skills if s.casefold() in have]
    missing = [s for s in required_skills if s.casefold() not in have]
    return matches, missing
