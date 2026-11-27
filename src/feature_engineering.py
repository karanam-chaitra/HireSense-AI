"""Leakage-safe numeric matching features used by the classifier."""
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .skill_extractor import extract_skills

FEATURES = ["Text_Similarity_Score", "Skill_Match_Percentage", "Experience_Match_Score", "Preferred_Experience_Score", "Missing_Skill_Count", "Required_Skill_Count", "Relevant_Experience_Months"]

def text_similarity(a, b):
    if not (a or "").strip() or not (b or "").strip(): return 0.0
    matrix = TfidfVectorizer(stop_words="english", ngram_range=(1,2)).fit_transform([a, b])
    return float(cosine_similarity(matrix[0:1], matrix[1:2])[0,0])

def make_features(resume_text, job_description, required_skills, minimum_experience=0, preferred_experience=None, relevant_experience_months=None):
    required = required_skills or extract_skills(job_description)
    have = {s.casefold() for s in extract_skills(resume_text)}
    matches = sum(s.casefold() in have for s in required)
    total = len(required)
    relevant = relevant_experience_months if relevant_experience_months is not None else 0
    years = relevant / 12
    minimum = float(minimum_experience or 0)
    preferred = float(preferred_experience if preferred_experience is not None else minimum)
    return {"Text_Similarity_Score": text_similarity(resume_text, job_description),
      "Skill_Match_Percentage": 100*matches/total if total else 0.0,
      "Experience_Match_Score": min(100, 100*years/minimum) if minimum else 100.0,
      "Preferred_Experience_Score": min(100,100*years/preferred) if preferred else 100.0,
      "Missing_Skill_Count": total-matches, "Required_Skill_Count": total,
      "Relevant_Experience_Months": relevant}

def feature_frame(record):
    import pandas as pd
    return pd.DataFrame([{k: record.get(k, 0) for k in FEATURES}], columns=FEATURES)
