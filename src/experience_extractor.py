"""Conservative skill experience extraction; absent evidence stays unavailable."""
import re
from datetime import date
from .skill_extractor import extract_skills, SKILL_CATEGORIES

def experience_range(months):
    if months <= 12: return "Beginner"
    if months <= 36: return "Junior"
    if months <= 60: return "Intermediate"
    if months <= 96: return "Experienced"
    return "Senior"

def months_between(start, end):
    return max(0, (end.year-start.year)*12 + end.month-start.month)

def extract_skill_experience(text, confirmed=None):
    text = text or ""
    confirmed = confirmed or {}
    records = []
    for skill in extract_skills(text):
        # Only associate explicit duration language within a short window around skill.
        months = confirmed.get(skill)
        source, confidence, status = ("Candidate-confirmed", .95, "Confirmed") if months is not None else (None, 0.0, "Unverified")
        if months is None:
            for match in re.finditer(re.escape(skill), text, re.I):
                snippet = text[max(0, match.start()-100):match.end()+100]
                duration = re.search(r"(\d+(?:\.\d+)?)\s*(years?|yrs?|months?|mos?)\s+(?:of\s+)?(?:experience\s+(?:with|in)\s+)?" + re.escape(skill), snippet, re.I)
                if not duration:
                    duration = re.search(re.escape(skill) + r".{0,50}?(\d+(?:\.\d+)?)\s*(years?|yrs?|months?|mos?)", snippet, re.I)
                if duration:
                    amount = float(duration.group(1)); unit = duration.group(2).lower()
                    months = round(amount * (12 if unit.startswith(("y", "yr")) else 1))
                    source, confidence, status = "Explicit resume statement", .75, "Unverified"
                    break
        category = next((c for c, ss in SKILL_CATEGORIES.items() if skill in ss), "Other")
        records.append({"Skill_Name": skill, "Skill_Category": category, "Experience_Months": months,
            "Experience_Years": round(months/12, 1) if months is not None else None,
            "Experience_Range": experience_range(months) if months is not None else "Experience Not Available",
            "Experience_Type": "Self-reported" if source else None, "Evidence_Source": source,
            "Confidence_Score": confidence, "Verification_Status": status})
    return records
