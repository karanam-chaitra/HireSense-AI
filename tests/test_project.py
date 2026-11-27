from pathlib import Path
import pytest
from src.skill_extractor import extract_skills,categorize_skills,compare_skills
from src.experience_extractor import extract_skill_experience,experience_range,months_between
from src.feature_engineering import make_features,FEATURES
from src.resume_parser import extract_text
from src.train_model import generate_data,ROLES

def test_skills_and_categories():
    skills=extract_skills("Python, SQL and Power BI. Not pythonista")
    assert skills==["Python","SQL","Power BI"]
    assert "Programming" in categorize_skills(skills)
    assert compare_skills(skills,["SQL","Java"])==(["SQL"],["Java"])

def test_experience_evidence_and_missing():
    rows=extract_skill_experience("Python experience: 4 years. Also SQL.")
    py=next(x for x in rows if x["Skill_Name"]=="Python")
    sql=next(x for x in rows if x["Skill_Name"]=="SQL")
    assert py["Experience_Months"]==48
    assert sql["Experience_Range"]=="Experience Not Available"
    assert experience_range(12)=="Beginner" and experience_range(37)=="Intermediate"

def test_features():
    f=make_features("Python SQL","Python developer SQL",["Python","SQL"],2,4,24)
    assert set(f)==set(FEATURES) and f["Skill_Match_Percentage"]==100

def test_invalid_file():
    with pytest.raises(ValueError): extract_text("bad.txt")

def test_dataset_size_and_roles():
    df=generate_data()
    assert len(df)>=800 and df.Job_Title.nunique()==8 and len(ROLES)==8
