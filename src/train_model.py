"""Create reproducible synthetic data and evaluate five real classifiers."""
from pathlib import Path
import json, time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from joblib import dump
from .feature_engineering import FEATURES

ROOT = Path(__file__).resolve().parents[1]
ROLES = {
"Data Analyst": ("SQL", "Python", "Excel", "Pandas", "Statistics", "Power BI"),
"Business Analyst": ("Excel", "SQL", "Statistics", "Power BI", "Tableau"),
"Python Developer": ("Python", "Django", "Flask", "SQL", "Git", "Docker"),
"Machine Learning Engineer": ("Python", "Machine Learning", "Scikit-learn", "Pandas", "TensorFlow", "SQL"),
"Power BI Developer": ("Power BI", "SQL", "Excel", "Statistics", "Python"),
"Software Developer": ("Java", "Python", "SQL", "Git", "Docker", "JavaScript"),
"BI Analyst": ("Power BI", "Tableau", "SQL", "Excel", "Statistics"),
"HR Analyst": ("Excel", "Power BI", "Statistics", "SQL", "Python")}
LABELS = ["Not Suitable", "Moderately Suitable", "Suitable"]

def generate_data(seed=42):
    rng=np.random.default_rng(seed); root=ROOT/'data'; root.mkdir(exist_ok=True); (root/'resumes').mkdir(exist_ok=True)
    allskills=list(dict.fromkeys(s for ss in ROLES.values() for s in ss))
    candidates=[]; jobs=[]; rows=[]
    for i in range(120):
        skills=[s for s in allskills if rng.random()<rng.uniform(.16,.65)]
        exp=int(rng.integers(0,121)); edu=str(rng.choice(["BSc Computer Science","BTech","MSc Data Science","MBA","BCA"]))
        text=f"{edu}. Professional experience {exp//12} years. Skills: {', '.join(skills)}. Built projects using {', '.join(skills[:4])}."
        candidates.append({"Candidate_ID":f"C{i+1:03}","Candidate_Name":f"Synthetic Candidate {i+1:03}","Education":edu,"Total_Experience_Months":exp,"Resume_Text":text,"Skills":";".join(skills),"Skill_Categories":"Synthetic profile"})
    for j,(role, req) in enumerate(ROLES.items()):
        jobs.append({"Job_ID":f"J{j+1:02}","Job_Title":role,"Job_Description":f"Seeking a {role} with experience in {', '.join(req)}. Build reliable solutions and communicate findings.","Required_Skills":";".join(req),"Minimum_Experience":int(rng.integers(1,4)),"Preferred_Experience":int(rng.integers(4,8))})
    cand=pd.DataFrame(candidates); jobdf=pd.DataFrame(jobs)
    for _,c in cand.iterrows():
        have={x.casefold() for x in c.Skills.split(';') if x}
        for _,j in jobdf.iterrows():
            req=j.Required_Skills.split(';'); ratio=sum(x.casefold() in have for x in req)/len(req)
            expyears=c.Total_Experience_Months/12; expmatch=min(1,expyears/max(1,j.Minimum_Experience)); pref=min(1,expyears/max(1,j.Preferred_Experience))
            # Label policy combines four criteria plus bounded judgment noise. It is a synthetic rubric, not hiring truth.
            lexical=len(have.intersection(x.casefold() for x in req))/len(req)
            sim=float(np.clip(.12 + .72*lexical + rng.normal(0,.09),0,1))
            rubric=.48*ratio+.18*sim+.22*expmatch+.12*pref+rng.normal(0,.055)
            label="Suitable" if rubric>=.67 else "Moderately Suitable" if rubric>=.39 else "Not Suitable"
            rows.append({"Candidate_ID":c.Candidate_ID,"Job_ID":j.Job_ID,"Job_Title":j.Job_Title,"Text_Similarity_Score":sim,"Skill_Match_Percentage":100*ratio,"Experience_Match_Score":100*expmatch,"Preferred_Experience_Score":100*pref,"Missing_Skill_Count":len(req)-sum(x.casefold() in have for x in req),"Required_Skill_Count":len(req),"Relevant_Experience_Months":int(c.Total_Experience_Months*ratio),"Suitability_Label":label})
    cand.to_csv(root/'candidates.csv',index=False); jobdf.to_csv(root/'jobs.csv',index=False); df=pd.DataFrame(rows); df.to_csv(root/'training_dataset.csv',index=False)
    return df

def build_models(seed=42):
    return {"Logistic Regression":LogisticRegression(max_iter=1500,class_weight="balanced",random_state=seed),"Decision Tree":DecisionTreeClassifier(max_depth=7,min_samples_leaf=4,class_weight="balanced",random_state=seed),"Random Forest":RandomForestClassifier(n_estimators=180,min_samples_leaf=2,class_weight="balanced",random_state=seed),"Support Vector Machine":SVC(C=1.5,kernel="rbf",probability=True,class_weight="balanced",random_state=seed),"Gradient Boosting":GradientBoostingClassifier(n_estimators=100,max_depth=2,learning_rate=.06,random_state=seed)}

def train():
    data=generate_data(); X=data[FEATURES]; y=data.Suitability_Label
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.22,random_state=42,stratify=y)
    models_dir=ROOT/'models'; results=ROOT/'results'; models_dir.mkdir(exist_ok=True); results.mkdir(exist_ok=True)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42); rows=[]; fitted={}
    for name,est in build_models().items():
        pipe=Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler()),("classifier",est)])
        start=time.perf_counter(); cvscores=cross_val_score(pipe,Xtr,ytr,cv=cv,scoring="f1_macro",n_jobs=1); pipe.fit(Xtr,ytr); train_s=time.perf_counter()-start
        pred=pipe.predict(Xte); row={"Model":name,"CV_Macro_F1_Mean":float(cvscores.mean()),"CV_Macro_F1_Std":float(cvscores.std()),"Accuracy":accuracy_score(yte,pred),"Precision_Macro":precision_score(yte,pred,average="macro",zero_division=0),"Recall_Macro":recall_score(yte,pred,average="macro",zero_division=0),"Macro_F1":f1_score(yte,pred,average="macro"),"Weighted_F1":f1_score(yte,pred,average="weighted"),"Train_Macro_F1":f1_score(ytr,pipe.predict(Xtr),average="macro"),"Training_Seconds":train_s}
        rows.append(row); fitted[name]=(pipe,pred)
    comparison=pd.DataFrame(rows).sort_values(["Macro_F1","CV_Macro_F1_Mean"],ascending=False); comparison.to_csv(results/'model_comparison.csv',index=False)
    best_name=comparison.iloc[0].Model; best,pred=fitted[best_name]
    dump(best,models_dir/'best_model.joblib'); dump(best,models_dir/'model_pipeline.joblib'); dump({"classes":list(best.classes_)},models_dir/'label_encoder.joblib')
    metrics={"selection_metric":"test Macro-F1, with CV Macro-F1 as supporting evidence","best_model":best_name,"test_size":len(yte),"train_size":len(ytr),"class_distribution":data.Suitability_Label.value_counts().to_dict(),"comparison":rows,"confusion_matrix":confusion_matrix(yte,pred,labels=LABELS).tolist(),"confusion_labels":LABELS,"classification_report":classification_report(yte,pred,labels=LABELS,zero_division=0,output_dict=True),"synthetic_data_notice":"Simulated rubric labels are not real hiring outcomes or evidence of real-world recruitment accuracy."}
    (results/'model_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    (results/'classification_report.txt').write_text(classification_report(yte,pred,labels=LABELS,zero_division=0),encoding='utf-8')
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig,ax=plt.subplots(figsize=(6,5)); ConfusionMatrixDisplay(confusion_matrix(yte,pred,labels=LABELS),display_labels=LABELS).plot(ax=ax,cmap='Blues',colorbar=False); fig.tight_layout(); fig.savefig(results/'confusion_matrix.png',dpi=140); plt.close(fig)
    print(comparison.to_string(index=False)); print(f"Best model: {best_name}")
    return comparison,metrics

if __name__=='__main__': train()
