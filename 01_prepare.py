"""Step 1 - Clean the raw data, decode labels, engineer features, build the SQLite database."""
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
raw = pd.read_csv(ROOT / "data/raw/students_raw.csv", encoding="utf-8-sig")

# ---- 1. tidy column names -------------------------------------------------
rename = {
    "Marital status": "marital_status", "Application mode": "application_mode",
    "Application order": "application_order", "Course": "course_code",
    "Daytime/evening attendance": "daytime", "Previous qualification": "previous_qualification",
    "Nacionality": "nationality", "Mother's qualification": "mother_qualification",
    "Father's qualification": "father_qualification", "Mother's occupation": "mother_occupation",
    "Father's occupation": "father_occupation", "Displaced": "displaced",
    "Educational special needs": "special_needs", "Debtor": "debtor",
    "Tuition fees up to date": "tuition_up_to_date", "Gender": "gender_code",
    "Scholarship holder": "scholarship", "Age at enrollment": "age_at_enrollment",
    "International": "international",
    "Curricular units 1st sem (credited)": "s1_credited", "Curricular units 1st sem (enrolled)": "s1_enrolled",
    "Curricular units 1st sem (evaluations)": "s1_evaluations", "Curricular units 1st sem (approved)": "s1_approved",
    "Curricular units 1st sem (grade)": "s1_grade", "Curricular units 1st sem (without evaluations)": "s1_no_eval",
    "Curricular units 2nd sem (credited)": "s2_credited", "Curricular units 2nd sem (enrolled)": "s2_enrolled",
    "Curricular units 2nd sem (evaluations)": "s2_evaluations", "Curricular units 2nd sem (approved)": "s2_approved",
    "Curricular units 2nd sem (grade)": "s2_grade", "Curricular units 2nd sem (without evaluations)": "s2_no_eval",
    "Unemployment rate": "unemployment_rate", "Inflation rate": "inflation_rate", "GDP": "gdp", "Target": "outcome",
}
df = raw.rename(columns=rename)

# ---- 2. data-quality checks (printed so they appear in the run log) -------
assert df.isna().sum().sum() == 0, "unexpected missing values"
print(f"rows={len(df):,}  columns={df.shape[1]}  duplicate rows={df.duplicated().sum()}")
print("outcome counts:", df["outcome"].value_counts().to_dict())
bad = df[(df.s1_approved > df.s1_enrolled + df.s1_credited) | (df.s2_approved > df.s2_enrolled + df.s2_credited)]
print(f"rows where approved units exceed enrolled+credited (kept, flagged): {len(bad)}")

# ---- 3. decode the codes that matter -------------------------------------
course = {1: "Biofuel Production Technologies", 2: "Animation & Multimedia Design", 3: "Social Service (evening)",
          4: "Agronomy", 5: "Communication Design", 6: "Veterinary Nursing", 7: "Informatics Engineering",
          8: "Equinculture", 9: "Management", 10: "Social Service", 11: "Tourism", 12: "Nursing",
          13: "Oral Hygiene", 14: "Advertising & Marketing Mgmt", 15: "Journalism & Communication",
          16: "Basic Education", 17: "Management (evening)"}
marital = {1: "Single", 2: "Married", 3: "Widower", 4: "Divorced", 5: "Facto union", 6: "Legally separated"}
df["course"] = df.course_code.map(course)
df["marital"] = df.marital_status.map(marital)
df["gender"] = np.where(df.gender_code == 1, "Male", "Female")
df["attendance"] = np.where(df.daytime == 1, "Daytime", "Evening")

# ---- 4. feature engineering ----------------------------------------------
df["age_band"] = pd.cut(df.age_at_enrollment, [0, 19, 24, 29, 200], labels=["<=19", "20-24", "25-29", "30+"]).astype(str)
for s in ("s1", "s2"):
    enrolled = df[f"{s}_enrolled"].replace(0, np.nan)
    df[f"{s}_approval_rate"] = (df[f"{s}_approved"] / enrolled)
    df[f"{s}_eval_rate"] = (df[f"{s}_evaluations"] / enrolled)
# students with no units enrolled have no rate -> treat as 0 approval (they have not engaged)
df["s1_approval_rate"] = df["s1_approval_rate"].fillna(0).clip(0, 1)
df["s2_approval_rate"] = df["s2_approval_rate"].fillna(0).clip(0, 1)
df["s1_eval_rate"] = df["s1_eval_rate"].fillna(0)
df["s2_eval_rate"] = df["s2_eval_rate"].fillna(0)
df["s1_band"] = pd.cut(df.s1_approval_rate, [-0.01, 0.0, 0.5, 0.99, 1.0],
                       labels=["None passed", "Under half", "Half or more", "All passed"]).astype(str)
df["finance_flag"] = np.where((df.debtor == 1) | (df.tuition_up_to_date == 0), "Financial strain", "Fees in order")
df["dropped_out"] = (df.outcome == "Dropout").astype(int)
df.insert(0, "student_id", [f"S{i:04d}" for i in range(1, len(df) + 1)])

out = ROOT / "data/processed"; out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "students_clean.csv", index=False)

# ---- 5. SQLite database for the SQL analysis ------------------------------
db = out / "students.db"
db.unlink(missing_ok=True)
with sqlite3.connect(db) as con:
    df.to_sql("students", con, index=False)
    pd.Series(course, name="course").rename_axis("course_code").reset_index().to_sql("dim_course", con, index=False)
    con.execute("CREATE INDEX ix_students_outcome ON students(outcome)")
print("saved:", out / "students_clean.csv", "and", db)
