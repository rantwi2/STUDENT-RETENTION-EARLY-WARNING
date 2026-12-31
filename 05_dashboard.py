"""Step 5 - Build the interactive, self-contained HTML dashboard (works on GitHub Pages)."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data/processed/students_clean.csv")
bundle = json.loads((ROOT / "outputs/model_bundle.json").read_text())
courses = sorted(df.course.unique())
age = ["<=19", "20-24", "25-29", "30+"]; s1 = ["None passed", "Under half", "Half or more", "All passed"]
out = ["Dropout", "Enrolled", "Graduate"]
rec = [[courses.index(r.course), 0 if r.gender == "Female" else 1, int(r.scholarship), age.index(r.age_band),
        0 if r.attendance == "Daytime" else 1, s1.index(r.s1_band), int(r.finance_flag == "Financial strain"), out.index(r.outcome)]
       for r in df.itertuples()]
data = dict(courses=courses, age=age, s1=s1, rec=rec, **{k: bundle[k] for k in
            ("stage", "capacity", "rule", "fairness", "importance", "watch", "tiers", "holdout_auc", "robust")})
html = (ROOT / "dashboard/template.html").read_text().replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
(ROOT / "dashboard/index.html").write_text(html)
print("dashboard written:", round(len(html) / 1024), "KB")
