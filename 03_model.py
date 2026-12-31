"""Step 3 - Early-warning model: how early can we spot students who will drop out, and who should we help first?

* Trained on students whose outcome is known (Graduate vs Dropout, n = 3,630).
* Three "information stages" show how accuracy improves as the year goes on.
* The final model scores the 794 students who are still Enrolled -> a ranked watchlist.
"""
import json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
ROOT = Path(__file__).resolve().parents[1]
tab = ROOT / "outputs/tables"; tab.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(ROOT / "data/processed/students_clean.csv")

CAT = ["course_code", "application_mode", "previous_qualification", "marital_status", "nationality",
       "mother_qualification", "father_qualification", "mother_occupation", "father_occupation"]
BIN = ["daytime", "displaced", "special_needs", "debtor", "tuition_up_to_date", "gender_code", "scholarship", "international"]
NUM_ENROL = ["age_at_enrollment", "application_order", "unemployment_rate", "inflation_rate", "gdp"]
NUM_S1 = ["s1_credited", "s1_enrolled", "s1_evaluations", "s1_approved", "s1_grade", "s1_no_eval", "s1_approval_rate", "s1_eval_rate"]
NUM_S2 = ["s2_credited", "s2_enrolled", "s2_evaluations", "s2_approved", "s2_grade", "s2_no_eval", "s2_approval_rate", "s2_eval_rate"]
STAGES = {"A. At enrolment": NUM_ENROL, "B. End of 1st semester": NUM_ENROL + NUM_S1,
          "C. End of 2nd semester": NUM_ENROL + NUM_S1 + NUM_S2}

def pipe(num, model):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=25, sparse_output=False), CAT),
        ("num", StandardScaler(), num), ("bin", "passthrough", BIN)])
    return Pipeline([("pre", pre), ("model", model)])

def lr():  return LogisticRegression(max_iter=2000, C=0.3)
def gbm(): return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=250, max_leaf_nodes=12,
                                                  min_samples_leaf=25, l2_regularization=1.0, random_state=SEED)

known = df[df.outcome != "Enrolled"].reset_index(drop=True)
active = df[df.outcome == "Enrolled"].reset_index(drop=True)
y = known.dropped_out.values
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
print(f"training set: {len(known):,} students, dropout share {y.mean():.1%}; scoring {len(active):,} active students")

# ---------------- 1. stage comparison (out-of-fold predictions) -------------
rows, oof = [], {}
for stage, num in STAGES.items():
    X = known[CAT + BIN + num]
    for name, mk in (("Logistic regression", lr), ("Gradient boosting", gbm)):
        p = cross_val_predict(pipe(num, mk()), X, y, cv=cv, method="predict_proba")[:, 1]
        oof[(stage, name)] = p
        rows.append(dict(stage=stage, model=name, roc_auc=roc_auc_score(y, p),
                         pr_auc=average_precision_score(y, p), brier=brier_score_loss(y, p)))
stage_tbl = pd.DataFrame(rows).round(3)
stage_tbl.to_csv(tab / "m01_model_by_stage.csv", index=False)
print("\n", stage_tbl.to_string(index=False))

# ---------------- 2. operating model: end of 1st semester, gradient boosting --
STAGE, MODEL = "B. End of 1st semester", "Gradient boosting"
p = oof[(STAGE, MODEL)]
known["risk"] = p

# capacity curve: if staff can only support the top x% of students
order = np.argsort(-p); yo = y[order]; n = len(y)
cap_rows = []
for pct in (5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100):
    k = int(round(n * pct / 100)); caught = yo[:k].sum()
    cap_rows.append(dict(top_pct_flagged=pct, students_flagged=k, dropouts_caught=int(caught),
                         capture_rate_pct=round(100 * caught / y.sum(), 1),
                         precision_pct=round(100 * caught / k, 1), lift=round((caught / k) / y.mean(), 2)))
cap = pd.DataFrame(cap_rows); cap.to_csv(tab / "m02_capacity_curve.csv", index=False)
print("\n", cap.to_string(index=False))

# baseline: simple rule from the SQL analysis
rule = ((known.s1_band == "None passed") | (known.tuition_up_to_date == 0) | (known.debtor == 1)).astype(int).values
rule_row = dict(flagged=int(rule.sum()), flagged_pct=round(100 * rule.mean(), 1),
                capture_pct=round(100 * (rule & y).sum() / y.sum(), 1), precision_pct=round(100 * (rule & y).sum() / rule.sum(), 1))
k = rule.sum(); model_same = yo[:k].sum()
rule_row.update(model_capture_same_size_pct=round(100 * model_same / y.sum(), 1),
                model_precision_same_size_pct=round(100 * model_same / k, 1))
print("\nrule vs model at same list size:", rule_row)

# calibration by decile
known["decile"] = pd.qcut(known.risk.rank(method="first"), 10, labels=False) + 1
calib = known.groupby("decile").agg(students=("risk", "size"), predicted=("risk", "mean"), actual=("dropped_out", "mean")).round(3).reset_index()
calib.to_csv(tab / "m03_calibration.csv", index=False)

# ---------------- 3. fairness audit at a fixed operating point --------------
thr = np.quantile(p, 1 - 0.35)          # flag the top 35% highest-risk students
known["flag"] = (p >= thr).astype(int)
def audit(col, label, mapper=None):
    g = known[col] if mapper is None else known[col].map(mapper)
    out = []
    for val, s in known.groupby(g):
        pos, neg = s[s.dropped_out == 1], s[s.dropped_out == 0]
        out.append(dict(attribute=label, group=val, students=len(s), actual_dropout_pct=round(100 * s.dropped_out.mean(), 1),
                        flagged_pct=round(100 * s.flag.mean(), 1),
                        recall_pct=round(100 * pos.flag.mean(), 1), false_alarm_pct=round(100 * neg.flag.mean(), 1),
                        precision_pct=round(100 * s[s.flag == 1].dropped_out.mean(), 1) if s.flag.sum() else np.nan))
    return out
fair = pd.DataFrame(audit("gender", "Gender") + audit("scholarship", "Scholarship", {0: "No scholarship", 1: "Scholarship"})
                    + audit("age_band", "Age band") + audit("international", "Origin", {0: "Domestic", 1: "International"})
                    + audit("attendance", "Attendance"))
fair.to_csv(tab / "m04_fairness_audit.csv", index=False)
print(f"\nfairness audit @ top-35% flag (risk >= {thr:.2f}):\n", fair.to_string(index=False))

# ---------------- 4. what drives risk? permutation importance --------------
num = STAGES[STAGE]; X = known[CAT + BIN + num]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
m = pipe(num, gbm()).fit(Xtr, ytr)
print("hold-out ROC-AUC (30% unseen):", round(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]), 3))
pi = permutation_importance(m, Xte, yte, scoring="roc_auc", n_repeats=15, random_state=SEED)
label = {"course_code": "Course", "application_mode": "Application mode", "previous_qualification": "Previous qualification",
         "marital_status": "Marital status", "nationality": "Nationality", "mother_qualification": "Mother's qualification",
         "father_qualification": "Father's qualification", "mother_occupation": "Mother's occupation",
         "father_occupation": "Father's occupation", "daytime": "Daytime/evening", "displaced": "Displaced person",
         "special_needs": "Special needs", "debtor": "Debtor", "tuition_up_to_date": "Tuition up to date",
         "gender_code": "Gender", "scholarship": "Scholarship holder", "international": "International",
         "age_at_enrollment": "Age at enrolment", "application_order": "Application order", "unemployment_rate": "Unemployment rate",
         "inflation_rate": "Inflation rate", "gdp": "GDP", "s1_credited": "1st sem credited units", "s1_enrolled": "1st sem enrolled units",
         "s1_evaluations": "1st sem evaluations", "s1_approved": "1st sem approved units", "s1_grade": "1st sem average grade",
         "s1_no_eval": "1st sem units not evaluated", "s1_approval_rate": "1st sem approval rate", "s1_eval_rate": "1st sem evaluation rate"}
imp = pd.DataFrame({"feature": [label.get(c, c) for c in X.columns], "auc_drop": pi.importances_mean, "sd": pi.importances_std})
imp = imp.sort_values("auc_drop", ascending=False).round(4)
imp.to_csv(tab / "m05_permutation_importance.csv", index=False)
print("\n", imp.head(10).to_string(index=False))

# ---------------- 5. score the students who are still enrolled --------------
final = pipe(num, gbm()).fit(known[CAT + BIN + num], y)
active["risk"] = final.predict_proba(active[CAT + BIN + num])[:, 1]
def reasons(r):
    out = []
    if r.tuition_up_to_date == 0: out.append("Tuition overdue")
    if r.debtor == 1: out.append("Has debt")
    if r.s1_approved == 0: out.append("Passed no units in sem 1")
    elif r.s1_approval_rate < 0.5: out.append("Passed under half of sem-1 units")
    if r.s2_enrolled > 0 and r.s2_approval_rate < 0.5: out.append("Weak sem-2 results")
    if r.age_at_enrollment >= 25: out.append("Mature student (25+)")
    if r.scholarship == 0 and (r.tuition_up_to_date == 0 or r.debtor == 1): out.append("No scholarship support")
    return "; ".join(out[:3]) if out else "No single red flag"
active["tier"] = pd.cut(active.risk, [-1, 0.30, 0.60, 2], labels=["Low", "Medium", "High"]).astype(str)
active["main_flags"] = active.apply(reasons, axis=1)
watch = active.sort_values("risk", ascending=False)[["student_id", "course", "age_band", "gender", "risk", "tier", "main_flags"]]
watch["risk"] = watch.risk.round(3)
watch.to_csv(ROOT / "outputs/watchlist_enrolled_students.csv", index=False)
print("\nwatchlist tiers:", watch.tier.value_counts().to_dict())

# ---------------- 5b. robustness: is the model leaning on money variables? --
# Fee status may be recorded *after* a student leaves (dropouts stop paying), so we re-test without it.
BIN_NOFIN = [b for b in BIN if b not in ("debtor", "tuition_up_to_date")]
def pipe_nofin(num, model):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=25, sparse_output=False), CAT),
        ("num", StandardScaler(), num), ("bin", "passthrough", BIN_NOFIN)])
    return Pipeline([("pre", pre), ("model", gbm())])
rob = []
for stage, nm in (("A. At enrolment", STAGES["A. At enrolment"]), ("B. End of 1st semester", STAGES["B. End of 1st semester"])):
    pp = cross_val_predict(pipe_nofin(nm, gbm()), known[CAT + BIN_NOFIN + nm], y, cv=cv, method="predict_proba")[:, 1]
    rob.append(dict(stage=stage, variant="Without fee / debt variables", roc_auc=round(roc_auc_score(y, pp), 3), pr_auc=round(average_precision_score(y, pp), 3)))
    full = stage_tbl[(stage_tbl.stage == stage) & (stage_tbl.model == "Gradient boosting")].iloc[0]
    rob.append(dict(stage=stage, variant="All variables", roc_auc=full.roc_auc, pr_auc=full.pr_auc))
rob = pd.DataFrame(rob).sort_values(["stage", "variant"]); rob.to_csv(tab / "m07_robustness_without_finance.csv", index=False)
print("\nrobustness:\n", rob.to_string(index=False))

# ---------------- 6. save a compact bundle for the dashboard ---------------
bundle = dict(stage=stage_tbl.to_dict("records"), capacity=cap.to_dict("records"), rule=rule_row,
              calibration=calib.to_dict("records"), fairness=fair.replace({np.nan: None}).to_dict("records"),
              importance=imp.head(12).to_dict("records"), watch=watch.head(25).to_dict("records"),
              tiers=watch.tier.value_counts().to_dict(), robust=rob.to_dict('records'), holdout_auc=round(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]), 3))
(ROOT / "outputs/model_bundle.json").write_text(json.dumps(bundle, indent=1))
known[["student_id", "risk", "flag"]].to_csv(tab / "m06_oof_scores_resolved_students.csv", index=False)
