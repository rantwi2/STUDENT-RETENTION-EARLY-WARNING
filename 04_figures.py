"""Step 4 - Publication-quality charts for the README / LinkedIn."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]; T = ROOT / "outputs/tables"; F = ROOT / "outputs/figures"; F.mkdir(parents=True, exist_ok=True)
NAVY, TEAL, ORANGE, GREY, LIGHT = "#12355B", "#1B998B", "#E4572E", "#8A94A0", "#DCE3EA"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY,
                     "axes.titleweight": "bold", "axes.titlecolor": NAVY, "axes.titlesize": 13, "figure.dpi": 150})
AVG = 32.1
def save(fig, name): fig.tight_layout(); fig.savefig(F / name, dpi=170, facecolor="white"); plt.close(fig)
def bar_labels(ax, bars, fmt="{:.0f}%", pad=1.0, horizontal=False):
    for b in bars:
        v = b.get_width() if horizontal else b.get_height()
        (ax.text(v + pad, b.get_y() + b.get_height() / 2, fmt.format(v), va="center", fontsize=9, color=NAVY) if horizontal
         else ax.text(b.get_x() + b.get_width() / 2, v + pad, fmt.format(v), ha="center", fontsize=9, color=NAVY))

# 1. first-semester performance
d = pd.read_csv(T / "q06_first_semester_performance.csv")
fig, ax = plt.subplots(figsize=(7, 4))
b = ax.bar(d.s1_band, d.dropout_rate_pct, color=[ORANGE, ORANGE, TEAL, TEAL])
bar_labels(ax, b); ax.axhline(AVG, color=GREY, ls="--", lw=1); ax.text(3.45, AVG + 1.5, "Overall 32%", ha="right", color=GREY, fontsize=9)
ax.set_ylabel("Dropout rate (%)"); ax.set_ylim(0, 92); ax.set_title("Passing units in semester 1 is the clearest early signal")
ax.set_xlabel("Share of 1st-semester units passed"); save(fig, "01_first_semester_signal.png")

# 2. finance x scholarship
d = pd.read_csv(T / "q05_scholarship_within_financial_strain.csv")
fig, ax = plt.subplots(figsize=(7, 4)); w = 0.36
for i, (fl, lab) in enumerate((("Fees in order", "Fees in order"), ("Financial strain", "Financial strain\n(fees overdue or in debt)"))):
    s = d[d.finance_flag == fl].set_index("scholarship")
    b1 = ax.bar(i - w / 2, s.loc["No scholarship", "dropout_rate_pct"], w, color=ORANGE, label="No scholarship" if i == 0 else None)
    b2 = ax.bar(i + w / 2, s.loc["Scholarship", "dropout_rate_pct"], w, color=TEAL, label="Scholarship" if i == 0 else None)
    bar_labels(ax, b1); bar_labels(ax, b2)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Fees in order", "Financial strain\n(fees overdue or in debt)"])
ax.set_ylabel("Dropout rate (%)"); ax.set_ylim(0, 92); ax.legend(frameon=False)
ax.set_title("Scholarships roughly halve dropout, even under financial strain"); save(fig, "02_finance_scholarship.png")

# 3. courses
d = pd.read_csv(T / "q09_course_ranking.csv").sort_values("dropout_rate_pct")
fig, ax = plt.subplots(figsize=(7.5, 5.4))
b = ax.barh(d.course, d.dropout_rate_pct, color=[ORANGE if v > AVG else TEAL for v in d.dropout_rate_pct])
bar_labels(ax, b, horizontal=True); ax.axvline(AVG, color=GREY, ls="--", lw=1)
ax.set_xlabel("Dropout rate (%)"); ax.set_title("Dropout rate by programme"); ax.set_xlim(0, 65)
save(fig, "03_course_dropout.png")

# 4. stage comparison
d = pd.read_csv(T / "m01_model_by_stage.csv"); d = d[d.model == "Gradient boosting"]
fig, ax = plt.subplots(figsize=(7, 4))
b = ax.bar(d.stage, d.roc_auc, color=[LIGHT, TEAL, NAVY]); bar_labels(ax, b, "{:.2f}", 0.005)
ax.set_ylim(0.5, 1.0); ax.set_ylabel("ROC-AUC (5-fold cross-validation)"); ax.set_title("How early can we see it coming?")
ax.set_xticks(range(3)); ax.set_xticklabels(["At enrolment", "End of 1st semester", "End of 2nd semester"]); save(fig, "04_model_by_stage.png")

# 5. capacity curve
c = pd.read_csv(T / "m02_capacity_curve.csv"); bun = json.loads((ROOT / "outputs/model_bundle.json").read_text()); r = bun["rule"]
fig, ax = plt.subplots(figsize=(7, 4.4))
ax.plot([0] + list(c.top_pct_flagged), [0] + list(c.capture_rate_pct), color=TEAL, lw=2.5, marker="o", ms=4, label="Risk model")
ax.plot([0, 100], [0, 100], color=GREY, ls="--", label="Random selection")
ax.scatter([r["flagged_pct"]], [r["capture_pct"]], color=ORANGE, s=70, zorder=5, label="Simple rule (fees / no units passed)")
ax.annotate(f"Same list size ({r['flagged_pct']:.0f}%): model finds {r['model_capture_same_size_pct']:.0f}%,\nrule finds {r['capture_pct']:.0f}%",
            (r["flagged_pct"], r["capture_pct"]), (46, 38), arrowprops=dict(arrowstyle="-", color=GREY), fontsize=9, color=NAVY)
ax.set_xlabel("% of students flagged for support (highest risk first)"); ax.set_ylabel("% of all dropouts caught")
ax.set_title("Limited counsellor capacity? Target the top of the list"); ax.legend(frameon=False, loc="lower right"); save(fig, "05_capacity_curve.png")

# 6. permutation importance
d = pd.read_csv(T / "m05_permutation_importance.csv").head(8).iloc[::-1]
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(d.feature, d.auc_drop, xerr=d.sd, color=NAVY, ecolor=GREY)
ax.set_xlabel("Drop in ROC-AUC when the variable is shuffled"); ax.set_title("What the model relies on"); save(fig, "06_feature_importance.png")

# 7. fairness
d = pd.read_csv(T / "m04_fairness_audit.csv"); d["label"] = d.attribute + ": " + d.group; d = d.iloc[::-1]
fig, ax = plt.subplots(figsize=(7.5, 5.2))
ax.scatter(d.recall_pct, d.label, color=TEAL, s=60, label="Dropouts correctly flagged (recall)", zorder=3)
ax.scatter(d.false_alarm_pct, d.label, color=ORANGE, s=60, label="Non-dropouts wrongly flagged", zorder=3)
for _, row in d.iterrows(): ax.plot([row.false_alarm_pct, row.recall_pct], [row.label] * 2, color=LIGHT, zorder=1)
ax.set_xlabel("%"); ax.set_title("Fairness audit: who does the model catch?"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=2, fontsize=8); save(fig, "07_fairness_audit.png")
print("figures:", sorted(p.name for p in F.glob("*.png")))
