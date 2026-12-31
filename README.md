# Student Retention Early-Warning System

**Who is likely to drop out, how early can we tell, and who should support teams contact first?**
An end-to-end analytics project on 4,424 real (anonymised) higher-education students: SQL analysis, a predictive model with a fairness audit,
a ranked "who to call first" watchlist, and an interactive dashboard.



![Semester 1 signal](01_first_semester_signal.png)

## Why this project
Dropout costs students their futures and institutions their funding, yet support teams rarely have the capacity to help everyone.
This project answers the questions a Monitoring, Evaluation & Learning (MEL) or student-success team would ask:
what drives dropout, how early is it visible, and how do we focus limited support where it matters most, fairly?

## Headline findings
| Finding | Evidence |
|---|---|
| **Semester 1 is the earliest, clearest signal** | Students who passed *no* first-semester units dropped out **79%** of the time; those who passed *all* of them, **9%**. |
| **Financial strain is a strong red flag** | **71%** dropout among students with overdue fees or debt, versus **24%** with fees in order. |
| **Scholarships are protective** | Holders dropped out **12%** vs **39%** (no scholarship). Even under financial strain: **39%** vs **76%**. |
| **Mature students are most at risk** | Ages 25-29: **58%**, 30+: **54%**, versus **21%** for 19 and under. |
| **Programmes differ widely** | From **15%** (Nursing) to **55%** (Equinculture); the top 4 programmes hold 28% of all dropouts. |
| **We can see it coming early** | Model ROC-AUC **0.86** at enrolment, **0.94** after semester 1, **0.95** after semester 2 (5-fold CV; 0.946 on a 30% hold-out). |
| **Targeting beats spreading thin** | Contacting the riskiest **30%** of students reaches **74%** of dropouts; a simple "fees overdue / no units passed" rule flagging the same number reaches 63%. |

## Project structure
```
data/raw/students_raw.csv      original data (CC BY 4.0, see data/README.md)
data/processed/                cleaned CSV + SQLite database (generated)
sql/analysis.sql               12 documented queries (CTEs, window functions, risk matrix)
src/01_prepare.py              cleaning, label decoding, feature engineering, database build
src/02_sql_analysis.py         runs the SQL and exports result tables
src/03_model.py                models by stage, capacity curve, calibration, fairness, robustness, watchlist
src/04_figures.py              charts
src/05_dashboard.py            builds dashboard/index.html
outputs/tables/                every result table as CSV
outputs/watchlist_enrolled_students.csv   794 active students ranked by risk (anonymised IDs)
docs/                          findings summary, LinkedIn post, CV bullets
```
Reproduce everything with `pip install -r requirements.txt && ./run_all.sh`.

## Method in brief
1. **Data quality** - no missing values or duplicates; checked unit counts are internally consistent; decoded course and marital codes; engineered approval rate, age band, financial-strain flag.
2. **SQL analysis (SQLite)** - dropout by finance, scholarship, semester-1 results, age, gender, attendance, programme (window functions: rank, running share of dropouts), and a 2-way risk matrix.
3. **Model** - logistic regression and gradient boosting, trained on students with a known outcome (Graduate vs Dropout, n = 3,630) and scored on the 794 students *still enrolled*. Three information stages show how accuracy grows through the year.
4. **Operational view** - capture-rate curve ("if we can support X% of students, what share of dropouts do we reach?") compared with a simple rule and with random selection.
5. **Fairness audit** - recall and false-alarm rates by gender, scholarship, age, origin and attendance.

## Responsible-use notes and limitations
* **Fee status may be partly an effect of dropping out** (students who leave stop paying). Removing fee and debt variables lowers AUC only from 0.94 to 0.93 after semester 1 (0.86 to 0.81 at enrolment), so the conclusions do not depend on it.
* **The audit shows uneven recall.** At the 35% operating point the model catches 48% of dropouts among scholarship holders, 67% among students aged 19 or younger, but 85% among men and 90% among those 25+. Differences partly reflect different base rates; before real use, thresholds should be tuned per group and reviewed with staff. Scores should trigger *offers of support*, never sanctions.
* **"Enrolled" students are survivors.** They are still studying, so the model scores them relative to past dropouts; treat the watchlist as a ranking for outreach, not as a probability that each will leave.
* **Single institution, one country, one period.** Patterns will differ elsewhere; the method transfers, the numbers may not. Associations are not causal effects.
* The macro-economic variables (unemployment, inflation, GDP) vary by intake year, not student; they add little and are kept for completeness.

## Skills demonstrated
SQL (CTEs, window functions) - Python (pandas, scikit-learn) - feature engineering - model evaluation (ROC/PR AUC, calibration, cross-validation, permutation importance) - fairness auditing - data storytelling - interactive dashboard (JavaScript/Chart.js) - reproducible project structure.

## Data and credits
Realinho, V., Machado, J., Baptista, L., Martins, M. V. (2021). *Predict Students' Dropout and Academic Success*. UCI Machine Learning Repository, CC BY 4.0. Analysis by **Richmond Antwi**.

6. **Robustness** - model re-run without fee and debt variables.

![Capacity curve](05_capacity_curve.png)

## Live Dashboard

Explore the interactive Student Retention Early Warning Dashboard:

[Launch Student Retention Dashboard]([https://rantwi2.github.io/student-retention-early-warning](https://rantwi2.github.io/STUDENT-RETENTION-EARLY-WARNING/))

## Author

**Richmond Antwi**

Mathematics Educator | Data Analyst | Researcher | Fullstack Developer

- **GitHub:** [rantwi2](https://github.com/rantwi2)
- **LinkedIn:** [Richmond Antwi](https://www.linkedin.com/in/richmond-antwi-66b1841a4/)

*Using mathematics and data analytics to generate actionable insights and support evidence-based decision-making in education.*
