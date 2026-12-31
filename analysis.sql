-- =====================================================================
-- Student Retention Early-Warning System - SQL analysis (SQLite)
-- Each block starts with "-- name: <table_name>" and is exported to outputs/tables/<table_name>.csv
-- Dropout rate = dropouts / all students in the group (Enrolled students are still active).
-- =====================================================================

-- name: q01_outcome_mix
SELECT outcome,
       COUNT(*)                                             AS students,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1)   AS pct_of_cohort
FROM students
GROUP BY outcome
ORDER BY students DESC;

-- name: q02_fees_and_debt
-- Do students with unpaid fees or debts drop out more often?
SELECT finance_flag,
       COUNT(*)                                            AS students,
       SUM(dropped_out)                                    AS dropouts,
       ROUND(100.0 * AVG(dropped_out), 1)                  AS dropout_rate_pct
FROM students
GROUP BY finance_flag
ORDER BY dropout_rate_pct DESC;

-- name: q03_fees_debt_detail
SELECT CASE tuition_up_to_date WHEN 1 THEN 'Fees up to date' ELSE 'Fees overdue' END AS tuition_status,
       CASE debtor WHEN 1 THEN 'Debtor' ELSE 'No debt' END                            AS debt_status,
       COUNT(*)                           AS students,
       ROUND(100.0 * AVG(dropped_out), 1) AS dropout_rate_pct
FROM students
GROUP BY tuition_up_to_date, debtor
ORDER BY dropout_rate_pct DESC;

-- name: q04_scholarship_effect
SELECT CASE scholarship WHEN 1 THEN 'Scholarship holder' ELSE 'No scholarship' END AS scholarship,
       COUNT(*)                           AS students,
       ROUND(100.0 * AVG(dropped_out), 1) AS dropout_rate_pct,
       ROUND(100.0 * AVG(CASE WHEN outcome = 'Graduate' THEN 1.0 ELSE 0 END), 1) AS graduate_rate_pct
FROM students
GROUP BY scholarship;

-- name: q05_scholarship_within_financial_strain
-- Does a scholarship protect students who are in financial strain?
SELECT finance_flag,
       CASE scholarship WHEN 1 THEN 'Scholarship' ELSE 'No scholarship' END AS scholarship,
       COUNT(*)                           AS students,
       ROUND(100.0 * AVG(dropped_out), 1) AS dropout_rate_pct
FROM students
GROUP BY finance_flag, scholarship
ORDER BY finance_flag, scholarship DESC;

-- name: q06_first_semester_performance
-- The earliest academic warning signal: share of 1st-semester units passed.
SELECT s1_band,
       COUNT(*)                           AS students,
       SUM(dropped_out)                   AS dropouts,
       ROUND(100.0 * AVG(dropped_out), 1) AS dropout_rate_pct
FROM students
GROUP BY s1_band
ORDER BY CASE s1_band WHEN 'None passed' THEN 1 WHEN 'Under half' THEN 2
                      WHEN 'Half or more' THEN 3 ELSE 4 END;

-- name: q07_age_bands
SELECT age_band,
       COUNT(*)                           AS students,
       ROUND(100.0 * AVG(dropped_out), 1) AS dropout_rate_pct
FROM students
GROUP BY age_band
ORDER BY CASE age_band WHEN '<=19' THEN 1 WHEN '20-24' THEN 2 WHEN '25-29' THEN 3 ELSE 4 END;

-- name: q08_gender_attendance
SELECT gender, attendance,
       COUNT(*)                           AS students,
       ROUND(100.0 * AVG(dropped_out), 1) AS dropout_rate_pct
FROM students
GROUP BY gender, attendance
ORDER BY dropout_rate_pct DESC;

-- name: q09_course_ranking
-- Window functions: rank courses by dropout rate and compare each with the university average.
WITH course_stats AS (
    SELECT course,
           COUNT(*)                           AS students,
           SUM(dropped_out)                   AS dropouts,
           100.0 * AVG(dropped_out)           AS dropout_rate
    FROM students
    GROUP BY course
    HAVING COUNT(*) >= 50                     -- ignore tiny programmes
), overall AS (
    SELECT 100.0 * AVG(dropped_out) AS avg_rate FROM students
)
SELECT RANK() OVER (ORDER BY dropout_rate DESC)          AS risk_rank,
       course,
       students,
       dropouts,
       ROUND(dropout_rate, 1)                            AS dropout_rate_pct,
       ROUND(dropout_rate - overall.avg_rate, 1)         AS gap_vs_average_pts,
       ROUND(100.0 * SUM(dropouts) OVER (ORDER BY dropout_rate DESC
             ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
             / SUM(dropouts) OVER (), 1)                 AS cumulative_share_of_dropouts_pct
FROM course_stats, overall
ORDER BY risk_rank;

-- name: q10_risk_matrix_finance_x_academic
-- Combine the two strongest signals into a simple, explainable risk matrix.
SELECT finance_flag, s1_band,
       COUNT(*)                           AS students,
       ROUND(100.0 * AVG(dropped_out), 1) AS dropout_rate_pct
FROM students
GROUP BY finance_flag, s1_band
HAVING COUNT(*) >= 20
ORDER BY dropout_rate_pct DESC;

-- name: q11_rule_based_watchlist_performance
-- A transparent "no-model" rule: flag anyone who has failed every 1st-semester unit
-- OR has overdue fees. How many dropouts does that simple rule catch?
WITH flagged AS (
    SELECT *, CASE WHEN s1_band = 'None passed' OR tuition_up_to_date = 0 OR debtor = 1
                   THEN 1 ELSE 0 END AS flag
    FROM students
    WHERE outcome IN ('Dropout', 'Graduate')
)
SELECT flag,
       COUNT(*)                           AS students,
       SUM(dropped_out)                   AS dropouts,
       ROUND(100.0 * AVG(dropped_out), 1) AS dropout_rate_pct,
       ROUND(100.0 * SUM(dropped_out) / SUM(SUM(dropped_out)) OVER (), 1) AS share_of_all_dropouts_pct
FROM flagged
GROUP BY flag;

-- name: q12_international_displaced
SELECT CASE international WHEN 1 THEN 'International' ELSE 'Domestic' END AS origin,
       CASE displaced WHEN 1 THEN 'Displaced person' ELSE 'Not displaced' END AS displaced,
       COUNT(*)                           AS students,
       ROUND(100.0 * AVG(dropped_out), 1) AS dropout_rate_pct
FROM students
GROUP BY international, displaced;
