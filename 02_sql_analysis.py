"""Step 2 - Run every query in sql/analysis.sql against the SQLite database and export the results."""
import re, sqlite3
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "outputs/tables"; out.mkdir(parents=True, exist_ok=True)
sql = (ROOT / "sql/analysis.sql").read_text()
blocks = re.split(r"^-- name: (\w+)\s*$", sql, flags=re.M)[1:]
with sqlite3.connect(ROOT / "data/processed/students.db") as con:
    for name, body in zip(blocks[::2], blocks[1::2]):
        res = pd.read_sql_query(body, con)
        res.to_csv(out / f"{name}.csv", index=False)
        print(f"\n### {name}\n{res.to_string(index=False)}")
