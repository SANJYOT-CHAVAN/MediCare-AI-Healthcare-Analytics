from pathlib import Path
import pandas as pd
import mysql.connector
from mysql.connector import Error

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "diabetes.csv"

# Set your local MySQL details using environment variables or edit these values.
DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "YOUR_MYSQL_PASSWORD",
    "database": "medicare_ai",
}

def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError("Run python src/download_data.py first.")
    df = pd.read_csv(CSV_PATH)
    conn = mysql.connector.connect(**DB_CONFIG)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS diabetes_patients (
            id INT AUTO_INCREMENT PRIMARY KEY,
            pregnancies INT,
            glucose DOUBLE,
            blood_pressure DOUBLE,
            skin_thickness DOUBLE,
            insulin DOUBLE,
            bmi DOUBLE,
            pedigree_function DOUBLE,
            age INT,
            outcome TINYINT
        )
    """)
    cursor.execute("TRUNCATE TABLE diabetes_patients")
    insert_sql = """
        INSERT INTO diabetes_patients
        (pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, pedigree_function, age, outcome)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
    """
    values = [tuple(row) for row in df.itertuples(index=False, name=None)]
    cursor.executemany(insert_sql, values)
    conn.commit()
    print(f"Loaded {cursor.rowcount} records into diabetes_patients.")
    cursor.close()
    conn.close()

if __name__ == "__main__":
    main()
