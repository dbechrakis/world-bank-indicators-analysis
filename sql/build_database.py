"""Load the six World Bank indicators into SQLite and run the regional queries.

    python sql/build_database.py

Any missing file, unreadable file or empty indicator stops the script with an error, so the CI step that runs it can fail.
"""

import os
import sqlite3
import sys
from pathlib import Path

import pandas as pd

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wb_indicators.prepare import data_harvesting, prepare_master_dataset  # noqa: E402

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SOURCES = {
    "Nuclear": "nuclear_production.csv",
    "Renew_Prod": "renewable_production.csv",
    "Renew_Cons": "renewable_consumption.csv",
    "GDP": "gdp.csv",
    "Inflation": "inflation.csv",
    "Exports": "exports.csv",
}
EXPECTED_OBSERVATIONS = 10_095  # the count README.md and DETAILS.md quote for the committed files


def load_observations(raw=RAW):
    """All six indicators in long format. Raises if a file is missing, malformed or gives no observations."""
    master = prepare_master_dataset([data_harvesting(Path(raw) / name) for name in SOURCES.values()], list(SOURCES))
    empty = sorted(set(SOURCES) - set(master["Indicator Short"]))
    if empty:
        raise ValueError(f"No observations for {empty} in {raw}")
    return master


def create_database(db_name='world_bank.db'):
    db_path = os.path.join(script_dir, db_name)
    print(f"\n=== DATABASE CREATION ({db_name}) ===")

    conn = sqlite3.connect(db_path)
    conn.execute('PRAGMA foreign_keys = ON')
    c = conn.cursor()

    c.execute('''CREATE TABLE IF NOT EXISTS countries
                 (country_id TEXT PRIMARY KEY, country_name TEXT, region TEXT)''')

    c.execute('''CREATE TABLE IF NOT EXISTS indicators
                 (indicator_id TEXT PRIMARY KEY, indicator_name TEXT, unit TEXT)''')

    c.execute('''CREATE TABLE IF NOT EXISTS "values"
                 (country_id TEXT, indicator_id TEXT, year INTEGER, value REAL,
                 PRIMARY KEY(country_id, indicator_id, year),
                 FOREIGN KEY(country_id) REFERENCES countries(country_id),
                 FOREIGN KEY(indicator_id) REFERENCES indicators(indicator_id))''')

    conn.commit()
    print("Tables created successfully.")
    return conn


def populate_database(conn, df):
    print("\n=== POPULATING DATABASE ===")

    conn.execute('DELETE FROM "values"')
    conn.execute('DELETE FROM countries')
    conn.execute('DELETE FROM indicators')
    countries = df[['Country Code', 'Country Name Standardized', 'Region']].drop_duplicates()
    countries.columns = ['country_id', 'country_name', 'region']
    countries.to_sql('countries', conn, if_exists='append', index=False)

    indicators_data = {
        'indicator_id': ['Nuclear', 'Renew_Prod', 'Renew_Cons', 'GDP', 'Inflation', 'Exports'],
        'indicator_name': ['Nuclear Production', 'Renewable Production', 'Renewable Consumption',
                           'GDP', 'Inflation', 'Exports'],
        'unit': ['% Total', '% Total', '% Total', 'USD', '% Annual', '% GDP']
    }
    pd.DataFrame(indicators_data).to_sql('indicators', conn, if_exists='append', index=False)

    values = df[['Country Code', 'Indicator Short', 'Year', 'Value']].copy()
    values.columns = ['country_id', 'indicator_id', 'year', 'value']
    values.to_sql('values', conn, if_exists='append', index=False)
    conn.commit()
    print("Data inserted successfully.")


def run_queries(conn):
    print("\n=== QUERIES ===")

    print("\nYearly Averages per Region (First 5):")
    q1 = '''
    SELECT c.region, v.indicator_id, v.year, AVG(v.value) as avg_val
    FROM "values" v JOIN countries c ON v.country_id = c.country_id
    GROUP BY c.region, v.indicator_id, v.year
    '''
    print(pd.read_sql_query(q1, conn).head())

    print("\n10-Year Rolling Avg (Example: USA, GDP):")
    q2 = '''
    SELECT year, indicator_id, value,
           CASE WHEN COUNT(*) OVER last_ten = 10 THEN AVG(value) OVER last_ten END AS rolling_10y
    FROM "values"
    WHERE country_id = 'USA' AND indicator_id = 'GDP'
    WINDOW last_ten AS (ORDER BY year ROWS BETWEEN 9 PRECEDING AND CURRENT ROW)
    ORDER BY year
    '''
    print(pd.read_sql_query(q2, conn).tail())

    print("\nTop 5 Countries in Europe for Renewable Production:")
    q3 = '''
    SELECT c.country_name, AVG(v.value) as score
    FROM "values" v JOIN countries c ON v.country_id = c.country_id
    WHERE v.year >= (SELECT MAX(year)-9 FROM "values")
      AND c.region = 'Europe'
      AND v.indicator_id = 'Renew_Prod'
    GROUP BY c.country_name
    ORDER BY score DESC
    LIMIT 5
    '''
    print(pd.read_sql_query(q3, conn))


def main():
    master = load_observations()
    conn = create_database()
    try:
        populate_database(conn, master)
        rows = conn.execute('SELECT count(*) FROM "values"').fetchone()[0]
        if rows != EXPECTED_OBSERVATIONS:
            raise ValueError(f"The database has {rows} observations, not the {EXPECTED_OBSERVATIONS} the README quotes")
        run_queries(conn)
    finally:
        conn.close()
    print(f"\nLoaded {rows} observations.")


if __name__ == "__main__":
    main()
