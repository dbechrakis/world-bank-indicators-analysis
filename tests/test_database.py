import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from sql import build_database as db


class DatabaseTests(unittest.TestCase):
    def test_reload_and_constraints(self):
        frame = pd.DataFrame(
            {
                "Country Code": ["USA"],
                "Country Name Standardized": ["United States"],
                "Region": ["North America"],
                "Indicator Short": ["GDP"],
                "Year": [2024],
                "Value": [10.0],
            }
        )
        with tempfile.TemporaryDirectory() as folder, patch.object(db, "script_dir", folder):
            conn = db.create_database()
            db.populate_database(conn, frame)
            db.populate_database(conn, frame)
            self.assertEqual(conn.execute('SELECT count(*) FROM "values"').fetchone()[0], 1)
            self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute('INSERT INTO "values" VALUES ("USA","GDP",2024,20)')
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute('INSERT INTO "values" VALUES ("XXX","GDP",2024,20)')
            conn.close()

    def test_a_missing_or_broken_source_stops_the_load(self):
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder)
            for name in db.SOURCES.values():
                shutil.copy(db.RAW / name, raw / name)
            self.assertEqual(len(db.load_observations(raw)), db.EXPECTED_OBSERVATIONS)
            (raw / "exports.csv").write_text("not,a\nworld,bank file\n")
            with self.assertRaises(Exception):
                db.load_observations(raw)
            (raw / "exports.csv").unlink()
            with self.assertRaises(FileNotFoundError):
                db.load_observations(raw)

    def test_an_indicator_without_values_is_named(self):
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder)
            for name in db.SOURCES.values():
                shutil.copy(db.RAW / name, raw / name)
            header = '"Country Name","Country Code","Indicator Name","Indicator Code","2023","2024"'
            (raw / "gdp.csv").write_text("\n" * 4 + header + '\n"Greece","GRC","GDP","NY.GDP","1.0",""\n', encoding="utf-8")
            self.assertIn("GDP", set(db.load_observations(raw)["Indicator Short"]))
            (raw / "gdp.csv").write_text("\n" * 4 + header.replace("2023", "1990").replace("2024", "1991")
                                         + '\n"Greece","GRC","GDP","NY.GDP","1.0",""\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "GDP"):
                db.load_observations(raw)


if __name__ == "__main__":
    unittest.main()
