"""Test database creation and query operations."""

import os
import sys
import tempfile
import unittest

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from janus_agent.config import config
from janus_agent.database import (
    get_db_connection,
    query_janus_materials,
    query_general_2d,
    get_table_schema,
    get_sample_data,
    get_janus_stats,
)


class TestDatabase(unittest.TestCase):
    """Test the Janus materials database."""

    @classmethod
    def setUpClass(cls):
        """Create a temporary database for testing."""
        cls.tmpdir = tempfile.mkdtemp()
        cls.db_path = os.path.join(cls.tmpdir, "test_janus.db")

        # Override config for testing
        config["janus_db_path"] = cls.db_path

        # Initialize database
        from janus_agent.database.seed_data import create_database
        create_database(cls.db_path)

    def test_db_connection(self):
        """Test database connection."""
        conn = get_db_connection(self.db_path)
        self.assertIsNotNone(conn)
        conn.close()

    def test_janus_table_exists(self):
        """Test janus_materials table exists."""
        conn = get_db_connection(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='janus_materials'")
        result = cursor.fetchone()
        self.assertIsNotNone(result)
        conn.close()

    def test_janus_count(self):
        """Test we have Janus materials."""
        conn = get_db_connection(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM janus_materials")
        count = cursor.fetchone()[0]
        self.assertGreater(count, 20, f"Expected >20 Janus materials, got {count}")
        conn.close()

    def test_general_2d_count(self):
        """Test we have general 2D materials."""
        conn = get_db_connection(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM general_2d_materials")
        count = cursor.fetchone()[0]
        self.assertGreater(count, 5, f"Expected >5 general 2D materials, got {count}")
        conn.close()

    def test_query_janus_by_bandgap(self):
        """Test querying Janus materials by bandgap range."""
        df = query_janus_materials(
            "SELECT * FROM janus_materials WHERE bandgap_hse BETWEEN 1.6 AND 2.4",
            db_path=self.db_path,
        )
        self.assertGreater(len(df), 0)
        # All returned materials should have bandgap in range
        for _, row in df.iterrows():
            self.assertGreaterEqual(row["bandgap_hse"], 1.6)
            self.assertLessEqual(row["bandgap_hse"], 2.4)

    def test_query_janus_visible(self):
        """Test querying Janus materials with visible light absorption."""
        df = query_janus_materials(
            "SELECT * FROM janus_materials WHERE absorption_visible = 1",
            db_path=self.db_path,
        )
        self.assertGreater(len(df), 0)

    def test_query_stable_materials(self):
        """Test querying stable Janus materials."""
        df = query_janus_materials(
            "SELECT * FROM janus_materials WHERE e_above_hull < 0.15",
            db_path=self.db_path,
        )
        self.assertGreater(len(df), 0)

    def test_query_magnetic(self):
        """Test querying magnetic Janus materials."""
        df = query_janus_materials(
            "SELECT * FROM janus_materials WHERE magnetic_state = 'FM'",
            db_path=self.db_path,
        )
        self.assertGreater(len(df), 0)
        for _, row in df.iterrows():
            self.assertEqual(row["magnetic_state"], "FM")

    def test_schema(self):
        """Test getting table schema."""
        schema = get_table_schema("janus_materials", db_path=self.db_path)
        self.assertIn("bandgap_hse", schema)
        self.assertIn("cbm_vacuum", schema)
        self.assertIn("dipole_out_of_plane", schema)
        self.assertIn("effective_mass_e", schema)

    def test_stats(self):
        """Test getting database statistics."""
        stats = get_janus_stats(db_path=self.db_path)
        self.assertIn("Bandgap", stats)
        self.assertIn("materials", stats.lower())

    def test_query_general_2d(self):
        """Test querying general 2D materials."""
        df = query_general_2d(
            "SELECT * FROM general_2d_materials WHERE material_class = 'TMD'",
            db_path=self.db_path,
        )
        self.assertGreater(len(df), 0)

    def test_invalid_query_handled(self):
        """Test that invalid SQL is handled gracefully."""
        # This should not crash the database
        try:
            df = query_janus_materials(
                "SELECT * FROM nonexistent_table",
                db_path=self.db_path,
            )
            self.fail("Should have raised an exception")
        except Exception:
            # Expected — table doesn't exist
            pass

    def test_sample_data(self):
        """Test getting sample data."""
        sample = get_sample_data("janus_materials", limit=3, db_path=self.db_path)
        self.assertGreater(len(sample), 0)


if __name__ == "__main__":
    unittest.main()
