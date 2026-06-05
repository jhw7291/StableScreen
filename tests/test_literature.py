"""Test literature store operations."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from janus_agent.config import config


class TestLiteratureStore(unittest.TestCase):
    """Test literature ChromaDB store."""

    @classmethod
    def setUpClass(cls):
        """Set up temporary literature store."""
        cls.tmpdir = tempfile.mkdtemp()
        cls.chroma_dir = os.path.join(cls.tmpdir, "chroma_test")
        config["chroma_persist_dir"] = cls.chroma_dir

    def test_build_literature_store(self):
        """Test building the literature store."""
        from janus_agent.literature_store import build_literature_store
        collection = build_literature_store(
            persist_dir=self.chroma_dir,
            collection_name="test_janus_papers",
        )
        self.assertIsNotNone(collection)

    def test_query_literature(self):
        """Test querying the literature store."""
        from janus_agent.literature_store import (
            build_literature_store,
            query_literature,
        )

        build_literature_store(
            persist_dir=self.chroma_dir,
            collection_name="test_janus_papers_q",
        )

        results = query_literature(
            "photocatalytic water splitting",
            n_results=3,
            persist_dir=self.chroma_dir,
            collection_name="test_janus_papers_q",
        )

        self.assertGreater(len(results), 0, "Should return at least 1 result")
        for paper in results:
            self.assertIn("metadata", paper)
            self.assertIn("document", paper)
            self.assertIn("relevance", paper)

    def test_query_returns_relevant_papers(self):
        """Test that queries return papers with relevant content."""
        from janus_agent.literature_store import (
            build_literature_store,
            query_literature,
        )

        build_literature_store(
            persist_dir=self.chroma_dir,
            collection_name="test_relevance",
        )

        # Query for synthesis
        results = query_literature(
            "CVD synthesis of MoSSe monolayer",
            n_results=5,
            persist_dir=self.chroma_dir,
            collection_name="test_relevance",
        )

        # At least one result should mention synthesis or MoSSe
        found = False
        for paper in results:
            content = paper["document"].lower()
            if "synthesis" in content or "mosse" in content or "cvd" in content:
                found = True
                break
        self.assertTrue(found, "Should find at least one paper about synthesis or MoSSe")

    def test_query_empty_result(self):
        """Test query returns empty list for nonsensical query (should still return results due to ChromaDB)."""
        from janus_agent.literature_store import (
            build_literature_store,
            query_literature,
        )

        build_literature_store(
            persist_dir=self.chroma_dir,
            collection_name="test_empty",
        )

        # ChromaDB always returns nearest neighbors, so even nonsensical queries return results
        results = query_literature(
            "xyzzy blarg nonsensical query 12345",
            n_results=1,
            persist_dir=self.chroma_dir,
            collection_name="test_empty",
        )
        # Should return at least 1 result (ChromaDB returns nearest, even if irrelevant)
        self.assertGreaterEqual(len(results), 1)


if __name__ == "__main__":
    unittest.main()
