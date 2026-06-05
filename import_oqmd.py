#!/usr/bin/env python3
"""Import semiconductor data from OQMD (Open Quantum Materials Database) into JanusAgent.

OQMD: ~700,000+ DFT calculations, open access REST API, no API key needed.
Downloads stable semiconductor materials and populates the JanusAgent SQLite database.

Usage:
    python import_oqmd.py                    # Download ~15k semiconductors (quick)
    python import_oqmd.py --all              # Download all bandgap>0 materials (~50k)
    python import_oqmd.py --limit 5000       # Download first 5000
"""

import os
import sys
import time
import json
import sqlite3
import urllib.request
import urllib.parse
import argparse

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from janus_agent.config import config
from janus_agent.database import df_to_markdown
from janus_agent.database.seed_data import create_database


OQMD_BASE = "http://oqmd.org/oqmdapi/formationenergy"
BATCH_SIZE = 500  # OQMD default limit per page
SLEEP_BETWEEN = 0.5  # Be nice to the API


def oqmd_query(fields, filter_expr, limit=500, offset=0):
    """Query the OQMD REST API.

    Args:
        fields: Comma-separated field names
        filter_expr: Filter expression (e.g., 'band_gap>1.0 AND stability=0')
        limit: Results per page (max ~500)
        offset: Pagination offset

    Returns:
        dict: API response with 'data' and 'meta' keys
    """
    params = {
        "fields": fields,
        "filter": filter_expr,
        "limit": str(limit),
        "offset": str(offset),
        "format": "json",
    }
    url = OQMD_BASE + "?" + urllib.parse.urlencode(params, quote_via=urllib.parse.quote)

    req = urllib.request.Request(url, headers={"User-Agent": "JanusAgent/0.2"})
    resp = urllib.request.urlopen(req, timeout=60)
    return json.loads(resp.read())


def download_semiconductors(max_total=None):
    """Download all stable semiconductor materials from OQMD.

    Filters:
        - band_gap > 0.5 eV (semiconductors, exclude metals)
        - band_gap < 5.0 eV (exclude wide-gap insulators)
        - stability = 0 (on convex hull = thermodynamically stable)

    Yields:
        dict: Material data
    """
    filter_expr = "band_gap>0.5 AND band_gap<5.0 AND stability=0"
    fields = (
        "name,entry_id,band_gap,delta_e,stability,"
        "ntypes,natoms,volume,spacegroup,prototype,"
        "composition_generic,icsd_id"
    )

    # First, get total count
    print("[OQMD] Checking available data...")
    result = oqmd_query(fields, filter_expr, limit=1, offset=0)
    total = result["meta"]["data_available"]
    print(f"[OQMD] Total stable semiconductors available: {total:,}")

    if max_total:
        total = min(total, max_total)
        print(f"[OQMD] Downloading first {total:,} (limited)")

    downloaded = 0
    offset = 0

    while offset < total:
        batch_limit = min(BATCH_SIZE, total - offset)
        try:
            result = oqmd_query(fields, filter_expr, limit=batch_limit, offset=offset)
        except Exception as e:
            print(f"[OQMD] Error at offset {offset}: {e}. Retrying after 5s...")
            time.sleep(5)
            continue

        batch = result.get("data", [])
        if not batch:
            break

        for item in batch:
            downloaded += 1
            yield item

        offset += len(batch)
        print(f"\r[OQMD] Progress: {downloaded:,}/{total:,} ({100*downloaded/total:.1f}%)", end="", flush=True)

        if offset < total:
            time.sleep(SLEEP_BETWEEN)

    print()
    print(f"[OQMD] Download complete: {downloaded:,} materials")


def import_to_janus(db_path=None, max_total=None):
    """Download OQMD data and import into JanusAgent SQLite.

    Creates a new table 'oqmd_materials' with semiconductor data.
    Also updates the tool configuration to use OQMD as primary data source.
    """
    if db_path is None:
        db_path = config["janus_db_path"]

    # Ensure base database exists
    create_database(db_path)

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Create OQMD materials table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS oqmd_materials (
            entry_id TEXT PRIMARY KEY,
            name TEXT,
            formula TEXT,
            band_gap REAL,
            delta_e REAL,
            stability REAL,
            ntypes INTEGER,
            natoms INTEGER,
            volume REAL,
            spacegroup TEXT,
            prototype TEXT,
            composition_generic TEXT,
            icsd_id TEXT,
            data_source TEXT DEFAULT 'OQMD'
        )
    """)

    # Add indexes for fast querying
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_oqmd_bandgap ON oqmd_materials(band_gap)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_oqmd_delta_e ON oqmd_materials(delta_e)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_oqmd_stability ON oqmd_materials(stability)")

    conn.commit()

    # Download and import
    print("=" * 60)
    print(" JanusAgent OQMD Data Import")
    print("=" * 60)
    print()

    imported = 0
    for material in download_semiconductors(max_total=max_total):
        try:
            cursor.execute("""
                INSERT OR REPLACE INTO oqmd_materials VALUES (
                    :entry_id, :name, :formula, :band_gap, :delta_e, :stability,
                    :ntypes, :natoms, :volume, :spacegroup, :prototype,
                    :composition_generic, :icsd_id, 'OQMD'
                )
            """, {
                "entry_id": material.get("entry_id", ""),
                "name": material.get("name", ""),
                "formula": material.get("name", ""),
                "band_gap": material.get("band_gap"),
                "delta_e": material.get("delta_e"),
                "stability": material.get("stability"),
                "ntypes": material.get("ntypes"),
                "natoms": material.get("natoms"),
                "volume": material.get("volume"),
                "spacegroup": material.get("spacegroup", ""),
                "prototype": material.get("prototype", ""),
                "composition_generic": material.get("composition_generic", ""),
                "icsd_id": str(material.get("icsd_id", "")),
            })
            imported += 1
        except Exception as e:
            print(f"\n[OQMD] Error importing {material.get('name', '?')}: {e}")

    conn.commit()

    # Show stats
    count = cursor.execute("SELECT COUNT(*) FROM oqmd_materials").fetchone()[0]
    stats = cursor.execute("""
        SELECT
            COUNT(*) as total,
            MIN(band_gap) as min_gap,
            MAX(band_gap) as max_gap,
            AVG(band_gap) as avg_gap,
            COUNT(DISTINCT ntypes) as ntypes_count
        FROM oqmd_materials
    """).fetchone()

    print()
    print("=" * 60)
    print(" OQMD Import Summary")
    print("=" * 60)
    print(f"  Total imported:  {count:,}")
    print(f"  Bandgap range:   {stats[1]:.2f} - {stats[2]:.2f} eV")
    print(f"  Average bandgap: {stats[3]:.2f} eV")
    print(f"  DB file:         {db_path}")

    conn.close()

    # Update config to use OQMD
    config["oqmd_available"] = True

    return db_path


def main():
    parser = argparse.ArgumentParser(description="Import OQMD semiconductor data into JanusAgent")
    parser.add_argument("--db-path", default=None, help="Output JanusAgent database path")
    parser.add_argument("--limit", type=int, default=None, help="Max materials to download")
    parser.add_argument("--all", action="store_true", help="Download all semiconductors (may take hours)")
    parser.add_argument("--quick", type=int, default=None, help="Quick download N materials for testing")

    args = parser.parse_args()

    max_total = args.limit
    if args.quick:
        max_total = args.quick
    elif not args.all and max_total is None:
        # Default: download a good subset for quick testing
        max_total = 5000
        print(f"[Default] Downloading {max_total} materials for quick setup.")
        print(f"         Use --all for complete download (~15k materials).")

    import_to_janus(db_path=args.db_path, max_total=max_total)


if __name__ == "__main__":
    main()
