"""Database initialization and query utilities for JanusAgent."""
import os
import sqlite3
import pandas as pd

from janus_agent.config import config


def df_to_markdown(df, max_rows=50):
    """Convert a DataFrame to markdown table format.

    Pure Python implementation — no tabulate dependency needed.
    """
    if df.empty:
        return "(empty table)"

    # Limit rows
    df = df.head(max_rows)
    cols = df.columns.tolist()

    # Convert all values to strings
    rows = []
    for _, row in df.iterrows():
        str_row = []
        for col in cols:
            val = row[col]
            if isinstance(val, float):
                str_row.append(f"{val:.3f}")
            else:
                str_row.append(str(val))
        rows.append(str_row)

    # Calculate column widths
    col_widths = [len(c) for c in cols]
    for row in rows:
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(cell))

    # Build markdown table
    lines = []
    # Header
    header = "| " + " | ".join(c.ljust(w) for c, w in zip(cols, col_widths)) + " |"
    lines.append(header)
    # Separator
    sep = "|" + "|".join("-" * (w + 2) for w in col_widths) + "|"
    lines.append(sep)
    # Data rows
    for row in rows:
        line = "| " + " | ".join(c.ljust(w) for c, w in zip(row, col_widths)) + " |"
        lines.append(line)

    result = "\n".join(lines)
    if len(df) >= max_rows:
        result += f"\n\n(Showing first {max_rows} of {len(df)} total rows)"

    return result


def get_db_connection(db_path: str = None):
    """Get a connection to the Janus materials database."""
    if db_path is None:
        db_path = config["janus_db_path"]
    if not os.path.exists(db_path):
        from janus_agent.database.seed_data import create_database
        create_database(db_path)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def query_janus_materials(sql_query: str, db_path: str = None) -> pd.DataFrame:
    """Execute a SQL query on the Janus materials table."""
    conn = get_db_connection(db_path)
    try:
        df = pd.read_sql_query(sql_query, conn)
        return df
    finally:
        conn.close()


def query_general_2d(sql_query: str, db_path: str = None) -> pd.DataFrame:
    """Execute a SQL query on the general 2D materials table."""
    conn = get_db_connection(db_path)
    try:
        df = pd.read_sql_query(sql_query, conn)
        return df
    finally:
        conn.close()


def query_oqmd(sql_query: str, db_path: str = None) -> pd.DataFrame:
    """Execute a SQL query on the OQMD materials table."""
    conn = get_db_connection(db_path)
    try:
        df = pd.read_sql_query(sql_query, conn)
        return df
    finally:
        conn.close()


def get_oqmd_stats(db_path: str = None) -> str:
    """Return summary statistics of the OQMD database."""
    conn = get_db_connection(db_path)
    try:
        cursor = conn.cursor()
        # Check if table exists
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='oqmd_materials'")
        if not cursor.fetchone():
            return "OQMD data not imported. Run: python import_oqmd.py"

        cursor.execute("SELECT COUNT(*), MIN(band_gap), MAX(band_gap), AVG(band_gap) FROM oqmd_materials")
        row = cursor.fetchone()
        return (
            f"OQMD Materials: {row[0]:,}\n"
            f"  Bandgap range: {row[1]:.2f} - {row[2]:.2f} eV\n"
            f"  Average bandgap: {row[3]:.2f} eV"
        )
    finally:
        conn.close()


def get_table_schema(table_name: str = "janus_materials", db_path: str = None) -> str:
    """Return the schema of a table as a formatted string."""
    conn = get_db_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(f"PRAGMA table_info({table_name})")
        columns = cursor.fetchall()
        schema_lines = []
        for col in columns:
            schema_lines.append(f"  - {col['name']} ({col['type']})")
        return f"Table: {table_name}\nColumns:\n" + "\n".join(schema_lines)
    finally:
        conn.close()


def get_sample_data(table_name: str = "janus_materials", limit: int = 5, db_path: str = None) -> str:
    """Return sample data from a table as a formatted string."""
    conn = get_db_connection(db_path)
    try:
        df = pd.read_sql_query(f"SELECT * FROM {table_name} LIMIT {limit}", conn)
        return df_to_markdown(df)
    finally:
        conn.close()


def get_janus_stats(db_path: str = None) -> str:
    """Return summary statistics of the Janus database."""
    conn = get_db_connection(db_path)
    try:
        stats = []
        cursor = conn.cursor()

        # Count by structure origin
        cursor.execute(
            "SELECT structure_origin, COUNT(*) FROM janus_materials GROUP BY structure_origin"
        )
        for row in cursor:
            stats.append(f"  {row[0]}: {row[1]} materials")

        # Count by magnetic state
        cursor.execute(
            "SELECT magnetic_state, COUNT(*) FROM janus_materials GROUP BY magnetic_state"
        )
        stats.append("Magnetic states:")
        for row in cursor:
            stats.append(f"  {row[0]}: {row[1]} materials")

        # Bandgap range
        cursor.execute(
            "SELECT MIN(bandgap_hse), MAX(bandgap_hse), AVG(bandgap_hse) FROM janus_materials"
        )
        row = cursor.fetchone()
        stats.append(
            f"Bandgap (HSE) range: {row[0]:.2f} - {row[1]:.2f} eV (avg: {row[2]:.2f})"
        )

        # Synthesis status
        cursor.execute(
            "SELECT synthesis_status, COUNT(*) FROM janus_materials GROUP BY synthesis_status"
        )
        stats.append("Synthesis status:")
        for row in cursor:
            stats.append(f"  {row[0]}: {row[1]} materials")

        return "\n".join(stats)
    finally:
        conn.close()
