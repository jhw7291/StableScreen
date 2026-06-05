"""JanusAgent core engine — self-contained ReAct agent.

No dependency on LangChain. Uses raw HTTP requests to the DeepSeek/OpenAI API.
All computation is pure database lookup — no ML inference, no DFT, no GPU.
"""

import json
import re
import os
import sqlite3
import hashlib
import functools
import threading
import pandas as pd
import urllib.request
import urllib.error

from janus_agent.config import config
from janus_agent.database import (
    get_db_connection,
    get_table_schema,
    get_sample_data,
    get_janus_stats,
    query_janus_materials,
    query_general_2d,
    query_oqmd,
    get_oqmd_stats,
    df_to_markdown,
)
from janus_agent.database.seed_data import create_database, create_app_requirements_table


# -- DeepSeek/OpenAI API Client (no langchain needed) --

def call_llm(messages, model=None, temperature=None, max_tokens=4096):
    """Call the DeepSeek/OpenAI-compatible chat API.

    Args:
        messages: List of {"role": str, "content": str}
        model: Model name
        temperature: Generation temperature
        max_tokens: Max response tokens

    Returns:
        str: The LLM's text response
    """
    if model is None:
        model = config["model"]
    if temperature is None:
        temperature = config["temperature"]

    api_key = (
        config["api_key"] or
        os.environ.get("DEEPSEEK_API_KEY") or
        os.environ.get("OPENAI_API_KEY")
    )

    if not api_key:
        return "ERROR: No API key configured. Set DEEPSEEK_API_KEY environment variable."

    api_base = config["api_base"] or "https://api.deepseek.com"
    url = f"{api_base}/chat/completions" if "deepseek" in api_base else f"{api_base}/v1/chat/completions"
    if not url.startswith("http"):
        url = f"{api_base}/v1/chat/completions"

    # Handle both deepseek and openai API paths
    if "deepseek.com" in api_base:
        url = "https://api.deepseek.com/chat/completions"
    elif "openai.com" in api_base:
        url = "https://api.openai.com/v1/chat/completions"

    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode("utf-8")

    req = urllib.request.Request(url, data=payload, headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    })

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8") if e.fp else str(e)
        return f"ERROR: API call failed ({e.code}): {error_body[:500]}"
    except Exception as e:
        return f"ERROR: {str(e)}"


# -- Literature Store (simple TF-IDF based, no chromadb needed) --

class SimpleLiteratureStore:
    """In-memory literature store using keyword matching.

    Falls back gracefully when ChromaDB is not available.
    """

    def __init__(self):
        self.papers = self._load_papers()

    def _load_papers(self):
        """Load paper data."""
        from janus_agent.literature_store import JANUS_PAPERS
        return JANUS_PAPERS

    def search(self, query, n_results=5):
        """Simple keyword-based search."""
        query_lower = query.lower()
        query_words = set(query_lower.split())

        scored = []
        for paper in self.papers:
            # Combine all text for searching
            text = (
                paper["title"] + " " +
                paper["abstract"] + " " +
                paper.get("keywords", "") + " " +
                paper.get("materials_studied", "")
            ).lower()

            # Score by keyword overlap
            score = 0
            for word in query_words:
                if word in text:
                    score += 1

            # Bonus for title match
            for word in query_words:
                if len(word) > 3 and word in paper["title"].lower():
                    score += 2

            if score > 0:
                scored.append((score, paper))

        scored.sort(key=lambda x: x[0], reverse=True)

        results = []
        for score, paper in scored[:n_results]:
            max_possible = len(query_words) * 3
            relevance = min(score / max(1, max_possible), 1.0)
            doc_text = (
                f"Title: {paper['title']}\n"
                f"Authors: {paper['authors']}\n"
                f"Year: {paper['year']}\n"
                f"Journal: {paper['journal']}\n"
                f"DOI: {paper['doi']}\n"
                f"Abstract: {paper['abstract']}"
            )
            results.append({
                "document": doc_text,
                "metadata": {
                    "title": paper["title"],
                    "authors": paper["authors"],
                    "year": paper["year"],
                    "journal": paper["journal"],
                    "doi": paper["doi"],
                    "keywords": paper.get("keywords", ""),
                    "synthesis_method": paper.get("synthesis_method", "") or "",
                    "materials_studied": paper.get("materials_studied", ""),
                },
                "relevance": round(relevance, 3),
            })

        return results


# -- Caching layer (avoids redundant DB queries + LLM calls) --

_sql_cache = {}
_cache_lock = threading.Lock()


def _cache_key(sql):
    return hashlib.md5(sql.encode()).hexdigest()


def _cached_query(query_fn, sql, cache=None):
    """Execute a SQL query with caching. Same query returns cached result."""
    if cache is None:
        cache = _sql_cache
    key = _cache_key(sql)
    with _cache_lock:
        if key in cache:
            return cache[key], True  # (result, from_cache)
    df = query_fn(sql)
    with _cache_lock:
        cache[key] = df
    return df, False


# -- Band alignment checker (water splitting, CO2 reduction) --

# Standard redox potentials vs vacuum (eV)
# SHE (Standard Hydrogen Electrode) = -4.44 eV vs vacuum (IUPAC)
# Higher energy = closer to vacuum = LESS negative
# CBM > HER_pot: electrons can reduce H+ (CBM higher in energy than HER)
# VBM < OER_pot: holes can oxidize H2O (VBM lower in energy than OER)
REDOX_POTENTIALS = {
    "HER": {"name": "H+/H2 reduction", "potential_vs_vacuum": -4.44, "condition": "CBM > -4.44 eV"},
    "OER": {"name": "O2/H2O oxidation", "potential_vs_vacuum": -5.67, "condition": "VBM < -5.67 eV"},
    "CO2_CH4": {"name": "CO2/CH4 reduction", "potential_vs_vacuum": -4.20, "condition": "CBM > -4.20 eV"},
    "CO2_CO": {"name": "CO2/CO reduction", "potential_vs_vacuum": -3.93, "condition": "CBM > -3.93 eV"},
    "CO2_HCOOH": {"name": "CO2/HCOOH reduction", "potential_vs_vacuum": -4.05, "condition": "CBM > -4.05 eV"},
    "N2_NH3": {"name": "N2/NH3 reduction", "potential_vs_vacuum": -3.72, "condition": "CBM > -3.72 eV"},
}


def check_band_alignment(cbm_vacuum, vbm_vacuum, application="water_splitting"):
    """Check if band edges satisfy redox potentials for a given application.

    Args:
        cbm_vacuum: Conduction band minimum vs vacuum (eV)
        vbm_vacuum: Valence band maximum vs vacuum (eV)
        application: "water_splitting", "CO2_reduction", "N2_reduction"

    Returns:
        dict: Assessment with pass/fail for each half-reaction
    """
    results = {}
    if application == "water_splitting":
        # CBM higher energy = less negative vs vacuum → electrons flow downhill to H+
        her_ok = cbm_vacuum > REDOX_POTENTIALS["HER"]["potential_vs_vacuum"]
        # VBM lower energy = more negative vs vacuum → holes flow uphill from H2O
        oer_ok = vbm_vacuum < REDOX_POTENTIALS["OER"]["potential_vs_vacuum"]
        results["HER"] = {"ok": her_ok, "margin": abs(cbm_vacuum - REDOX_POTENTIALS["HER"]["potential_vs_vacuum"])}
        results["OER"] = {"ok": oer_ok, "margin": abs(vbm_vacuum - REDOX_POTENTIALS["OER"]["potential_vs_vacuum"])}
        results["overall"] = her_ok and oer_ok
    elif application == "CO2_reduction":
        co2_ok = cbm_vacuum < REDOX_POTENTIALS["CO2_CH4"]["potential_vs_vacuum"]
        results["CO2_CH4"] = {"ok": co2_ok, "margin": abs(cbm_vacuum - REDOX_POTENTIALS["CO2_CH4"]["potential_vs_vacuum"])}
    return results


def auto_band_check(materials_df):
    """Auto-check band alignment for all materials with CBM/VBM data.

    Returns the dataframe with added columns: HER_ok, OER_ok, water_splitting_ok
    """
    if "cbm_vacuum" not in materials_df.columns or "vbm_vacuum" not in materials_df.columns:
        return materials_df

    df = materials_df.copy()
    her_pot = REDOX_POTENTIALS["HER"]["potential_vs_vacuum"]
    oer_pot = REDOX_POTENTIALS["OER"]["potential_vs_vacuum"]

    df["HER_ok"] = df["cbm_vacuum"].apply(lambda x: "Yes" if pd.notna(x) and x > her_pot else ("Marginal" if pd.notna(x) and abs(x - her_pot) < 0.1 else "No"))
    df["OER_ok"] = df["vbm_vacuum"].apply(lambda x: "Yes" if pd.notna(x) and x < oer_pot else ("Marginal" if pd.notna(x) and abs(x - oer_pot) < 0.1 else "No"))
    df["water_splitting_ok"] = df.apply(
        lambda r: "Yes" if r["HER_ok"] == "Yes" and r["OER_ok"] == "Yes" else (
            "Partial" if r["HER_ok"] == "Yes" or r["OER_ok"] == "Yes" else "No"
        ), axis=1
    )
    return df


# -- SQL validator (catches common LLM-generated SQL errors) --

def _validate_sql(sql, table_name):
    """Basic SQL validation before execution."""
    sql_upper = sql.upper().strip()
    if not sql_upper.startswith("SELECT"):
        raise ValueError(f"Only SELECT allowed, got: {sql[:50]}")
    forbidden = ["INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "EXEC", "TRUNCATE"]
    for word in forbidden:
        if word in sql_upper:
            raise ValueError(f"Forbidden keyword '{word}' in SQL")
    if table_name.lower() not in sql.lower():
        raise ValueError(f"SQL must reference table '{table_name}'")
    return True


def _relax_sql(sql, bandgap_col="bandgap_hse", stability_col="e_above_hull"):
    """Auto-relax SQL constraints: widen bandgap range, increase stability threshold."""
    relaxed = sql

    # Relax bandgap: expand range by +/- 0.3 eV
    relaxed = re.sub(
        rf'({bandgap_col})\s*BETWEEN\s*([\d.]+)\s*AND\s*([\d.]+)',
        lambda m: f"{m.group(1)} BETWEEN {float(m.group(2))-0.3:.1f} AND {float(m.group(3))+0.3:.1f}",
        relaxed, flags=re.IGNORECASE
    )
    relaxed = re.sub(
        rf'({bandgap_col})\s*<=\s*([\d.]+)',
        lambda m: f"{m.group(1)} <= {float(m.group(2))+0.3:.1f}",
        relaxed, flags=re.IGNORECASE
    )
    relaxed = re.sub(
        rf'({bandgap_col})\s*<\s*([\d.]+)',
        lambda m: f"{m.group(1)} < {float(m.group(2))+0.3:.1f}",
        relaxed, flags=re.IGNORECASE
    )
    relaxed = re.sub(
        rf'({bandgap_col})\s*>=\s*([\d.]+)',
        lambda m: f"{m.group(1)} >= {float(m.group(2))-0.3:.1f}",
        relaxed, flags=re.IGNORECASE
    )
    relaxed = re.sub(
        rf'({bandgap_col})\s*>\s*([\d.]+)',
        lambda m: f"{m.group(1)} > {float(m.group(2))-0.3:.1f}",
        relaxed, flags=re.IGNORECASE
    )

    # Relax stability
    relaxed = re.sub(
        rf'({stability_col})\s*<\s*([\d.]+)',
        lambda m: f"{m.group(1)} < {float(m.group(2))+0.1:.2f}",
        relaxed, flags=re.IGNORECASE
    )

    return relaxed


# -- ReAct Agent Loop --

# Agent system prompt
SYSTEM_PROMPT = """You are a computational materials scientist specializing in Janus 2D semiconductors.
Janus 2D materials (MXY) have different chalcogen atoms on top and bottom, creating an intrinsic dipole.

You have access to these tools:
1. **janus_db** — Query Janus 2D materials (25 entries, CBM/VBM/dipole/band alignment)
   Properties: bandgap_hse, cbm_vacuum, vbm_vacuum, dipole_out_of_plane, effective_mass_e/h,
   e_above_hull, dielectric_constant, magnetic_state, absorption_visible, synthesis_status, etc.

2. **oqmd** — PRIMARY semiconductor database: OQMD (2000+ DFT materials).
   Properties: band_gap, delta_e (formation energy), stability (hull distance),
   volume, spacegroup, prototype. Use for ALL general semiconductor queries.

3. **app_match** — Match materials to application requirements (water splitting, CO2 reduction,
   piezoelectric, spintronics, photodetectors, FETs)

4. **synthesis** — Search for synthesis methods and feasibility in the literature

5. **literature** — General literature search on Janus 2D semiconductors

6. **oqmd** — Query the OQMD database (Open Quantum Materials Database, 700k+ DFT calculations).
   For general semiconductor queries beyond Janus. Properties: band_gap, delta_e (formation energy),
   stability (hull distance), volume, spacegroup, prototype. Use for broad semiconductor screening.

You must use the EXACT ReAct format below. Do not deviate from this format.

## Format
Question: the user's question
Thought: I need to reason about what to do next
Action: tool_name
Action Input: detailed input for the tool
Observation: [the tool's response will appear here]
... (repeat as needed)
Thought: I now have enough information
Final Answer: [comprehensive answer with specific data]

## Database Schema (janus_db)
{janus_schema}

## Rules - CRITICAL
- **MUST call at least one tool BEFORE giving Final Answer.** Never skip tools!
- If you find yourself writing a Final Answer without having called any tool, STOP and call a tool first.
- For material property queries, use janus_db or oqmd first
- The janus_db tool takes natural language queries (it auto-generates SQL)
- Always cite specific numerical values from tool results (not from memory)
- Mention synthesis status (synthesized vs predicted)
- If a query returns nothing, retry with relaxed constraints OR try a different tool
- Be conservative in recommendations — prioritize stable (low e_above_hull) materials
- When comparing materials, use database values, not training data"""


def build_tool_response(tool_name, tool_input):
    """Execute a tool and return its response."""
    try:
        if tool_name == "janus_db":
            return _execute_janus_db(tool_input)
        elif tool_name == "search_2d":
            return _execute_search_2d(tool_input)
        elif tool_name == "app_match":
            return _execute_app_match(tool_input)
        elif tool_name == "synthesis":
            return _execute_synthesis(tool_input)
        elif tool_name == "literature":
            return _execute_literature(tool_input)
        elif tool_name == "oqmd":
            return _execute_oqmd(tool_input)
        else:
            return f"Unknown tool: {tool_name}. Available tools: janus_db, oqmd, app_match, synthesis, literature"
    except Exception as e:
        return f"Tool execution error: {str(e)}"


def _execute_janus_db(question):
    """Execute a Janus DB query using LLM-generated SQL."""
    # Get schema
    schema = get_table_schema("janus_materials")
    sample = get_sample_data("janus_materials", limit=5)
    stats = get_janus_stats()

    # Ask LLM to generate SQL
    sql_prompt = f"""You are a SQL expert. Convert this question to a SQLite SELECT query against the `janus_materials` table.

## Schema
{schema}

## Sample Data
{sample}

## Rules
- Use bandgap_hse for bandgap queries (HSE06 functional)
- Use e_above_hull for stability (lower = more stable)
- Use absorption_visible (1=yes, 0=no)
- Use magnetic_state in ('NM','FM','AFM')
- Use synthesis_status in ('synthesized','predicted')
- Only SELECT statements allowed
- Limit to 20 results max
- Sort results meaningfully if appropriate

## Question
{question}

## SQL Query (ONLY the SQL, no explanation):"""

    messages = [
        {"role": "system", "content": "You generate SQL queries. Output ONLY the SQL, no explanation."},
        {"role": "user", "content": sql_prompt},
    ]
    sql_response = call_llm(messages, temperature=0.0, max_tokens=500)

    # Clean SQL
    sql = sql_response.strip().strip("```sql").strip("```").strip()
    match = re.search(r"SELECT\s+.+", sql, re.IGNORECASE | re.DOTALL)
    if match:
        sql = match.group(0)
    sql = sql.rstrip(";").strip()

    # Validate SQL
    _validate_sql(sql, "janus_materials")

    # Execute SQL with caching
    try:
        df, from_cache = _cached_query(query_janus_materials, sql)
        cache_note = " (cached)" if from_cache else ""

        # Auto-retry with relaxed constraints if empty
        if len(df) == 0:
            relaxed_sql = _relax_sql(sql)
            if relaxed_sql != sql:
                df, _ = _cached_query(query_janus_materials, relaxed_sql)
                if len(df) > 0:
                    retry_note = f"\n(Originally 0 results, auto-relaxed constraints to find {len(df)} materials)"
                else:
                    retry_note = "\n(No materials found even with relaxed constraints)"
            else:
                retry_note = ""

            if len(df) == 0:
                return f"No Janus materials matched. Tried relaxed constraints too. Consider: wider bandgap range, higher e_above_hull threshold, or query oqmd for general semiconductors."

            result = f"Found {len(df)} Janus materials{retry_note}{cache_note}:\n\n"
            result += df_to_markdown(df)
            return result

        # Auto-check band alignment
        df = auto_band_check(df)

        result = f"Found {len(df)} Janus materials{cache_note}:\n\n"
        result += df_to_markdown(df)
        if "water_splitting_ok" in df.columns:
            yes_count = (df["water_splitting_ok"] == "Yes").sum()
            partial_count = (df["water_splitting_ok"] == "Partial").sum()
            if yes_count + partial_count > 0:
                result += f"\n\nWater splitting assessment (auto): {yes_count} suitable, {partial_count} partial."
        return result
    except Exception as e:
        return f"SQL execution failed: {str(e)}\nSQL was: {sql}"



def _execute_oqmd(question):
    """Execute a query against the OQMD database."""
    schema = get_table_schema("oqmd_materials")
    sample = get_sample_data("oqmd_materials", limit=5)
    stats = get_oqmd_stats()

    sql_prompt = f"""Convert this question to SQLite SELECT against `oqmd_materials`.

## Schema
{schema}

## Sample
{sample}

## Stats
{stats}

## Rules
- Use band_gap for bandgap queries
- Use delta_e for formation energy (more negative = more stable)
- Use stability for hull distance (0 = on convex hull)
- Use spacegroup for crystal symmetry
- Only SELECT statements allowed
- Limit to 20 results max

## Question
{question}

## SQL (ONLY the SQL):"""

    messages = [
        {"role": "system", "content": "Output ONLY the SQL query."},
        {"role": "user", "content": sql_prompt},
    ]
    sql_response = call_llm(messages, temperature=0.0, max_tokens=300)
    sql = sql_response.strip().strip("```sql").strip("```").strip()
    match = re.search(r"SELECT\s+.+", sql, re.IGNORECASE | re.DOTALL)
    if match:
        sql = match.group(0)
    sql = sql.rstrip(";").strip()

    try:
        df = query_oqmd(sql)
        if len(df) == 0:
            return "No OQMD materials matched the query."
        result = f"Found {len(df)} materials from OQMD:\n\n"
        result += df_to_markdown(df)
        return result
    except Exception as e:
        return f"OQMD query failed: {str(e)}"


def _execute_app_match(question):
    """Match application requirements."""
    try:
        req_path = config["app_requirements_path"]
        df = pd.read_excel(req_path, sheet_name="AppRequirements")
        req_text = df_to_markdown(df)
    except Exception:
        req_text = "Application requirements table not available."

    prompt = f"""You are an expert in matching semiconductor properties to applications.

## Application Requirements Database
{req_text}

## User Question
{question}

## Answer
Identify which application(s) match, extract the key property requirements (bandgap range, band edge positions, other conditions), and suggest search strategies."""

    messages = [{"role": "user", "content": prompt}]
    return call_llm(messages, temperature=0.0, max_tokens=1000)


def _execute_synthesis(question):
    """Search synthesis literature."""
    store = SimpleLiteratureStore()
    papers = store.search(question, n_results=8)

    if not papers:
        return "No synthesis literature found for this query."

    lit_text = ""
    for i, p in enumerate(papers):
        lit_text += (
            f"[{i+1}] {p['metadata']['title']} ({p['metadata']['year']})\n"
            f"    Synthesis: {p['metadata'].get('synthesis_method', 'Not reported')}\n"
            f"    Materials: {p['metadata']['materials_studied']}\n"
            f"    Relevance: {p['relevance']:.2f}\n\n"
        )

    prompt = f"""You are a 2D materials synthesis expert. Answer based on the literature.

## Literature Results
{lit_text}

## Question
{question}

## Answer
Summarize synthesis methods, key parameters, and feasibility. Cite papers."""

    messages = [{"role": "user", "content": prompt}]
    return call_llm(messages, temperature=0.0, max_tokens=1000)


def _execute_literature(question):
    """General literature search."""
    store = SimpleLiteratureStore()
    papers = store.search(question, n_results=8)

    if not papers:
        return "No relevant literature found."

    lit_text = ""
    for i, p in enumerate(papers):
        lit_text += (
            f"[{i+1}] {p['metadata']['title']}\n"
            f"    Authors: {p['metadata']['authors']} | {p['metadata']['journal']} ({p['metadata']['year']})\n"
            f"    Keywords: {p['metadata']['keywords']}\n"
            f"    Relevance: {p['relevance']:.2f}\n"
            f"    Abstract: {p['document'][:400]}...\n\n"
        )

    prompt = f"""You are a Janus 2D semiconductor research expert. Answer based on the literature.

## Literature
{lit_text}

## Question
{question}

## Answer
Synthesize findings from the literature. Be specific with references."""

    messages = [{"role": "user", "content": prompt}]
    return call_llm(messages, temperature=0.0, max_tokens=1000)


# -- Main Agent --

class SimpleJanusAgent:
    """Self-contained ReAct agent for Janus 2D semiconductor discovery.

    Uses proper multi-turn conversation with role-based message history.
    Each turn: LLM generates Thought+Action  system executes tool  Observation fed back.

    No dependency on LangChain. Uses raw API calls + SQLite + pandas.
    """

    def __init__(self, model=None, temperature=None, verbose=True, max_steps=10):
        self.model = model or config["model"]
        self.temperature = temperature if temperature is not None else config["temperature"]
        self.verbose = verbose
        self.max_steps = max_steps
        self.session_history = []  # Multi-turn conversation memory
        self._tool_call_count = 0  # Track tool calls for anti-hallucination

        # Ensure databases exist
        self._ensure_setup()

    def _ensure_setup(self):
        """Ensure databases and tables exist."""
        db_path = config["janus_db_path"]
        if not os.path.exists(db_path):
            os.makedirs(os.path.dirname(db_path), exist_ok=True)
            create_database(db_path)

        req_path = config["app_requirements_path"]
        if not os.path.exists(req_path):
            os.makedirs(os.path.dirname(req_path), exist_ok=True)
            create_app_requirements_table(req_path)

    def run(self, query):
        """Run the ReAct agent with anti-hallucination, auto-retry, caching, session memory."""
        janus_schema = get_table_schema("janus_materials")
        system_prompt = SYSTEM_PROMPT.format(janus_schema=janus_schema)

        # -- Build message history with session context --
        messages = [{"role": "system", "content": system_prompt}]

        # Include previous conversation context if available (session memory)
        if self.session_history:
            for prev_q, prev_a in self.session_history[-3:]:  # Last 3 exchanges
                messages.append({"role": "user", "content": prev_q})
                messages.append({"role": "assistant", "content": f"Previous answer: {prev_a[:500]}"})

        messages.append({
            "role": "user",
            "content": (
                f"Question: {query}\n\n"
                "IMPORTANT: You MUST use tools to retrieve data before answering. "
                "Do NOT give Final Answer without first calling at least one tool.\n\n"
                "Begin with: Thought: [reasoning]\nAction: [tool]\nAction Input: [query]"
            )
        })

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"JanusAgent v0.3.0 | Model: {self.model}")
            print(f"Query: {query}")
            if self.session_history:
                print(f"Session memory: {len(self.session_history)} previous exchanges")
            print(f"{'='*60}")

        reasoning_trace = []
        self._tool_call_count = 0
        forced_retry_count = 0

        for step in range(1, self.max_steps + 1):
            response = call_llm(messages, model=self.model, temperature=self.temperature, max_tokens=2000)

            if response.startswith("ERROR:"):
                if self.verbose:
                    print(f"[ERROR] {response}")
                return f"Agent error: {response}"

            messages.append({"role": "assistant", "content": response})

            if self.verbose:
                thought_match = re.search(r"Thought:\s*(.+?)(?=\n(?:Action|Final|$))", response, re.DOTALL)
                if thought_match:
                    print(f"\nStep {step}: {thought_match.group(1).strip()[:200]}")

            reasoning_trace.append(response)

            # -- ANTI-HALLUCINATION CHECK --
            final_match = re.search(r"Final Answer:\s*(.+)", response, re.DOTALL | re.IGNORECASE)
            action_match = re.search(r"Action:\s*(\S+)", response, re.IGNORECASE)

            if final_match and self._tool_call_count == 0 and forced_retry_count < 2:
                # LLM skipped tools! Force it to query first
                forced_retry_count += 1
                if self.verbose:
                    print(f"  [ANTI-HALLUCINATION: No tools called yet, forcing retry {forced_retry_count}/2]")
                messages.append({
                    "role": "user",
                    "content": (
                        "You gave a Final Answer without using any tools! This is not acceptable. "
                        "Your training data may be outdated or inaccurate. "
                        "You MUST call at least one tool (janus_db, oqmd, etc.) to retrieve "
                        "actual data from the database before answering. Start over:\n"
                        "Thought: I need to query the database first.\nAction: [choose a tool]\nAction Input: [your query]"
                    )
                })
                continue

            if final_match and (self._tool_call_count > 0 or forced_retry_count >= 2):
                final_answer = final_match.group(1).strip()
                # Store in session history
                self.session_history.append((query, final_answer))
                if self.verbose:
                    print(f"\nFinal Answer:\n{final_answer[:500]}...")
                return final_answer

            # -- Check for Action --
            action_input_match = re.search(
                r"Action Input:\s*(.+?)(?=\n(?:Thought|Action|Final|Observation|$)|\Z)",
                response, re.DOTALL | re.IGNORECASE,
            )

            if action_match and action_input_match:
                tool_name = action_match.group(1).strip()
                tool_input = action_input_match.group(1).strip()

                if self.verbose:
                    print(f"  Action: {tool_name} | Input: {tool_input[:120]}...")

                # Execute tool
                observation = build_tool_response(tool_name, tool_input)
                self._tool_call_count += 1

                if self.verbose:
                    obs_preview = observation[:250] + "..." if len(observation) > 250 else observation
                    print(f"  Result: {obs_preview}")

                messages.append({
                    "role": "user",
                    "content": (
                        f"Observation: {observation}\n\n"
                        f"Analyze this result. You have called {self._tool_call_count} tool(s). "
                        "Do you need more data (call another tool), or can you now give the Final Answer?"
                    )
                })
            else:
                if self.verbose:
                    print(f"  [No action detected, prompting...]")
                messages.append({
                    "role": "user",
                    "content": (
                        "You did not provide an Action. You MUST call a tool. "
                        "Format: Action: tool_name\\nAction Input: your query"
                    )
                })

        # Force final synthesis
        messages.append({
            "role": "user",
            "content": f"Maximum steps ({self.max_steps}) reached. Based on all data, provide Final Answer now."
        })
        final_response = call_llm(messages, model=self.model, temperature=self.temperature, max_tokens=2000)
        return final_response


class ReasoningJanusAgent(SimpleJanusAgent):
    """Enhanced JanusAgent with deep multi-step reasoning.

    Uses a two-phase approach:
    Phase 1: Plan — decompose the question, identify needed data
    Phase 2: Execute — query tools, synthesize, cross-validate
    Phase 3: Self-check — verify the answer against requirements
    """

    def run(self, query):
        """Run with explicit planning and self-verification."""
        janus_schema = get_table_schema("janus_materials")

        plan_prompt = f"""You are a computational materials scientist. Before answering, plan your approach.

## Available Tools
- janus_db: Query Janus 2D materials (properties: bandgap, CBM, VBM, dipole, effective mass, stability...)
- search_2d: Query general 2D materials for comparison
- oqmd: Query the OQMD database (700k+ DFT materials) for broad semiconductor screening
- app_match: Match materials to application requirements
- synthesis: Search synthesis methods in literature
- literature: General literature search

## Database Schema
{janus_schema}

## User Question
{query}

## Task
Decompose this question into a step-by-step research plan.
For each step, specify:
1. What information you need
2. Which tool will provide it
3. What you will do with the result

Output format:
PLAN:
Step 1: [what to do]  Tool: [tool_name]  Query: [specific input]
Step 2: ...
...
FINAL SYNTHESIS: [how you will combine results]"""

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"[JanusAgent] JanusAgent v0.2.0 (Reasoning Mode) | Model: {self.model}")
            print(f" Query: {query}")
            print(f"{'='*60}")
            print(f"\n[Plan] PHASE 1: Planning...")

        # Phase 1: Plan
        plan_response = call_llm(
            [{"role": "system", "content": "You are a careful scientific planner. Output a structured plan."},
             {"role": "user", "content": plan_prompt}],
            model=self.model, temperature=0.0, max_tokens=1500,
        )

        if self.verbose:
            print(plan_response)
            print(f"\n{'-'*40}")
            print(f" PHASE 2: Execution & Reasoning...")

        # Phase 2: Execute the plan with proper multi-turn reasoning
        execute_prompt = f"""You are a computational materials scientist. Execute the following research plan.

## Research Plan
{plan_response}

## Database Schema
{janus_schema}

## Rules
- Follow the plan steps in order
- After each tool call, analyze the result before moving to the next step
- If a tool returns no results, adjust your query and retry
- When all data is gathered, cross-validate findings
- Provide a comprehensive Final Answer with specific values

## Format
Thought: [analyze current step and tool result]
Action: tool_name
Action Input: detailed query

... (repeat for each step)

Thought: I have all the data. Let me synthesize.
Final Answer: [comprehensive answer with data, comparison, and recommendations]"""

        messages = [
            {"role": "system", "content": execute_prompt},
            {"role": "user", "content": f"Question: {query}\n\nBegin executing the plan. Start with Step 1."},
        ]

        reasoning_trace = []

        for step in range(1, self.max_steps + 1):
            response = call_llm(messages, model=self.model, temperature=self.temperature, max_tokens=2000)

            if response.startswith("ERROR:"):
                return f"Agent error: {response}"

            messages.append({"role": "assistant", "content": response})

            # Display reasoning
            if self.verbose:
                thought_match = re.search(r"Thought:\s*(.+?)(?=\n(?:Action|Final|$))", response, re.DOTALL)
                if thought_match:
                    print(f"\n Step {step}: {thought_match.group(1).strip()[:200]}")

            reasoning_trace.append(response)

            # Check for Final Answer
            final_match = re.search(r"Final Answer:\s*(.+)", response, re.DOTALL | re.IGNORECASE)
            if final_match:
                final_answer = final_match.group(1).strip()

                # Phase 3: Self-verification
                if self.verbose:
                    print(f"\n PHASE 3: Self-Verification...")

                verify_prompt = f"""Review this answer critically. Check for:
1. Are all numerical values consistent with the data?
2. Are the conclusions supported by the evidence?
3. Is anything missing or contradictory?
4. Are synthesis feasibility assessments accurate?

## User Question
{query}

## Proposed Answer
{final_answer}

## Critique
Point out any issues, then provide the CORRECTED Final Answer if needed, or confirm the answer is correct.

Final Answer:"""

                verify_response = call_llm(
                    [{"role": "system", "content": "You are a critical scientific reviewer."},
                     {"role": "user", "content": verify_prompt}],
                    model=self.model, temperature=0.0, max_tokens=1000,
                )

                if self.verbose:
                    print(f"\n Verified Final Answer:\n{verify_response}")

                return verify_response

            # Check for Action
            action_match = re.search(r"Action:\s*(\S+)", response, re.IGNORECASE)
            action_input_match = re.search(
                r"Action Input:\s*(.+?)(?=\n(?:Thought|Action|Final|Observation|$)|\Z)",
                response, re.DOTALL | re.IGNORECASE,
            )

            if action_match and action_input_match:
                tool_name = action_match.group(1).strip()
                tool_input = action_input_match.group(1).strip()

                if self.verbose:
                    print(f" Step {step} Action: {tool_name}")
                    print(f"   Input: {tool_input[:150]}...")

                observation = build_tool_response(tool_name, tool_input)

                if self.verbose:
                    obs_preview = observation[:250] + "..." if len(observation) > 250 else observation
                    print(f"   Result: {obs_preview}")

                messages.append({
                    "role": "user",
                    "content": f"Observation: {observation}\n\nAnalyze this result. Does it answer part of the question? Proceed to the next step in the plan, or give Final Answer if all steps are complete."
                })
            else:
                messages.append({
                    "role": "user",
                    "content": "Continue executing the plan. Choose a tool (Action) or provide your Final Answer."
                })

        # Force final answer on max steps
        messages.append({
            "role": "user",
            "content": f"You've reached the maximum steps ({self.max_steps}). Based on all data gathered above, provide your Final Answer now."
        })
        return call_llm(messages, model=self.model, temperature=self.temperature, max_tokens=2000)


# -- Convenience functions --

def create_agent(model=None, temperature=None, verbose=True, reasoning=False):
    """Create a JanusAgent instance.

    Args:
        model: Model name (default: deepseek-chat). Use 'deepseek-reasoner' for deep CoT.
        temperature: Generation temperature
        verbose: Print agent reasoning steps
        reasoning: Use ReasoningJanusAgent (plan  execute  verify) instead of basic ReAct

    Returns:
        SimpleJanusAgent or ReasoningJanusAgent instance
    """
    if reasoning or "reasoner" in (model or ""):
        return ReasoningJanusAgent(
            model=model or config["model"],
            temperature=temperature,
            verbose=verbose,
        )
    return SimpleJanusAgent(
        model=model,
        temperature=temperature,
        verbose=verbose,
    )
