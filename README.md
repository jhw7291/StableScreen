# 🔬 StableScreen

**Stability-Gated LLM Assistant for Semiconductor Materials Screening**

A self-contained AI agent that screens semiconductor materials from the OQMD database (Open Quantum Materials Database) using thermodynamic stability as the primary filter, with LLM-driven chemical reasoning. No LangChain dependency — pure HTTP API calls + SQLite + pandas.

> **No GPU required** — all properties are pre-computed DFT data. The agent performs database lookups and leverages LLM reasoning for chemical interpretation.

## Architecture

```
User Query (natural language)
       │
       ▼
┌──────────────────────────────────────────────────┐
│         StableScreen Agent (ReAct Loop)           │
│  LLM: DeepSeek / OpenAI-compatible API           │
│  Reasoning: Thought → Action → Observation        │
│  No LangChain — raw HTTP requests                 │
└──────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────┐
│                  6 Tools                          │
│                                                   │
│  janus_db    — Query Janus 2D materials          │
│  search_2d   — Query general 2D materials         │
│  oqmd        — Query OQMD (5000+ semiconductors)  │
│  app_match   — Match materials to applications    │
│  synthesis   — Synthesis methods (RAG)            │
│  literature  — Research papers (keyword search)   │
└──────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────┐
│            Data Layer (zero compute)              │
│  SQLite DB (25 Janus materials, DFT precomputed)  │
│  OQMD materials (5000+ entries via import_oqmd.py)│
│  App Requirements Knowledge Table (8 applications)│
│  Literature Store (20 papers, keyword search)     │
└──────────────────────────────────────────────────┘
```

## Quick Start

### 1. Install Dependencies

```bash
pip install pandas openpyxl
```

### 2. Set API Key

```bash
# DeepSeek (recommended)
export DEEPSEEK_API_KEY="your-api-key"

# Or OpenAI
export OPENAI_API_KEY="your-api-key"
```

### 3. Import OQMD Data (optional but recommended)

```bash
# Download 5000 stable semiconductors from OQMD
python import_oqmd.py

# Or download all (~15k)
python import_oqmd.py --all
```

### 4. Run Your First Query

```bash
# CLI
python -m janus_agent.main "Find the most stable ternary semiconductors"

# Or programmatically
python -c "
from janus_agent.core import create_agent
agent = create_agent(model='deepseek-chat')
result = agent.run('Which Janus materials have the highest piezoelectric response?')
print(result)
"
```

## Python API

```python
from janus_agent.core import SimpleJanusAgent, create_agent

# Basic agent
agent = create_agent(model="deepseek-chat", temperature=0.0, verbose=True)
result = agent.run("Find Janus 2D materials for photocatalytic water splitting")

# Reasoning agent (Plan → Execute → Verify)
agent = create_agent(model="deepseek-chat", reasoning=True)
result = agent.run("Compare MoSSe vs WSSe for valleytronics applications")
```

## Supported Tools

| Tool | What it does | Data source |
|------|-------------|------------|
| **janus_db** | Query Janus materials by bandgap, band edges, dipole, stability, magnetic state | SQLite (25 materials) |
| **oqmd** | Query OQMD: 5000+ semiconductors by bandgap, formation energy, prototype, ICSD status | SQLite (from import_oqmd.py) |
| **search_2d** | Query conventional 2D materials for comparison | SQLite |
| **app_match** | Match materials to applications (water splitting, CO₂ reduction, piezoelectric, etc.) | Excel knowledge table |
| **synthesis** | Search synthesis methods and feasibility | Literature keyword search |
| **literature** | General research background and key papers | Literature keyword search |

## Supported LLM Providers

| Provider | Model | API Base |
|----------|-------|----------|
| **DeepSeek** (default) | `deepseek-chat` | `https://api.deepseek.com` |
| DeepSeek Reasoner | `deepseek-reasoner` | Same |
| OpenAI | `gpt-4o` | `https://api.openai.com/v1` |
| Any OpenAI-compatible | Any model | Custom `--api-base` |

## Example Queries

```
# Photocatalysis
"Find Janus 2D semiconductors suitable for overall photocatalytic water splitting"

# Stability-first screening (OQMD)
"Find the most stable ternary semiconductors with bandgap 1.5-2.0 eV"

# Discovery candidates
"Find predicted-stable semiconductors NOT yet in ICSD (synthesis targets)"

# Piezoelectrics
"Which Janus materials have the highest out-of-plane dipole moment?"

# Spintronics
"What magnetic Janus materials have strong spin-orbit coupling?"

# Synthesis
"How can I synthesize Janus MoSSe? What are the reported CVD parameters?"
```

## Database Contents

### Janus Materials (25 entries)
- **Group 4**: ZrSSe, ZrSeTe, HfSSe, HfSeTe
- **Group 6**: MoSSe (synthesized), MoSTe, MoSeTe, WSSe (synthesized), WSTe, WSeTe, CrSSe, CrSeTe
- **Group 10**: PtSSe, PtSeTe, PdSSe
- **Group 13**: GaSTe, GaSeTe, InSTe
- **Janus MXenes**: Ti₂COF, Ti₂COCl, V₂COF
- **III-VI**: GaSSe, InSSe
- **V-VI**: BiSSe, SbSSe

### OQMD Materials (from import_oqmd.py)
- 5000+ stable semiconductors from the Open Quantum Materials Database
- Properties: band_gap, delta_e (formation energy), stability (hull distance), prototype, spacegroup, ICSD ID

### Applications Covered
Photocatalytic water splitting (overall/HER/OER), CO₂ photoreduction, piezoelectric energy harvesting, spintronics/valleytronics, visible-light photodetector, FET channel

## Project Structure

```
StableScreen/
├── janus_agent/
│   ├── __init__.py              # Package entry, exports create_agent
│   ├── core.py                  # Self-contained ReAct agent (no LangChain)
│   ├── config.py                # Global configuration
│   ├── main.py                  # CLI entry point
│   ├── database/
│   │   ├── __init__.py          # Query utilities (SQLite + pandas)
│   │   └── seed_data.py         # Janus materials DB + app requirements table
│   └── literature_store/
│       └── __init__.py          # Paper data + keyword search (JANUS_PAPERS)
├── import_oqmd.py               # OQMD data importer
├── tests/
│   ├── test_database.py         # Database creation + queries
│   └── test_literature.py       # Literature store tests
├── setup.py
├── requirements.txt
└── README.md
```

## Requirements

| Package | Required? | Purpose |
|---------|-----------|---------|
| `pandas` | ✅ Required | Query results as DataFrames |
| `openpyxl` | ✅ Required | Application requirements Excel |

**No LangChain, no ChromaDB, no GPU.** The agent uses raw HTTP requests for LLM calls.

## Key Innovations

1. **Stability-First Screening** — invert the traditional bandgap-first paradigm; prioritize thermodynamic stability (formation energy)
2. **PBE Bandgap Correction** — per-material-class correction factors with uncertainty intervals
3. **Anti-Hallucination** — agent is forced to call database tools before answering; tool-call counting prevents skipping
4. **Auto Band Alignment Check** — built-in redox potential verification (HER/OER) for water splitting candidates
5. **SQL Auto-Relax** — when queries return empty, constraints are automatically relaxed to find near-matches
6. **Honest Positioning** — a screening *assistant*, not an autonomous discovery engine

## License

MIT
