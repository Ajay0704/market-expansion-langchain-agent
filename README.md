# AI Market Expansion Agent V3

A Streamlit app that connects to Snowflake and uses **LangChain + Claude (Anthropic)** with **controlled SQL routing** to answer market expansion questions across five business cases.

## V2 vs V3

| | V2 | V3 |
|---|----|----|
| Logic | Rule-based prototype | LangChain + Claude for intent and answers |
| SQL | Fixed templates | Python-selected templates with dynamic business-case scoring |
| Business cases | Limited | Five weighted business cases |
| UI | Basic | Chat + dashboard tabs |

## Architecture

```
User question (Streamlit)
    → detect business case (Python rules)
    → classify intent (Claude + rule fallback)
    → select SQL template (Python only — LLM never writes SQL)
    → run_query() → Snowflake (3 approved views)
    → generate answer (Claude from results only)
```

## Project structure

```
market-expansion-langchain-agent/
  app.py              # Streamlit UI (chat + dashboards)
  agent.py            # Controlled routing + business-case scoring
  snowflake_db.py     # Snowflake SQLAlchemy connection
  prompts.py          # Claude prompts
  requirements.txt
  .env.example
  README.md
```

## Snowflake scope

| Setting  | Value                    |
|----------|--------------------------|
| Database | `MARKET_EXPANSION_AGENT` |
| Schema   | `AGENT`                  |

Approved views only:

1. `VW_MARKET_EXPANSION_RECOMMENDATIONS`
2. `VW_COUNTY_EXPANSION_SUMMARY`
3. `VW_MA_ZIP_REFERENCE`

## Supported business cases

| Business case | Income | Age 25–44 | Population |
|---------------|--------|-----------|------------|
| Premium Gym | 0.35 | 0.30 | 0.35 |
| Coffee Shop | 0.25 | 0.30 | 0.45 |
| Coworking Space | 0.30 | 0.45 | 0.25 |
| Boutique Retail | 0.45 | 0.20 | 0.35 |
| Urgent Care Clinic | 0.20 | 0.10 | 0.70 |

`BUSINESS_CASE_SCORE = income_weight × INCOME_SCORE + age_weight × AGE_25_TO_44_SCORE + population_weight × POPULATION_SCORE`

## Supported intents

- `executive_summary` — statewide overview for a business case
- `county_prioritization` — rank counties to prioritize
- `top_markets` — best census block groups
- `county_explanation` — why a county fits a business case
- `county_comparison` — compare two or more counties
- `zip_lookup` — ZIP / city / county reference

## Example questions

1. Which counties have the highest expansion potential?
2. What are the top 5 market expansion recommendations?
3. Give me an executive summary for Premium Gym expansion.
4. Compare Suffolk County and Middlesex County.
5. Show ZIP codes in Suffolk County.
6. For a Coffee Shop, which county should we prioritize?
7. Which market is best for urgent care?
8. Why is Middlesex County good for coworking?
9. Compare Norfolk County and Worcester County for boutique retail.

## Setup

1. Create a virtual environment

   ```bash
   cd market-expansion-langchain-agent
   python -m venv .venv
   source .venv/bin/activate
   ```

2. Install requirements

   ```bash
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and fill credentials

   ```bash
   cp .env.example .env
   ```

4. Run the app

   ```bash
   streamlit run app.py
   ```

## Environment variables

| Variable | Description |
|----------|-------------|
| `ANTHROPIC_API_KEY` | Anthropic API key (required) |
| `ANTHROPIC_MODEL` | Claude model (default: `claude-3-5-haiku-20241022`) |
| `SNOWFLAKE_ACCOUNT` | Snowflake account identifier |
| `SNOWFLAKE_USER` | Snowflake username |
| `SNOWFLAKE_PASSWORD` | Snowflake password |
| `SNOWFLAKE_ROLE` | Snowflake role |
| `SNOWFLAKE_WAREHOUSE` | Virtual warehouse |
| `SNOWFLAKE_DATABASE` | Default: `MARKET_EXPANSION_AGENT` |
| `SNOWFLAKE_SCHEMA` | Default: `AGENT` |
| `LANGSMITH_TRACING` | Set to `true` to enable LangSmith tracing |
| `LANGSMITH_API_KEY` | LangSmith API key for trace export |
| `LANGSMITH_PROJECT` | LangSmith project name (default: `market-expansion-agent-v3`) |

If `claude-3-5-haiku-20241022` returns a not-found error, set a model your account supports, e.g. `claude-haiku-4-5-20251001`.

## Agent Tracking with LangSmith

LangSmith records each agent run so you can debug intent classification, SQL routing, and Claude answer generation.

### Create a LangSmith API key

1. Sign in at [smith.langchain.com](https://smith.langchain.com).
2. Open **Settings → API Keys**.
3. Create a key and copy it into `.env` as `LANGSMITH_API_KEY`.

### Environment variables

Add to `.env`:

```bash
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=market-expansion-agent-v3
```

Restart Streamlit after changing these values. The sidebar shows whether tracing is **enabled** or **disabled** and the active project name.

### View traces

1. Run the app and ask a question in **Agent Chat**.
2. Open [smith.langchain.com](https://smith.langchain.com) → **Projects** → `market-expansion-agent-v3`.
3. Select the latest trace for your question.

### What each trace shows

| Trace step | Description |
|------------|-------------|
| `market-expansion-agent-ask` | Top-level run: full question → answer flow |
| `classify-intent` | Claude (or rule fallback) intent classification |
| `get-sql-for-intent` | Python SQL template selection (LLM does not write SQL) |
| `generate-answer` | Claude executive summary from Snowflake results |
| LangChain LLM spans | Underlying Claude API calls for classification and answers |

Trace metadata includes:

- **business_case** — detected or selected business type (e.g. Coffee Shop)
- **intent** — routed intent (e.g. `county_prioritization`)
- **approved_views_used** — Snowflake views queried
- **sql_template_used** — template name matching the intent

## Limitations

This agent is a **market screening assistant**, not a final site-selection tool. It does not include:

- Rent or lease costs
- Foot traffic
- Direct competitor presence
- Consumer transaction data

Answers are based only on Snowflake query results from the three approved views.

## Security

- Credentials load from `.env` via `python-dotenv` only.
- No API keys or passwords in source code.
- The LLM does not generate arbitrary SQL.

## Troubleshooting

- **Missing `ANTHROPIC_API_KEY`** — add to `.env` and restart Streamlit.
- **Snowflake errors** — verify warehouse, role, and view access.
- **Unsupported intent for valid questions** — business case phrases (e.g. “Coffee Shop”) are supported; restart the app after code updates.
- **Empty results** — refine county, ZIP, or business case filters.
