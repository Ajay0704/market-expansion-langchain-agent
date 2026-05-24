"""AI Market Expansion Agent V3 — Streamlit interface."""

from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

RUNTIME_SECRET_KEYS = (
    "LANGSMITH_TRACING",
    "LANGSMITH_API_KEY",
    "LANGSMITH_ENDPOINT",
    "LANGSMITH_PROJECT",
    "LANGCHAIN_TRACING_V2",
    "LANGCHAIN_API_KEY",
    "LANGCHAIN_ENDPOINT",
    "LANGCHAIN_PROJECT",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_MODEL",
    "SNOWFLAKE_ACCOUNT",
    "SNOWFLAKE_USER",
    "SNOWFLAKE_PASSWORD",
    "SNOWFLAKE_ROLE",
    "SNOWFLAKE_WAREHOUSE",
    "SNOWFLAKE_DATABASE",
    "SNOWFLAKE_SCHEMA",
)


def load_runtime_secrets() -> None:
    """Load .env and Streamlit Cloud secrets into os.environ before agent imports."""
    load_dotenv()

    try:
        for key in RUNTIME_SECRET_KEYS:
            if key in st.secrets:
                value = st.secrets[key]
                if value is not None and str(value).strip():
                    os.environ[key] = str(value).strip()
    except Exception:
        pass

    if os.getenv("LANGSMITH_API_KEY") and not os.getenv("LANGCHAIN_API_KEY"):
        os.environ["LANGCHAIN_API_KEY"] = os.environ["LANGSMITH_API_KEY"]
    if os.getenv("LANGSMITH_TRACING") and not os.getenv("LANGCHAIN_TRACING_V2"):
        os.environ["LANGCHAIN_TRACING_V2"] = os.environ["LANGSMITH_TRACING"]
    if os.getenv("LANGSMITH_PROJECT") and not os.getenv("LANGCHAIN_PROJECT"):
        os.environ["LANGCHAIN_PROJECT"] = os.environ["LANGSMITH_PROJECT"]
    if os.getenv("LANGSMITH_ENDPOINT") and not os.getenv("LANGCHAIN_ENDPOINT"):
        os.environ["LANGCHAIN_ENDPOINT"] = os.environ["LANGSMITH_ENDPOINT"]


load_runtime_secrets()


def _is_langsmith_tracing_enabled() -> bool:
    """True when LangSmith/LangChain tracing and an API key are configured."""
    tracing_enabled = (
        os.getenv("LANGSMITH_TRACING", "").lower() == "true"
        or os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true"
    ) and (
        bool(os.getenv("LANGSMITH_API_KEY", "").strip())
        or bool(os.getenv("LANGCHAIN_API_KEY", "").strip())
    )
    return tracing_enabled


def _get_langsmith_project() -> str:
    return (
        os.getenv("LANGSMITH_PROJECT")
        or os.getenv("LANGCHAIN_PROJECT")
        or "market-expansion-agent-v3"
    ).strip()


from agent import (
    ask,
    dashboard_county_summary_sql,
    dashboard_top_markets_sql,
    dashboard_zip_reference_sql,
)
from prompts import BUSINESS_CASES, EXAMPLE_QUESTIONS
from snowflake_db import ALLOWED_VIEWS, DATABASE, SCHEMA, run_query, test_connection

st.set_page_config(
    page_title="AI Market Expansion Agent V3",
    page_icon="📈",
    layout="wide",
)

if not os.getenv("ANTHROPIC_API_KEY", "").strip():
    st.error(
        "Missing ANTHROPIC_API_KEY. Add it to `.env` locally or to "
        "**Streamlit Cloud → Settings → Secrets** when deployed."
    )
    st.stop()


def _render_sidebar() -> str:
    with st.sidebar:
        st.header("Data scope")
        st.write(f"**Database:** `{DATABASE}`")
        st.write(f"**Schema:** `{SCHEMA}`")
        st.write("**Approved views:**")
        for view in ALLOWED_VIEWS:
            st.code(view, language=None)

        business_case = st.selectbox("Business case", BUSINESS_CASES, key="business_case")

        st.divider()
        st.markdown("**Agent tracking**")
        if _is_langsmith_tracing_enabled():
            st.success("LangSmith tracing: **enabled**")
        else:
            st.info("LangSmith tracing: **disabled**")
        st.caption(f"Project: `{_get_langsmith_project()}`")

        st.divider()
        if st.button("Test Snowflake connection", use_container_width=True):
            try:
                df = test_connection()
                st.success("Connected to Snowflake.")
                st.dataframe(df, use_container_width=True, hide_index=True)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Snowflake connection failed: {exc}")

        st.divider()
        st.markdown("**Example questions**")
        for example in EXAMPLE_QUESTIONS:
            if st.button(example, key=f"example_{example}", use_container_width=True):
                st.session_state["pending_question"] = example

    return business_case


def _render_chat_tab(business_case: str) -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("details"):
                _render_query_details(message["details"])

    default_prompt = st.session_state.pop("pending_question", None)

    if prompt := st.chat_input("Ask a market expansion question...") or default_prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing question and querying Snowflake..."):
                try:
                    result = ask(prompt, business_case=business_case)
                    response = result.get("answer", "No response generated.")
                    details = result
                except Exception as exc:  # noqa: BLE001
                    response = f"Sorry, something went wrong: {exc}"
                    details = None

            st.markdown(response)
            if details:
                st.caption(
                    f"Business case: **{details.get('business_case', business_case)}** · "
                    f"Intent: `{details.get('intent', 'unknown')}`"
                )
                _render_query_details(details)

            st.session_state.messages.append(
                {"role": "assistant", "content": response, "details": details}
            )


def _render_query_details(details: dict) -> None:
    with st.expander("Query details"):
        st.caption(f"Intent: `{details.get('intent', 'unknown')}`")
        st.caption(f"Business case: `{details.get('business_case', '')}`")
        if details.get("sql"):
            st.code(details["sql"], language="sql")
        data = details.get("data")
        if data is not None and not data.empty:
            st.dataframe(data, use_container_width=True, hide_index=True)


def _render_top_markets_tab(business_case: str) -> None:
    st.subheader("Top Markets")
    st.caption(f"Ranked by business-case score for **{business_case}**.")
    limit = st.slider("Number of markets", 5, 50, 20, key="top_markets_limit")
    if st.button("Load top markets", key="load_top_markets"):
        try:
            sql = dashboard_top_markets_sql(business_case, limit=limit)
            st.session_state["top_markets_df"] = run_query(sql)
            st.session_state["top_markets_sql"] = sql
        except Exception as exc:  # noqa: BLE001
            st.error(f"Query failed: {exc}")

    if "top_markets_df" in st.session_state:
        if st.session_state.get("top_markets_sql"):
            with st.expander("SQL"):
                st.code(st.session_state["top_markets_sql"], language="sql")
        st.dataframe(st.session_state["top_markets_df"], use_container_width=True, hide_index=True)


def _render_county_summary_tab(business_case: str) -> None:
    st.subheader("County Summary")
    st.caption(f"Counties ranked by average business-case score for **{business_case}**.")
    if st.button("Load county summary", key="load_county_summary"):
        try:
            sql = dashboard_county_summary_sql(business_case)
            st.session_state["county_summary_df"] = run_query(sql)
            st.session_state["county_summary_sql"] = sql
        except Exception as exc:  # noqa: BLE001
            st.error(f"Query failed: {exc}")

    if "county_summary_df" in st.session_state:
        if st.session_state.get("county_summary_sql"):
            with st.expander("SQL"):
                st.code(st.session_state["county_summary_sql"], language="sql")
        st.dataframe(st.session_state["county_summary_df"], use_container_width=True, hide_index=True)


def _render_zip_reference_tab() -> None:
    st.subheader("ZIP Reference")
    st.caption("Massachusetts ZIP, city, and county reference data.")
    county_filter = st.text_input("Filter by county or city (optional)", key="zip_filter")
    limit = st.slider("Max rows", 20, 500, 100, key="zip_limit")

    if st.button("Load ZIP reference", key="load_zip_ref"):
        try:
            sql = dashboard_zip_reference_sql(limit=limit)
            if county_filter.strip():
                safe = county_filter.strip().replace("'", "''")
                sql = f"""
SELECT *
FROM {DATABASE}.{SCHEMA}.VW_MA_ZIP_REFERENCE
WHERE city ILIKE '%{safe}%'
   OR county ILIKE '%{safe}%'
ORDER BY county, zip_code
LIMIT {limit}
""".strip()
            st.session_state["zip_ref_df"] = run_query(sql)
            st.session_state["zip_ref_sql"] = sql
        except Exception as exc:  # noqa: BLE001
            st.error(f"Query failed: {exc}")

    if "zip_ref_df" in st.session_state:
        if st.session_state.get("zip_ref_sql"):
            with st.expander("SQL"):
                st.code(st.session_state["zip_ref_sql"], language="sql")
        st.dataframe(st.session_state["zip_ref_df"], use_container_width=True, hide_index=True)


def _render_about_tab() -> None:
    st.subheader("About AI Market Expansion Agent V3")
    st.markdown(
        """
**V2** was a rule-based prototype with fixed scoring.

**V3** combines:
- **Streamlit** — external chat and dashboard UI
- **LangChain + Claude** — intent classification and executive answer generation
- **Snowflake** — controlled SQL templates against three approved views
- **Business-case weights** — dynamic scoring for five business types

### Architecture
1. Claude classifies the question into a supported intent.
2. Python selects a fixed SQL template (the LLM never writes SQL).
3. Snowflake returns data via `run_query()`.
4. Claude writes a business answer from the results only.

### Supported business cases
Premium Gym · Coffee Shop · Coworking Space · Boutique Retail · Urgent Care Clinic

### Limitations
This agent supports **market screening**, not final site selection. It does not include rent,
foot traffic, direct competitor data, or consumer transaction data.
        """
    )


st.title("AI Market Expansion Agent V3")
st.caption("LangChain + Claude + Snowflake")

business_case = _render_sidebar()

tab_chat, tab_markets, tab_counties, tab_zips, tab_about = st.tabs(
    ["Agent Chat", "Top Markets", "County Summary", "ZIP Reference", "About"]
)

with tab_chat:
    _render_chat_tab(business_case)

with tab_markets:
    _render_top_markets_tab(business_case)

with tab_counties:
    _render_county_summary_tab(business_case)

with tab_zips:
    _render_zip_reference_tab()

with tab_about:
    _render_about_tab()
