"""AI Market Expansion Agent — Streamlit interface (ChatGPT dark mode)."""

from __future__ import annotations

import os
from typing import Any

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

NAV_CHAT = "Chat"
NAV_TOP_MARKETS = "Top Markets"
NAV_COUNTY_SUMMARY = "County Summary"
NAV_ZIP_REFERENCE = "ZIP Reference"
NAV_ABOUT = "About"
NAV_OPTIONS = [NAV_CHAT, NAV_TOP_MARKETS, NAV_COUNTY_SUMMARY, NAV_ZIP_REFERENCE, NAV_ABOUT]


def load_runtime_secrets() -> None:
    """Load local .env before Streamlit page config (no heavy imports)."""
    load_dotenv()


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


def _load_streamlit_secrets() -> None:
    """Load Streamlit Cloud secrets after page config."""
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


@st.cache_resource
def _get_agent_bundle() -> dict[str, Any]:
    """Lazy-load heavy LangChain/Claude modules once per server process."""
    from agent import (
        ask,
        dashboard_county_summary_sql,
        dashboard_top_markets_sql,
        dashboard_zip_reference_sql,
    )

    return {
        "ask": ask,
        "dashboard_county_summary_sql": dashboard_county_summary_sql,
        "dashboard_top_markets_sql": dashboard_top_markets_sql,
        "dashboard_zip_reference_sql": dashboard_zip_reference_sql,
    }


@st.cache_resource
def _get_snowflake_bundle() -> dict[str, Any]:
    """Lazy-load Snowflake helpers once per server process."""
    from snowflake_db import DATABASE, SCHEMA, run_query, test_connection

    return {
        "DATABASE": DATABASE,
        "SCHEMA": SCHEMA,
        "run_query": run_query,
        "test_connection": test_connection,
    }


from prompts import BUSINESS_CASES, EXAMPLE_QUESTIONS

st.set_page_config(
    page_title="AI Market Expansion Agent",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

_load_streamlit_secrets()

_DARK_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 56rem;
    }
    .chat-header {
        text-align: center;
        margin-bottom: 1.75rem;
        padding: 0 0.5rem;
    }
    .chat-header h1 {
        font-size: 1.75rem;
        font-weight: 600;
        color: #F5F5F5;
        margin-bottom: 0.4rem;
    }
    .chat-subtitle {
        color: #8e8ea0;
        font-size: 0.95rem;
        margin: 0;
        line-height: 1.5;
    }
    .chat-empty-hint {
        color: #8e8ea0;
        font-size: 0.9rem;
        text-align: center;
        padding: 2.5rem 1.25rem;
        border: 1px solid #2d2d2d;
        border-radius: 12px;
        background: #1A1D23;
        margin-bottom: 1.25rem;
    }
    .business-case-row {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.5rem;
        padding: 0.35rem 0;
    }
    .business-case-label {
        color: #8e8ea0;
        font-size: 0.85rem;
        white-space: nowrap;
    }
    .page-heading {
        font-size: 1.35rem;
        font-weight: 600;
        color: #F5F5F5;
        margin-bottom: 0.25rem;
    }
    .page-caption {
        color: #8e8ea0;
        font-size: 0.9rem;
        margin-bottom: 1.25rem;
    }
    div[data-testid="stSidebar"] {
        background-color: #171717;
        border-right: 1px solid #2d2d2d;
    }
    div[data-testid="stSidebar"] .stMarkdown,
    div[data-testid="stSidebar"] label {
        color: #ececec;
    }
    div[data-testid="stChatMessage"] {
        background-color: transparent;
    }
    div[data-testid="stChatMessageContent"] {
        border-radius: 12px;
    }
    div[data-testid="stChatInput"] {
        border-color: #2d2d2d;
    }
    div[data-testid="stChatInput"] textarea {
        background-color: #1A1D23;
        color: #F5F5F5;
        border-radius: 12px;
    }
    .stExpander {
        border: 1px solid #2d2d2d;
        border-radius: 10px;
        background-color: #1A1D23;
    }
</style>
"""


def _inject_styles() -> None:
    st.markdown(_DARK_CSS, unsafe_allow_html=True)


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "selected_business_case" not in st.session_state:
        st.session_state.selected_business_case = BUSINESS_CASES[0]
    if "nav_page" not in st.session_state:
        st.session_state.nav_page = NAV_CHAT


def _metadata_from_result(result: dict[str, Any] | None) -> dict[str, Any] | None:
    if not result:
        return None
    return {
        "business_case": result.get("business_case"),
        "intent": result.get("intent"),
        "sql": result.get("sql"),
        "data": result.get("data"),
    }


def _render_query_details(metadata: dict[str, Any]) -> None:
    with st.expander("View query details"):
        if metadata.get("sql"):
            st.code(metadata["sql"], language="sql")
        data = metadata.get("data")
        if data is not None and not data.empty:
            st.dataframe(data, use_container_width=True, hide_index=True)


def _render_message(message: dict[str, Any]) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        metadata = message.get("metadata")
        if message["role"] == "assistant" and metadata:
            business_case = metadata.get("business_case", "")
            intent = metadata.get("intent", "unknown")
            st.caption(f"Business case: {business_case} · Intent: `{intent}`")
            if metadata.get("sql") or (
                metadata.get("data") is not None
                and not getattr(metadata["data"], "empty", True)
            ):
                _render_query_details(metadata)


def _process_user_question(prompt: str, business_case: str) -> None:
    """Run one chat turn and append user + assistant messages."""
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.spinner("Thinking..."):
        try:
            ask_fn = _get_agent_bundle()["ask"]
            result = ask_fn(prompt, business_case=business_case)
            response = result.get("answer", "No response generated.")
            metadata = _metadata_from_result(result)
        except Exception as exc:  # noqa: BLE001
            response = f"Sorry, something went wrong: {exc}"
            metadata = None

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response,
            "metadata": metadata,
        }
    )


def _render_business_case_selector(key_suffix: str = "chat") -> str:
    """ChatGPT-style model selector row above the chat input."""
    col_label, col_select = st.columns([1.2, 3.8])
    with col_label:
        st.markdown(
            '<p class="business-case-label">Business case</p>',
            unsafe_allow_html=True,
        )
    with col_select:
        selected = st.selectbox(
            "Business case",
            BUSINESS_CASES,
            index=BUSINESS_CASES.index(st.session_state.selected_business_case)
            if st.session_state.selected_business_case in BUSINESS_CASES
            else 0,
            label_visibility="collapsed",
            key=f"business_case_select_{key_suffix}",
        )
    st.session_state.selected_business_case = selected
    return selected


def _render_sidebar() -> str:
    with st.sidebar:
        st.markdown("### Navigation")
        nav = st.radio(
            "Go to",
            NAV_OPTIONS,
            index=NAV_OPTIONS.index(st.session_state.nav_page)
            if st.session_state.nav_page in NAV_OPTIONS
            else 0,
            label_visibility="collapsed",
            key="nav_radio",
        )
        st.session_state.nav_page = nav

        st.divider()

        st.markdown("**Agent tracking**")
        if _is_langsmith_tracing_enabled():
            st.success("LangSmith tracing: **enabled**")
        else:
            st.caption("LangSmith tracing: **disabled**")
        st.caption(f"Project: `{_get_langsmith_project()}`")

        st.divider()

        if st.button("Test Snowflake connection", use_container_width=True):
            try:
                df = _get_snowflake_bundle()["test_connection"]()
                st.success("Connected to Snowflake.")
                st.dataframe(df, use_container_width=True, hide_index=True)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Snowflake connection failed: {exc}")

        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.divider()
        st.caption("Example questions")
        for example in EXAMPLE_QUESTIONS:
            if st.button(example, key=f"example_{example}", use_container_width=True):
                st.session_state.pending_question = example
                st.session_state.nav_page = NAV_CHAT
                st.rerun()

    return nav


def _render_chat_header() -> None:
    st.markdown(
        """
        <div class="chat-header">
            <h1>AI Market Expansion Agent</h1>
            <p class="chat-subtitle">
                Ask market expansion questions and get Snowflake-backed recommendations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_chat_page() -> None:
    _render_chat_header()

    if not st.session_state.messages:
        st.markdown(
            """
            <div class="chat-empty-hint">
                Ask about county prioritization, top markets, executive summaries,
                county comparisons, or ZIP lookups for Massachusetts expansion.
            </div>
            """,
            unsafe_allow_html=True,
        )

    for message in st.session_state.messages:
        _render_message(message)

    business_case = _render_business_case_selector(key_suffix="main")

    pending = st.session_state.pop("pending_question", None)
    user_prompt = st.chat_input("Ask a market expansion question...")
    prompt = user_prompt or pending

    if prompt:
        _process_user_question(prompt.strip(), business_case)
        st.rerun()


def _dashboard_business_case_selector() -> str:
    """Business case control for data exploration pages."""
    return st.selectbox(
        "Business case",
        BUSINESS_CASES,
        index=BUSINESS_CASES.index(st.session_state.selected_business_case)
        if st.session_state.selected_business_case in BUSINESS_CASES
        else 0,
        key="business_case_dashboard",
    )


def _render_top_markets_page() -> None:
    st.markdown('<p class="page-heading">Top Markets</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-caption">Ranked markets by business-case expansion score.</p>',
        unsafe_allow_html=True,
    )
    business_case = _dashboard_business_case_selector()
    limit = st.slider("Number of markets", 5, 50, 20, key="top_markets_limit")

    if st.button("Load top markets", key="load_top_markets", type="primary"):
        try:
            agent = _get_agent_bundle()
            snowflake = _get_snowflake_bundle()
            sql = agent["dashboard_top_markets_sql"](business_case, limit=limit)
            st.session_state["top_markets_df"] = snowflake["run_query"](sql)
            st.session_state["top_markets_sql"] = sql
        except Exception as exc:  # noqa: BLE001
            st.error(f"Query failed: {exc}")

    if "top_markets_df" in st.session_state:
        if st.session_state.get("top_markets_sql"):
            with st.expander("View query details"):
                st.code(st.session_state["top_markets_sql"], language="sql")
        st.dataframe(st.session_state["top_markets_df"], use_container_width=True, hide_index=True)


def _render_county_summary_page() -> None:
    st.markdown('<p class="page-heading">County Summary</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-caption">Counties ranked by average business-case score.</p>',
        unsafe_allow_html=True,
    )
    business_case = _dashboard_business_case_selector()

    if st.button("Load county summary", key="load_county_summary", type="primary"):
        try:
            agent = _get_agent_bundle()
            snowflake = _get_snowflake_bundle()
            sql = agent["dashboard_county_summary_sql"](business_case)
            st.session_state["county_summary_df"] = snowflake["run_query"](sql)
            st.session_state["county_summary_sql"] = sql
        except Exception as exc:  # noqa: BLE001
            st.error(f"Query failed: {exc}")

    if "county_summary_df" in st.session_state:
        if st.session_state.get("county_summary_sql"):
            with st.expander("View query details"):
                st.code(st.session_state["county_summary_sql"], language="sql")
        st.dataframe(st.session_state["county_summary_df"], use_container_width=True, hide_index=True)


def _render_zip_reference_page() -> None:
    st.markdown('<p class="page-heading">ZIP Reference</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-caption">Massachusetts ZIP, city, and county reference data.</p>',
        unsafe_allow_html=True,
    )
    county_filter = st.text_input("Filter by county or city (optional)", key="zip_filter")
    limit = st.slider("Max rows", 20, 500, 100, key="zip_limit")

    if st.button("Load ZIP reference", key="load_zip_ref", type="primary"):
        try:
            agent = _get_agent_bundle()
            snowflake = _get_snowflake_bundle()
            sql = agent["dashboard_zip_reference_sql"](limit=limit)
            if county_filter.strip():
                safe = county_filter.strip().replace("'", "''")
                sql = f"""
SELECT *
FROM {snowflake["DATABASE"]}.{snowflake["SCHEMA"]}.VW_MA_ZIP_REFERENCE
WHERE city ILIKE '%{safe}%'
   OR county ILIKE '%{safe}%'
ORDER BY county, zip_code
LIMIT {limit}
""".strip()
            st.session_state["zip_ref_df"] = snowflake["run_query"](sql)
            st.session_state["zip_ref_sql"] = sql
        except Exception as exc:  # noqa: BLE001
            st.error(f"Query failed: {exc}")

    if "zip_ref_df" in st.session_state:
        if st.session_state.get("zip_ref_sql"):
            with st.expander("View query details"):
                st.code(st.session_state["zip_ref_sql"], language="sql")
        st.dataframe(st.session_state["zip_ref_df"], use_container_width=True, hide_index=True)


def _render_about_page() -> None:
    st.markdown('<p class="page-heading">About</p>', unsafe_allow_html=True)
    st.markdown(
        """
**AI Market Expansion Agent** helps you screen Massachusetts markets using controlled,
Snowflake-backed analysis across five business types.

### What it does
Answers natural-language questions about where to expand — by county, market, or ZIP —
using ranked recommendations tailored to your business case.

### Data used
Results come from approved Snowflake views only. The assistant does not invent data
and does not access rent, foot traffic, competitor, or transaction feeds.

### How the agent works
1. Your question is classified into a supported intent.
2. Python selects a fixed SQL template (the LLM never writes SQL).
3. Snowflake returns the data.
4. Claude summarizes the results in plain business language.

### Supported business cases
Premium Gym · Coffee Shop · Coworking Space · Boutique Retail · Urgent Care Clinic

### Limitations
This is a **market screening** tool, not final site selection. Always validate findings
with local market research before making investment decisions.
        """
    )


def _render_main_content(nav: str) -> None:
    if nav == NAV_CHAT:
        _render_chat_page()
    elif nav == NAV_TOP_MARKETS:
        _render_top_markets_page()
    elif nav == NAV_COUNTY_SUMMARY:
        _render_county_summary_page()
    elif nav == NAV_ZIP_REFERENCE:
        _render_zip_reference_page()
    elif nav == NAV_ABOUT:
        _render_about_page()


_inject_styles()
_init_session_state()

if not os.getenv("ANTHROPIC_API_KEY", "").strip():
    st.error(
        "Missing ANTHROPIC_API_KEY. Add it to `.env` locally or to "
        "**Streamlit Cloud → Settings → Secrets** when deployed."
    )
    st.stop()

nav_page = _render_sidebar()
_render_main_content(nav_page)
