"""AI Market Expansion Agent V3 — controlled SQL routing with business-case scoring."""

from __future__ import annotations

import json
import logging
import os
import re
from functools import lru_cache
from typing import Any

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

from prompts import ANSWER_PROMPT, BUSINESS_CASES, CLASSIFICATION_PROMPT, SYSTEM_PROMPT
from snowflake_db import SnowflakeConfigurationError, SnowflakeQueryError, run_query

logger = logging.getLogger(__name__)

DEFAULT_LIMIT = 10
MAX_LIMIT = 50

SUPPORTED_INTENTS = frozenset(
    {
        "executive_summary",
        "county_prioritization",
        "top_markets",
        "county_explanation",
        "county_comparison",
        "zip_lookup",
    }
)

VW_RECOMMENDATIONS = "MARKET_EXPANSION_AGENT.AGENT.VW_MARKET_EXPANSION_RECOMMENDATIONS"
VW_COUNTY_SUMMARY = "MARKET_EXPANSION_AGENT.AGENT.VW_COUNTY_EXPANSION_SUMMARY"
VW_ZIP_REFERENCE = "MARKET_EXPANSION_AGENT.AGENT.VW_MA_ZIP_REFERENCE"

APPROVED_VIEW_NAMES = [
    VW_RECOMMENDATIONS,
    VW_COUNTY_SUMMARY,
    VW_ZIP_REFERENCE,
]

INTENT_VIEW_MAP: dict[str, list[str]] = {
    "executive_summary": [VW_RECOMMENDATIONS],
    "county_prioritization": [VW_RECOMMENDATIONS],
    "top_markets": [VW_RECOMMENDATIONS],
    "county_explanation": [VW_RECOMMENDATIONS],
    "county_comparison": [VW_RECOMMENDATIONS],
    "zip_lookup": [VW_ZIP_REFERENCE],
    "unsupported": [],
}


def is_langsmith_tracing_enabled() -> bool:
    """Return True when LangSmith tracing is configured via environment variables."""
    tracing_enabled = (
        os.getenv("LANGSMITH_TRACING", "").lower() == "true"
        or os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true"
    ) and (
        bool(os.getenv("LANGSMITH_API_KEY", "").strip())
        or bool(os.getenv("LANGCHAIN_API_KEY", "").strip())
    )
    return tracing_enabled


def get_langsmith_project() -> str:
    """Return the configured LangSmith project name."""
    return os.getenv("LANGSMITH_PROJECT", "market-expansion-agent-v3").strip()


def _views_for_intent(intent: str) -> list[str]:
    return INTENT_VIEW_MAP.get(intent, [])


def _attach_trace_metadata(**metadata: Any) -> None:
    """Attach metadata to the current LangSmith trace run, if active."""
    try:
        run = get_current_run_tree()
        if run is not None:
            run.metadata.update({k: v for k, v in metadata.items() if v is not None})
    except Exception:
        logger.debug("Could not attach LangSmith metadata", exc_info=True)


MA_COUNTIES = [
    "Barnstable County",
    "Berkshire County",
    "Bristol County",
    "Dukes County",
    "Essex County",
    "Franklin County",
    "Hampden County",
    "Hampshire County",
    "Middlesex County",
    "Nantucket County",
    "Norfolk County",
    "Plymouth County",
    "Suffolk County",
    "Worcester County",
]

BUSINESS_CASE_WEIGHTS: dict[str, dict[str, float]] = {
    "Premium Gym": {"income": 0.35, "age_25_44": 0.30, "population": 0.35},
    "Coffee Shop": {"income": 0.25, "age_25_44": 0.30, "population": 0.45},
    "Coworking Space": {"income": 0.30, "age_25_44": 0.45, "population": 0.25},
    "Boutique Retail": {"income": 0.45, "age_25_44": 0.20, "population": 0.35},
    "Urgent Care Clinic": {"income": 0.20, "age_25_44": 0.10, "population": 0.70},
}


def get_llm() -> ChatAnthropic:
    """Return a configured Claude chat model."""
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Missing required environment variable: ANTHROPIC_API_KEY")
    model_name = os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-20241022")
    return ChatAnthropic(
        model=model_name,
        temperature=0,
        api_key=api_key,
    )


@lru_cache(maxsize=1)
def _cached_llm() -> ChatAnthropic:
    return get_llm()


def detect_business_case_from_question(question: str, default_business_case: str) -> str:
    """Detect business case from question text, falling back to the sidebar default."""
    q = question.lower()

    if any(k in q for k in ("urgent care", "clinic", "healthcare")):
        return "Urgent Care Clinic"
    if "coffee" in q:
        return "Coffee Shop"
    if any(k in q for k in ("coworking", "co-working", "workspace", "office space")):
        return "Coworking Space"
    if any(k in q for k in ("boutique", "retail", "store")):
        return "Boutique Retail"
    if any(k in q for k in ("gym", "fitness", "premium gym")):
        return "Premium Gym"

    if default_business_case in BUSINESS_CASES:
        return default_business_case
    return "Premium Gym"


def detect_counties(question: str) -> list[str]:
    """Extract Massachusetts county names mentioned in the question."""
    q = question.lower()
    found: list[str] = []
    for county in MA_COUNTIES:
        base = county.replace(" County", "").lower()
        if base in q or county.lower() in q:
            found.append(county)
    return found


def _sanitize_limit(limit: Any, default: int = DEFAULT_LIMIT) -> int:
    try:
        value = int(limit)
    except (TypeError, ValueError):
        return default
    return max(1, min(value, MAX_LIMIT))


def _extract_limit(question: str, default: int = DEFAULT_LIMIT) -> int:
    q = question.lower()
    match = re.search(r"\btop\s+(\d+)\b", q)
    if match:
        return _sanitize_limit(match.group(1))
    match = re.search(r"\b(\d+)\s+(?:market|county|recommendation)", q)
    if match:
        return _sanitize_limit(match.group(1))
    return default


def _escape_like(value: str) -> str:
    cleaned = value.strip()
    if not cleaned or not re.fullmatch(r"[\w\s\-\.'']+", cleaned, re.IGNORECASE):
        raise ValueError(f"Invalid search value: {value!r}")
    return cleaned.replace("'", "''")


def _sanitize_zip(zip_code: str) -> str:
    digits = re.sub(r"\D", "", zip_code)
    if len(digits) != 5:
        raise ValueError(f"Invalid ZIP code: {zip_code!r}")
    return digits


def _get_weights(business_case: str) -> dict[str, float]:
    if business_case not in BUSINESS_CASE_WEIGHTS:
        raise ValueError(f"Unsupported business case: {business_case}")
    return BUSINESS_CASE_WEIGHTS[business_case]


def _business_case_score_expr(weights: dict[str, float], prefix: str = "") -> str:
    p = f"{prefix}." if prefix else ""
    return (
        f"({weights['income']} * {p}INCOME_SCORE + "
        f"{weights['age_25_44']} * {p}AGE_25_TO_44_SCORE + "
        f"{weights['population']} * {p}POPULATION_SCORE)"
    )


def _market_scores_cte(business_case: str, county_filter: str = "") -> str:
    weights = _get_weights(business_case)
    score = _business_case_score_expr(weights)
    where_clause = f"WHERE {county_filter}" if county_filter else ""
    return f"""
market_scores AS (
    SELECT
        county,
        census_block_group,
        population_score,
        income_score,
        age_25_to_44_score,
        total_population,
        median_household_income,
        age_25_to_44_share_percent,
        recommendation_tier,
        business_explanation,
        {score} AS business_case_score
    FROM {VW_RECOMMENDATIONS}
    {where_clause}
)
""".strip()


def _rule_based_intent(question: str) -> dict[str, Any] | None:
    """High-confidence intent detection without the LLM."""
    q = question.lower()
    counties = detect_counties(question)
    limit = _extract_limit(question)
    params: dict[str, Any] = {
        "county": counties[0] if len(counties) == 1 else "",
        "counties": counties,
        "zip_code": "",
        "location": counties[0] if counties else "",
        "limit": limit,
    }

    zip_match = re.search(r"\b(\d{5})\b", question)
    if zip_match:
        params["zip_code"] = zip_match.group(1)

    if "zip" in q or "zip code" in q:
        if counties:
            params["location"] = counties[0]
        return {"intent": "zip_lookup", "params": params, "reason": ""}

    if "executive summary" in q or ("summary" in q and "compare" not in q):
        return {"intent": "executive_summary", "params": params, "reason": ""}

    if "compare" in q and len(counties) >= 2:
        return {"intent": "county_comparison", "params": params, "reason": ""}

    if (
        any(k in q for k in ("why", "good for", "explain", "attractive"))
        and len(counties) >= 1
    ):
        params["county"] = counties[0]
        return {"intent": "county_explanation", "params": params, "reason": ""}

    if (
        ("top" in q and any(k in q for k in ("market", "recommendation")))
        or ("best" in q and "market" in q)
        or ("best for" in q)
    ):
        return {"intent": "top_markets", "params": params, "reason": ""}

    if any(
        k in q
        for k in (
            "prioritize",
            "prioritise",
            "expansion potential",
            "which county",
            "highest potential",
            "rank count",
        )
    ):
        return {"intent": "county_prioritization", "params": params, "reason": ""}

    if "county" in q and any(k in q for k in ("potential", "priorit", "rank", "best")):
        return {"intent": "county_prioritization", "params": params, "reason": ""}

    return None


def _parse_classification(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    payload = json.loads(text)
    intent = str(payload.get("intent", "unsupported")).strip().lower()
    if intent not in SUPPORTED_INTENTS:
        intent = "unsupported"

    params = payload.get("params") or {}
    if not isinstance(params, dict):
        params = {}

    counties = params.get("counties") or []
    if isinstance(counties, str):
        counties = [counties]
    counties = [str(c).strip() for c in counties if str(c).strip()]

    return {
        "intent": intent,
        "params": {
            "county": str(params.get("county") or "").strip(),
            "counties": counties,
            "zip_code": str(params.get("zip_code") or "").strip(),
            "location": str(params.get("location") or "").strip(),
            "limit": _sanitize_limit(params.get("limit")),
        },
        "reason": str(payload.get("reason") or "").strip(),
    }


def _merge_params(rule: dict[str, Any], llm: dict[str, Any]) -> dict[str, Any]:
    """Prefer rule-based counties/limits; fill gaps from LLM params."""
    merged = dict(llm.get("params") or {})
    rule_params = rule.get("params") or {}

    if rule_params.get("counties"):
        merged["counties"] = rule_params["counties"]
    if rule_params.get("county"):
        merged["county"] = rule_params["county"]
    if rule_params.get("location"):
        merged["location"] = rule_params["location"]
    if rule_params.get("zip_code"):
        merged["zip_code"] = rule_params["zip_code"]
    if rule_params.get("limit"):
        merged["limit"] = rule_params["limit"]

    return {
        "intent": rule.get("intent") or llm.get("intent"),
        "params": merged,
        "reason": llm.get("reason", ""),
    }


@traceable(name="classify-intent", run_type="chain")
def classify_intent(question: str, business_case: str) -> dict[str, Any]:
    """Classify intent using rules first, then Claude for ambiguous questions."""

    def _finish(result: dict[str, Any]) -> dict[str, Any]:
        _attach_trace_metadata(
            business_case=business_case,
            intent=result["intent"],
            approved_views_used=_views_for_intent(result["intent"]),
            sql_template_used=result["intent"],
        )
        return result

    rule_result = _rule_based_intent(question)

    try:
        llm = _cached_llm()
        response = llm.invoke(
            [
                SystemMessage(content=CLASSIFICATION_PROMPT),
                HumanMessage(
                    content=(
                        f"Business case: {business_case}\n"
                        f"Question: {question}\n"
                        "Return JSON only."
                    )
                ),
            ]
        )
        raw = response.content if isinstance(response.content, str) else str(response.content)
        llm_result = _parse_classification(raw)
    except Exception:
        logger.exception("LLM classification failed; using rule-based fallback")
        if rule_result:
            return _finish(rule_result)
        raise

    if rule_result and rule_result["intent"] != "unsupported":
        if llm_result["intent"] == "unsupported":
            return _finish(rule_result)
        return _finish(_merge_params(rule_result, llm_result))

    if llm_result["intent"] == "unsupported" and rule_result:
        return _finish(rule_result)

    # Enrich LLM params with detected counties from question text
    detected = detect_counties(question)
    params = llm_result["params"]
    if detected and not params.get("counties"):
        params["counties"] = detected
    if len(detected) == 1 and not params.get("county"):
        params["county"] = detected[0]
    if detected and not params.get("location"):
        params["location"] = detected[0]
    if not params.get("limit"):
        params["limit"] = _extract_limit(question)

    llm_result["params"] = params
    return _finish(llm_result)


@traceable(name="get-sql-for-intent", run_type="tool")
def get_sql_for_intent(
    intent: str,
    question: str,
    business_case: str,
    params: dict[str, Any] | None = None,
) -> str | None:
    """Select a pre-approved SQL template for the intent and business case."""
    if params is None:
        params = classify_intent(question, business_case)["params"]
    limit = _sanitize_limit(params.get("limit"), _extract_limit(question))
    counties = params.get("counties") or detect_counties(question)
    county = params.get("county") or (counties[0] if len(counties) == 1 else "")

    _attach_trace_metadata(
        business_case=business_case,
        intent=intent,
        approved_views_used=_views_for_intent(intent),
        sql_template_used=intent,
    )

    if intent == "executive_summary":
        cte = _market_scores_cte(business_case)
        return f"""
WITH {cte}
SELECT
    '{business_case}' AS business_case,
    COUNT(DISTINCT county) AS total_counties,
    COUNT(*) AS total_markets,
    ROUND(AVG(business_case_score), 2) AS avg_business_case_score,
    ROUND(MAX(business_case_score), 2) AS best_market_score,
    SUM(CASE WHEN business_case_score >= 60 THEN 1 ELSE 0 END) AS strong_market_count,
    SUM(CASE WHEN business_case_score >= 45 AND business_case_score < 60 THEN 1 ELSE 0 END) AS good_market_count,
    SUM(CASE WHEN business_case_score >= 30 AND business_case_score < 45 THEN 1 ELSE 0 END) AS moderate_market_count,
    SUM(CASE WHEN business_case_score < 30 THEN 1 ELSE 0 END) AS lower_priority_market_count
FROM market_scores
""".strip()

    if intent == "county_prioritization":
        cte = _market_scores_cte(business_case)
        return f"""
WITH {cte}
SELECT
    '{business_case}' AS business_case,
    county,
    COUNT(*) AS total_markets,
    ROUND(AVG(business_case_score), 2) AS avg_business_case_score,
    ROUND(MAX(business_case_score), 2) AS best_market_score,
    SUM(CASE WHEN business_case_score >= 60 THEN 1 ELSE 0 END) AS strong_markets,
    SUM(CASE WHEN business_case_score >= 45 AND business_case_score < 60 THEN 1 ELSE 0 END) AS good_markets,
    ROUND(AVG(income_score), 2) AS avg_income_score,
    ROUND(AVG(age_25_to_44_score), 2) AS avg_age_25_to_44_score,
    ROUND(AVG(population_score), 2) AS avg_population_score
FROM market_scores
GROUP BY county
ORDER BY avg_business_case_score DESC, strong_markets DESC
LIMIT {limit}
""".strip()

    if intent == "top_markets":
        county_filter = ""
        if county:
            county_filter = f"county ILIKE '%{_escape_like(county.replace(' County', ''))}%'"
        cte = _market_scores_cte(business_case, county_filter)
        return f"""
WITH {cte}
SELECT
    '{business_case}' AS business_case,
    county,
    census_block_group,
    ROUND(business_case_score, 2) AS business_case_score,
    ROUND(income_score, 2) AS income_score,
    ROUND(age_25_to_44_score, 2) AS age_25_to_44_score,
    ROUND(population_score, 2) AS population_score,
    total_population,
    median_household_income,
    age_25_to_44_share_percent,
    recommendation_tier,
    business_explanation
FROM market_scores
ORDER BY business_case_score DESC
LIMIT {limit}
""".strip()

    if intent == "county_explanation":
        if not county and counties:
            county = counties[0]
        if not county:
            return None
        safe = _escape_like(county.replace(" County", ""))
        cte = _market_scores_cte(business_case, f"county ILIKE '%{safe}%'")
        return f"""
WITH {cte}
SELECT
    '{business_case}' AS business_case,
    county,
    COUNT(*) AS total_markets,
    ROUND(AVG(business_case_score), 2) AS avg_business_case_score,
    ROUND(MAX(business_case_score), 2) AS best_market_score,
    SUM(CASE WHEN business_case_score >= 60 THEN 1 ELSE 0 END) AS strong_markets,
    ROUND(AVG(income_score), 2) AS avg_income_score,
    ROUND(AVG(age_25_to_44_score), 2) AS avg_age_25_to_44_score,
    ROUND(AVG(population_score), 2) AS avg_population_score,
    ROUND(AVG(total_population), 0) AS avg_population,
    ROUND(AVG(median_household_income), 0) AS avg_median_income
FROM market_scores
GROUP BY county
ORDER BY avg_business_case_score DESC
LIMIT {limit}
""".strip()

    if intent == "county_comparison":
        if len(counties) < 2:
            counties = detect_counties(question)
        if len(counties) < 2:
            return None
        conditions = " OR ".join(
            f"county ILIKE '%{_escape_like(c.replace(' County', ''))}%'" for c in counties[:5]
        )
        cte = _market_scores_cte(business_case, conditions)
        return f"""
WITH {cte}
SELECT
    '{business_case}' AS business_case,
    county,
    COUNT(*) AS total_markets,
    ROUND(AVG(business_case_score), 2) AS avg_business_case_score,
    ROUND(MAX(business_case_score), 2) AS best_market_score,
    SUM(CASE WHEN business_case_score >= 60 THEN 1 ELSE 0 END) AS strong_markets,
    ROUND(AVG(income_score), 2) AS avg_income_score,
    ROUND(AVG(age_25_to_44_score), 2) AS avg_age_25_to_44_score,
    ROUND(AVG(population_score), 2) AS avg_population_score
FROM market_scores
GROUP BY county
ORDER BY avg_business_case_score DESC
""".strip()

    if intent == "zip_lookup":
        zip_code = params.get("zip_code", "")
        if zip_code:
            safe_zip = _sanitize_zip(zip_code)
            return f"""
SELECT *
FROM {VW_ZIP_REFERENCE}
WHERE zip_code = '{safe_zip}'
LIMIT {limit}
""".strip()

        location = params.get("location") or county or (counties[0] if counties else "")
        if location:
            safe = _escape_like(location.replace(" County", ""))
            return f"""
SELECT *
FROM {VW_ZIP_REFERENCE}
WHERE city ILIKE '%{safe}%'
   OR county ILIKE '%{safe}%'
ORDER BY zip_code
LIMIT {limit}
""".strip()
        return None

    return None


def _dataframe_preview(df: pd.DataFrame, max_rows: int = 25) -> str:
    if df.empty:
        return "(no rows returned)"
    return df.head(max_rows).to_csv(index=False)


@traceable(name="generate-answer", run_type="llm")
def generate_answer(
    question: str,
    business_case: str,
    intent: str,
    sql: str | None,
    dataframe: pd.DataFrame,
) -> str:
    """Use Claude to write an executive answer from query results."""
    _attach_trace_metadata(
        business_case=business_case,
        intent=intent,
        approved_views_used=_views_for_intent(intent),
        sql_template_used=intent,
    )
    llm = _cached_llm()
    prompt = ANSWER_PROMPT.format(
        system_prompt=SYSTEM_PROMPT,
        business_case=business_case,
        intent=intent,
        question=question,
        data_preview=_dataframe_preview(dataframe),
    )
    response = llm.invoke([HumanMessage(content=prompt)])
    content = response.content
    return content if isinstance(content, str) else str(content)


def _unsupported_response(
    question: str,
    business_case: str,
    reason: str = "",
) -> dict[str, Any]:
    message = (
        "I can help with Massachusetts market screening using county prioritization, "
        "top market rankings, county comparisons, executive summaries, and ZIP lookups — "
        "for Premium Gym, Coffee Shop, Coworking Space, Boutique Retail, and Urgent Care Clinic. "
        "I do not have rent, foot traffic, competitor, or transaction data yet."
    )
    if reason:
        message = f"{message}\n\n{reason}"
    return {
        "question": question,
        "business_case": business_case,
        "intent": "unsupported",
        "sql": None,
        "answer": message,
        "data": pd.DataFrame(),
    }


def _trace_ask_result(result: dict[str, Any]) -> dict[str, Any]:
    """Attach LangSmith metadata to the top-level ask() trace."""
    intent = str(result.get("intent", "unsupported"))
    _attach_trace_metadata(
        business_case=result.get("business_case"),
        intent=intent,
        approved_views_used=_views_for_intent(intent),
        sql_template_used=intent,
    )
    return result


@traceable(name="market-expansion-agent-ask", run_type="chain")
def ask(question: str, business_case: str = "Premium Gym") -> dict[str, Any]:
    """
    Route a natural-language question through controlled SQL templates.

    Returns dict with: question, business_case, intent, sql, answer, data.
    """
    question = question.strip()
    if not question:
        return _trace_ask_result(
            _unsupported_response(question, business_case, "Please provide a question.")
        )

    detected_case = detect_business_case_from_question(question, business_case)

    try:
        classification = classify_intent(question, detected_case)
    except ValueError as exc:
        return _trace_ask_result(_unsupported_response(question, detected_case, str(exc)))
    except Exception as exc:
        logger.exception("Intent classification failed")
        return _trace_ask_result(
            _unsupported_response(
                question, detected_case, f"Could not interpret the question: {exc}"
            )
        )

    intent = classification["intent"]
    reason = classification.get("reason", "")

    if intent == "unsupported":
        return _trace_ask_result(_unsupported_response(question, detected_case, reason))

    try:
        sql = get_sql_for_intent(intent, question, detected_case, classification["params"])
    except ValueError as exc:
        return _trace_ask_result(_unsupported_response(question, detected_case, str(exc)))

    if not sql:
        return _trace_ask_result(
            _unsupported_response(
                question,
                detected_case,
                reason or "Missing required details (for example, a county or ZIP code).",
            )
        )

    try:
        df = run_query(sql)
    except (SnowflakeConfigurationError, SnowflakeQueryError, ValueError) as exc:
        logger.exception("Snowflake query failed for intent %s", intent)
        return _trace_ask_result(
            {
                "question": question,
                "business_case": detected_case,
                "intent": intent,
                "sql": sql,
                "answer": f"I couldn't retrieve data from Snowflake: {exc}",
                "data": pd.DataFrame(),
            }
        )

    if df.empty:
        return _trace_ask_result(
            {
                "question": question,
                "business_case": detected_case,
                "intent": intent,
                "sql": sql,
                "answer": (
                    f"No matching data was found for {detected_case} ({intent}). "
                    "Try refining the county, ZIP, or business case."
                ),
                "data": df,
            }
        )

    try:
        answer = generate_answer(question, detected_case, intent, sql, df)
    except ValueError as exc:
        return _trace_ask_result(
            {
                "question": question,
                "business_case": detected_case,
                "intent": intent,
                "sql": sql,
                "answer": str(exc),
                "data": df,
            }
        )
    except Exception as exc:
        logger.exception("Answer generation failed for intent %s", intent)
        answer = (
            "Data was retrieved successfully, but I couldn't generate a summary. "
            f"Error: {exc}"
        )

    return _trace_ask_result(
        {
            "question": question,
            "business_case": detected_case,
            "intent": intent,
            "sql": sql,
            "answer": answer,
            "data": df,
        }
    )


def dashboard_top_markets_sql(business_case: str, limit: int = 20) -> str:
    """SQL for the Top Markets dashboard tab."""
    return get_sql_for_intent(
        "top_markets",
        f"Show top {limit} markets",
        business_case,
    ) or ""


def dashboard_county_summary_sql(business_case: str, limit: int = 14) -> str:
    """SQL for the County Summary dashboard tab."""
    return get_sql_for_intent(
        "county_prioritization",
        f"Rank all counties top {limit}",
        business_case,
    ) or ""


def dashboard_zip_reference_sql(limit: int = 100) -> str:
    """SQL for the ZIP Reference dashboard tab."""
    return f"""
SELECT *
FROM {VW_ZIP_REFERENCE}
ORDER BY county, zip_code
LIMIT {limit}
""".strip()
