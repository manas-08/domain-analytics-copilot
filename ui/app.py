"""Thin demo UI for the analytics copilot API.

Shows the same path the API uses: retrieve tables, generate SQL, apply
post-generation rules, validate and execute, then explain and chart the rows.
It does not load a model.
"""

from __future__ import annotations

import os

import httpx
import plotly.graph_objects as go
import streamlit as st

DEFAULT_API = os.environ.get("COPILOT_API_URL", "http://127.0.0.1:8000")
EXAMPLES = [
    "Which servers have at least one open incident?",
    "What is the slowest healthy check in each environment?",
    "How many failed health checks did each production server have this month?",
    "Which servers had memory percent above 50 this month?",
    "What environment is each Medium severity incident in?",
]


def main() -> None:
    st.set_page_config(page_title="Analytics Copilot", layout="wide")
    st.title("Infrastructure analytics copilot")
    st.caption(
        "Ask a monitoring question. The API retrieves tables, writes SQL, "
        "applies deterministic post-generation rules, runs the statement "
        "read-only, then explains and charts the rows."
    )
    st.info(
        "Measured on this sample schema (development sets): execution accuracy "
        "1.0 on 4 original test questions and on 18 broader questions, using "
        "`Qwen2.5-Coder-1.5B` + `adapters/qwen2.5-coder-1.5b-lora-contrast-v2` "
        "+ rules. Locked and cross-schema scores: `docs/evaluation.md`."
    )

    if "question" not in st.session_state:
        st.session_state.question = EXAMPLES[0]

    api_url = st.sidebar.text_input("API URL", value=DEFAULT_API).rstrip("/")
    health = _get_health(api_url)
    if health is None:
        st.sidebar.error("API unreachable. Start uvicorn on this URL first.")
    else:
        st.sidebar.success("API reachable")
        st.sidebar.write(f"Model loaded: `{health.get('model_enabled')}`")
        if health.get("model_enabled"):
            st.sidebar.write(f"Model: `{health.get('model_name')}`")
            st.sidebar.write(f"Adapter: `{health.get('adapter_path')}`")
            st.sidebar.write(
                f"Post-generation rules: `{health.get('post_generation_rules')}`"
            )
        st.sidebar.code(str(health.get("database", "")), language=None)
        st.sidebar.caption("POST /query runs the full path. This page does not load weights.")

    st.write("Examples")
    columns = st.columns(2)
    for index, example in enumerate(EXAMPLES):
        if columns[index % 2].button(example, use_container_width=True):
            st.session_state.question = example

    question = st.text_area("Question", key="question", height=80)
    ask = st.button("Ask", type="primary", disabled=not question.strip())
    if not ask:
        return

    with st.spinner("Asking POST /query…"):
        try:
            body = _post_query(api_url, question.strip())
        except httpx.HTTPStatusError as exc:
            st.error(_http_error(exc))
            return
        except httpx.HTTPError as exc:
            st.error(f"Request failed: {exc}")
            return

    _render_result(body)


def _get_health(api_url: str) -> dict | None:
    try:
        response = httpx.get(f"{api_url}/health", timeout=5.0)
        response.raise_for_status()
    except httpx.HTTPError:
        return None
    return response.json()


def _post_query(api_url: str, question: str) -> dict:
    response = httpx.post(
        f"{api_url}/query",
        json={"question": question},
        timeout=300.0,
    )
    response.raise_for_status()
    return response.json()


def _http_error(exc: httpx.HTTPStatusError) -> str:
    detail = ""
    try:
        payload = exc.response.json()
        detail = str(payload.get("detail", payload))
    except ValueError:
        detail = exc.response.text
    return f"HTTP {exc.response.status_code}: {detail}"


def _render_result(body: dict) -> None:
    status = body.get("status", "")
    retrieved = body.get("retrieved_tables") or []
    sql = body.get("sql")
    errors = body.get("errors") or []
    rows = body.get("rows") or []
    columns = body.get("columns") or []
    chart = body.get("chart")
    explanation = body.get("explanation", "")

    st.subheader("Path")
    st.markdown(
        "\n".join(
            [
                f"1. Schema retrieval: {_done(bool(retrieved))}",
                f"2. SQL generation + post-generation rules: {_done(bool(sql))}",
                f"3. Validation and read-only execution: {_done(status == 'ok')}",
                f"4. Explanation from rows: {_done(bool(explanation))}",
                f"5. Chart from rows: {_done(chart is not None)}",
            ]
        )
    )
    st.write(f"Status: `{status}`")

    st.subheader("1. Retrieved tables")
    if retrieved:
        st.write(", ".join(retrieved))
    else:
        st.info("No retrieved tables on this response.")
    with st.expander("Schema DDL shown to the model"):
        st.code(body.get("schema_ddl") or "", language="sql")

    st.subheader("2. SQL after generation rules")
    if sql:
        st.code(sql, language="sql")
    else:
        st.warning("No SQL was produced.")
    st.caption(
        "The API applies deterministic rules after the model (unbound date "
        "filters, Resolved projections, High/Medium list-shape repairs)."
    )

    if errors:
        st.subheader("Errors")
        for error in errors:
            st.error(error)

    st.subheader("3–4. Explanation and rows")
    st.write(explanation)
    if columns and rows:
        st.dataframe(
            [dict(zip(columns, row)) for row in rows],
            use_container_width=True,
        )
    elif status == "ok":
        st.info("The query returned no rows.")

    st.subheader("5. Chart")
    if chart:
        st.plotly_chart(go.Figure(chart), use_container_width=True)
    else:
        st.caption("No chart for this result shape.")


def _done(ok: bool) -> str:
    return "done" if ok else "not done"


if __name__ == "__main__":
    main()
