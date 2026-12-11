
import streamlit as st
from agents import build_research_graph, MAX_REVISIONS

st.set_page_config(
    page_title="AgentResearchAI",
    page_icon="🔎",
    layout="wide",
)

st.title("🔎 AgentResearchAI")
st.caption(
    "A multi-agent research assistant powered by LangGraph, "
    "Gemini, and DuckDuckGo."
)

st.markdown(
    """
    Enter a research question to generate a structured report
    with findings, analysis, source links, and reviewer feedback.
    """
)

question = st.text_area(
    "Research question",
    placeholder="How can multi-agent AI systems improve business research?",
    height=100,
)

run_research = st.button(
    "Start Research",
    type="primary",
    use_container_width=True,
)

if run_research:
    if not question.strip():
        st.warning("Please enter a research question.")
    else:
        try:
            with st.spinner(
                "Running research agents. This may take a few minutes..."
            ):
                graph = build_research_graph()

                initial_state = {
                    "question": question.strip(),
                    "plan": [],
                    "findings": [],
                    "analysis": "",
                    "report": "",
                    "review": "",
                    "revision_count": 0,
                }

                result = graph.invoke(initial_state)

            st.success("Research workflow completed!")

            report = result.get("report", "")
            review = result.get("review", "")
            plan = result.get("plan", [])
            findings = result.get("findings", [])

            tab_report, tab_sources, tab_review, tab_plan = st.tabs(
                ["Research Report", "Sources", "Reviewer Feedback", "Plan"]
            )

            with tab_report:
                if report:
                    st.markdown(report)
                    st.download_button(
                        "Download report (.md)",
                        data=report,
                        file_name="research_report.md",
                        mime="text/markdown",
                    )
                else:
                    st.info("The workflow did not return a report.")

            with tab_sources:
                if findings:
                    st.caption(
                        "Search results may contain snippets rather than "
                        "verified full-page evidence. Check sources before "
                        "relying on important claims."
                    )
                    for index, finding in enumerate(findings, start=1):
                        with st.expander(
                            "Research finding {}".format(index)
                        ):
                            st.markdown(str(finding))
                else:
                    st.info("No research findings were returned.")

            with tab_review:
                if review:
                    st.markdown(review)
                else:
                    st.info("No reviewer feedback was returned.")

            with tab_plan:
                if plan:
                    for index, task in enumerate(plan, start=1):
                        st.markdown("{}. {}".format(index, task))
                else:
                    st.info("No research plan was returned.")

            st.divider()
            st.caption(
                "Revision attempts: {} / {}".format(
                    result.get("revision_count", 0),
                    MAX_REVISIONS,
                )
            )

        except Exception as error:
            st.error(
                "The research workflow could not be completed."
            )
            st.code(
                "{}: {}".format(type(error).__name__, str(error))
            )
            st.info(
                "If Gemini reports a quota limit, wait until your "
                "quota resets before trying again."
            )
