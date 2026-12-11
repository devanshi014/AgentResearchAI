import os
import re
import time
from typing import TypedDict, List, Any

from dotenv import load_dotenv
from ddgs import DDGS
from google.genai.errors import APIError
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END


# ==================================================
# 1. ENVIRONMENT AND MODEL CONFIGURATION
# ==================================================

load_dotenv()

API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise RuntimeError(
        "GOOGLE_API_KEY not found. Add it to your .env file."
    )

llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0,
    max_retries=2,
)


# ==================================================
# 2. SHARED WORKFLOW STATE
# ==================================================

class ResearchState(TypedDict):
    question: str
    plan: List[str]
    findings: List[str]
    analysis: str
    report: str
    review: str
    revision_count: int


MAX_REVISIONS = 1
MAX_RESULTS_PER_QUERY = 3


# ==================================================
# 3. SHARED HELPER FUNCTIONS
# ==================================================

def response_to_text(content: Any) -> str:
    """Normalize string or block-based model content into plain text."""
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                value = block.get("text")
                if isinstance(value, str):
                    parts.append(value)
            else:
                value = getattr(block, "text", None)
                if isinstance(value, str):
                    parts.append(value)
        return "\n".join(parts).strip()

    return "" if content is None else str(content).strip()


def call_llm(prompt: str) -> str:
    """Call Gemini with retries for common temporary API failures."""
    retryable_codes = {429, 500, 502, 503, 504}
    max_attempts = 3

    for attempt in range(1, max_attempts + 1):
        try:
            response = llm.invoke(prompt)
            text = response_to_text(response.content)
            if not text:
                raise ValueError("Gemini returned an empty text response.")
            return text

        except APIError as error:
            status = getattr(error, "code", None)
            if status is None:
                status = getattr(error, "status_code", None)

            if status not in retryable_codes or attempt == max_attempts:
                raise

            delay = 2 ** attempt
            print(
                f"\n[Gemini] Temporary API error ({status}); "
                f"retrying in {delay}s "
                f"(attempt {attempt + 1}/{max_attempts})."
            )
            time.sleep(delay)

    raise RuntimeError("Gemini request failed after retries.")


def make_fallback_queries(task: str) -> List[str]:
    """Build shorter search queries if a detailed query returns nothing."""
    cleaned = re.sub(r"[^\w\s-]", " ", task)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    words = [
        word for word in cleaned.split()
        if word.lower() not in {
            "analyze", "identify", "evaluate", "investigate",
            "quantify", "primary", "specific", "including",
            "focusing", "such", "that", "with", "from", "into",
            "their", "these", "those", "which", "where", "about",
            "and", "the", "for", "how", "can", "are", "that",
            "such", "as", "this", "than", "between", "across",
        }
    ]

    queries = [task]
    if words:
        queries.append(" ".join(words[:8]))
        queries.append(" ".join(words[:5]))

    # Preserve order while removing duplicate/empty queries.
    unique = []
    seen = set()
    for query in queries:
        query = query.strip()
        key = query.lower()
        if query and key not in seen:
            seen.add(key)
            unique.append(query)
    return unique


def extract_sources(findings: List[str]) -> List[str]:
    """Extract source titles and URLs from stored finding blocks."""
    sources = []
    seen_urls = set()

    for finding in findings:
        title, url = "Untitled", ""
        for line in finding.splitlines():
            if line.startswith("Title: "):
                title = line[len("Title: "):].strip()
            elif line.startswith("URL: "):
                url = line[len("URL: "):].strip()

        if url and url not in seen_urls:
            seen_urls.add(url)
            sources.append(f"- [{title}]({url})")

    return sources


# ==================================================
# 4. PLANNER AGENT
# ==================================================

def planner_agent(state: ResearchState):
    """Create a focused plan with separate research angles."""
    prompt = f"""
You are the planning agent in a multi-agent research system.

Break the research question into 3-5 short, searchable research tasks.
Include different angles where relevant:
- core concepts or mechanisms,
- concrete business use cases,
- empirical evidence and quantitative benchmarks,
- limitations, risks, and governance.

Each task should be a concise search query, not a long paragraph.
Return only a numbered list. No introduction or conclusion.

Research question:
{state['question']}
"""
    response_text = call_llm(prompt)
    plan = []

    for line in response_text.splitlines():
        cleaned = re.sub(
            r"^\s*(?:[-*]|\d+[\.\):])\s*", "", line
        ).strip()
        if cleaned:
            plan.append(cleaned)

    if not plan:
        raise ValueError(
            f"Planner returned no usable tasks: {response_text}"
        )

    plan = plan[:5]
    print("\n[Planner] Created a research plan.")
    for index, task in enumerate(plan, start=1):
        print(f"  {index}. {task}")

    return {"plan": plan}


# ==================================================
# 5. RESEARCHER AGENT
# ==================================================

def researcher_agent(state: ResearchState):
    """Search with shorter fallback queries and deduplicate URLs."""
    findings = []
    seen_urls = set()
    attempted_queries = set()

    print("\n[Researcher] Starting web research...")

    try:
        with DDGS() as ddgs:
            for task in state["plan"]:
                print(f"\n[Researcher] Task: {task}")
                task_results = 0

                for query in make_fallback_queries(task):
                    if query.lower() in attempted_queries:
                        continue
                    attempted_queries.add(query.lower())

                    try:
                        print(f"[Researcher] Searching: {query}")
                        results = list(
                            ddgs.text(
                                query,
                                max_results=MAX_RESULTS_PER_QUERY,
                            )
                        )

                        for item in results:
                            title = item.get("title") or "Untitled"
                            url = (
                                item.get("href")
                                or item.get("url")
                                or ""
                            )
                            snippet = (
                                item.get("body")
                                or item.get("snippet")
                                or ""
                            )

                            if not url or url in seen_urls:
                                continue

                            seen_urls.add(url)
                            task_results += 1
                            findings.append(
                                f"Research task: {task}\n"
                                f"Search query: {query}\n"
                                f"Title: {title}\n"
                                f"URL: {url}\n"
                                f"Search snippet: {snippet}\n"
                                "Evidence status: Search-result snippet only; "
                                "the full page has not been independently "
                                "verified."
                            )
                            print(f"  Found: {title}")

                        # Try a fallback only if no new usable URLs
                        # were found for this task.
                        if task_results:
                            break

                    except Exception as error:
                        print(
                            "[Researcher] Query failed; trying fallback "
                            f"if available. Details: {error}"
                        )

                if task_results == 0:
                    print(
                        "[Researcher] No new sources found for this task "
                        "after fallback queries."
                    )

    except Exception as error:
        print(
            f"[Researcher] Could not initialize web search: {error}"
        )

    if not findings:
        findings.append(
            "No web results were retrieved. The research question "
            "remains unverified. Do not invent sources or findings."
        )

    print(
        f"\n[Researcher] Collected {len(findings)} unique search results "
        f"across {len(state['plan'])} research tasks."
    )
    return {"findings": findings}


# ==================================================
# 6. ANALYST AGENT
# ==================================================

def analyst_agent(state: ResearchState):
    """Synthesize findings while clearly marking evidence gaps."""
    prompt = f"""
You are the analysis agent in a research workflow.

Analyze the research notes against the question and research plan.
Organize your response into:
1. Observations directly supported by the retrieved notes.
2. Potential insights, clearly labelled as inferences where appropriate.
3. Agreements or disagreements among sources, only if supported.
4. Missing information and evidence gaps for each research objective.
5. Recommended next steps.

Rules:
- Search snippets are not verified full-page evidence.
- Never invent facts, statistics, citations, or source contents.
- Distinguish source statements from your own inferences.
- Use actual URLs when referring to a source.
- Do not claim a task was answered if the notes contain no evidence for it.
- If quantitative or business-specific evidence is missing, say so.

Research question:
{state['question']}

Research plan:
{state['plan']}

Retrieved research notes:
{state['findings']}
"""
    analysis = call_llm(prompt)
    print("[Analyst] Completed the evidence-based analysis.")
    return {"analysis": analysis}


# ==================================================
# 7. WRITER AGENT
# ==================================================

def writer_agent(state: ResearchState):
    """Write a report and incorporate reviewer feedback on revision."""
    revision_instruction = ""

    if state["revision_count"] > 0:
        revision_instruction = f"""
This is a revision. Address the review feedback below directly.
Do not invent additional evidence to satisfy the reviewer. If a gap
cannot be resolved from the supplied findings, state it explicitly.

Reviewer feedback:
{state['review']}
"""

    prompt = f"""
You are the report-writing agent in a research workflow.

Write a readable Markdown report with these sections:
# Research Report
## 1. Executive Summary
## 2. Research Question
## 3. Research Plan
## 4. Findings
## 5. Analysis and Insights
## 6. Limitations and Evidence Gaps
## 7. Recommendations and Next Steps
## 8. Sources

Rules:
- Use normal spacing between all words; proofread for joined words.
- Base factual claims only on supplied notes and analysis.
- Never invent facts, statistics, sources, citations, or URLs.
- Preserve exact source titles and URLs.
- Label search snippets as unverified and do not claim to have read
  full pages.
- Clearly distinguish findings from hypotheses or inferences.
- Do not imply all research objectives were answered when evidence is missing.
- If evidence is insufficient, frame the document as an initial scoping
  assessment rather than a definitive conclusion.
- Keep the report concise, clear, and professional.

Research question:
{state['question']}

Research plan:
{state['plan']}

Retrieved findings:
{state['findings']}

Analysis:
{state['analysis']}

{revision_instruction}
"""
    report = call_llm(prompt)

    source_lines = extract_sources(state["findings"])
    report += "\n\n## Retrieved Search Sources\n"

    if source_lines:
        report += "\n".join(source_lines)
    else:
        report += "No source URLs were retrieved during this run."

    print(
        "[Writer] Drafted the research report."
        if state["revision_count"] == 0
        else "[Writer] Revised the research report."
    )
    return {"report": report}


# ==================================================
# 8. REVIEWER AGENT
# ==================================================

def reviewer_agent(state: ResearchState):
    """Review evidence quality and decide whether revision is needed."""
    prompt = f"""
You are a strict reviewer of a multi-agent research report.

Assess:
1. Unsupported or potentially fabricated claims.
2. Whether conclusions follow from the available evidence.
3. Citation and source attribution quality.
4. Confusion between snippets and verified full-page evidence.
5. Coverage of each research objective.
6. Readability, formatting, and joined/missing spaces.
7. Missing business-specific examples, benchmarks, or governance evidence.

Return these sections:
- Verdict: PASS or NEEDS IMPROVEMENT
- Strengths
- Evidence and citation issues
- Coverage and reasoning issues
- Specific recommended improvements

Rules:
- Do not claim to have independently opened or verified sources.
- Do not invent facts or citations.
- Do not require the writer to fabricate missing evidence.
- If evidence is insufficient, recommend explicit limitations and a
  narrower scope.
- Start the response with exactly one verdict line:
  Verdict: PASS
  or
  Verdict: NEEDS IMPROVEMENT

Research question:
{state['question']}

Research plan:
{state['plan']}

Available findings:
{state['findings']}

Report:
{state['report']}
"""
    review = call_llm(prompt)
    print("[Reviewer] Completed the report review.")
    return {"review": review}


# ==================================================
# 9. REVIEW / REVISION ROUTING
# ==================================================

def route_after_review(state: ResearchState) -> str:
    """Allow at most one rewrite to control latency and API usage."""
    verdict = state["review"].upper()

    if (
        "NEEDS IMPROVEMENT" in verdict
        and state["revision_count"] < MAX_REVISIONS
    ):
        print("[Workflow] Reviewer requested a revision.")
        return "revise"

    print("[Workflow] Review complete; no more revisions will run.")
    return "finish"


def increment_revision(state: ResearchState):
    """Record that the writer is about to make the one allowed revision."""
    return {"revision_count": state["revision_count"] + 1}


# ==================================================
# 10. BUILD THE LANGGRAPH WORKFLOW
# ==================================================

def build_research_graph():
    graph = StateGraph(ResearchState)

    graph.add_node("planner", planner_agent)
    graph.add_node("researcher", researcher_agent)
    graph.add_node("analyst", analyst_agent)
    graph.add_node("writer", writer_agent)
    graph.add_node("reviewer", reviewer_agent)
    graph.add_node("prepare_revision", increment_revision)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "analyst")
    graph.add_edge("analyst", "writer")
    graph.add_edge("writer", "reviewer")

    graph.add_conditional_edges(
        "reviewer",
        route_after_review,
        {
            "revise": "prepare_revision",
            "finish": END,
        },
    )

    graph.add_edge("prepare_revision", "writer")

    return graph.compile()


# ==================================================
# 11. RUN THE APPLICATION
# ==================================================

if __name__ == "__main__":
    app = build_research_graph()

    question = input(
        "Enter your research question: "
    ).strip()

    if not question:
        raise SystemExit("Please enter a research question.")

    initial_state: ResearchState = {
        "question": question,
        "plan": [],
        "findings": [],
        "analysis": "",
        "report": "",
        "review": "",
        "revision_count": 0,
    }

    try:
        result = app.invoke(initial_state)

        print("\n" + "=" * 70)
        print("FINAL RESEARCH REPORT")
        print("=" * 70)
        print(result["report"])

        print("\n" + "=" * 70)
        print("REVIEWER FEEDBACK")
        print("=" * 70)
        print(result["review"])

        print("\n" + "=" * 70)
        print(
            f"WORKFLOW COMPLETED | Revisions: "
            f"{result['revision_count']}/{MAX_REVISIONS}"
        )
        print("=" * 70)

    
    except Exception as error:
        print("\nThe research workflow encountered an error.")
        print(f"Error type: {type(error).__name__}")
        print(f"Details: {error}")

        # Preserve a report if the Writer completed before a later failure.
        if "result" in locals() and result.get("report"):
            report = result["report"]

            with open("research_report.md", "w", encoding="utf-8") as file:
                file.write(report)

            print("\nThe research report was saved to research_report.md.")
            print("\n" + "=" * 70)
            print("RESEARCH REPORT (AVAILABLE OUTPUT)")
            print("=" * 70)
            print(report)
        else:
            print(
                "\nNo completed report was available to save. "
                "The workflow may have failed before returning its state."
            )

        print(
            "\nCheck your Gemini quota at https://ai.dev/rate-limit "
            "before retrying."
        )
