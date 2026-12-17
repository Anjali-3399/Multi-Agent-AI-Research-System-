
"""AEGRA: Adaptive Evidence-Gap and Reliability-Aware Research Algorithm.

Flow:
1. Decompose topic into research questions.
2. Retrieve evidence separately for each question.
3. Assess evidence coverage and source reliability.
4. Identify possible claim-level contradictions.
5. Calculate search utility and select the highest-priority gap.
6. Stop when evidence is sufficient or the search budget is exhausted.
"""

import json
import re
import time
from urllib.parse import urlparse

from agents import (
    build_search_agent,
    build_reader_agent,
    writer_chain,
    verification_chain,
    critic_chain,
    llm,
)

# ---------------- CONFIGURATION ----------------

MAX_QUESTIONS = 2
MAX_TARGETED_ROUNDS = 1
MAX_TOTAL_PAGES = 4
MAX_PAGES_PER_QUERY = 1

STOP_GAP_THRESHOLD = 0.20
MIN_UTILITY_THRESHOLD = 0.05


# ---------------- JSON PROCESSING ----------------

def _json_object(text):
    text = str(text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)

    start = text.find("{")
    end = text.rfind("}")

    if start < 0 or end <= start:
        raise ValueError("No JSON object returned")

    return json.loads(text[start:end + 1])


# ---------------- STEP 1: QUESTION DECOMPOSITION ----------------

def decompose_research_topic(topic):

    prompt = (
        "Create exactly four distinct research questions covering: "
        "(1) definition and background, "
        "(2) mechanisms and components, "
        "(3) evidence and applications, "
        "(4) limitations and risks. "
        "Return a numbered list only.\n"
        "TOPIC: " + topic
    )

    try:
        response = llm.invoke(prompt)
        raw = response.content if hasattr(response, "content") else str(response)

        questions = []

        for line in raw.splitlines():
            line = re.sub(
                r"^\s*(?:[-*]|\d+[.)])\s*",
                "",
                line
            ).strip()

            if line and ("?" in line or len(line.split()) >= 5):
                questions.append(line)

        questions = list(dict.fromkeys(questions))[:MAX_QUESTIONS]

        if len(questions) == MAX_QUESTIONS:
            return questions

    except Exception as exc:
        print("Decomposition fallback:", exc)

    return [
        f"What is the background and definition of {topic}?",
        f"What are the main components or mechanisms of {topic}?",
        f"What evidence or applications are reported for {topic}?",
        f"What are the limitations, risks, or unresolved issues concerning {topic}?",
    ]


# ---------------- STEP 2: SEARCH AND RETRIEVAL ----------------

def _extract_urls(search_text):

    return list(dict.fromkeys(
        url.rstrip(".,;)")
        for url in re.findall(
            r"URL:\s*(https?://[^\s)]+)",
            search_text or ""
        )
    ))

def _retrieve(query, search_agent, reader_agent, seen_urls, budget):

    result = search_agent.invoke({
        "messages": [("user", query)]
    })

    search_text = "\n\n".join(
        message.content
        for message in result.get("messages", [])
        if getattr(message, "type", "") == "tool"
    )

    records = []

    for url in _extract_urls(search_text)[:MAX_PAGES_PER_QUERY]:

        if url in seen_urls:
            continue

        if budget["pages"] >= budget["max_pages"]:
            break

        if len(records) >= MAX_PAGES_PER_QUERY:
            break

        seen_urls.add(url)
        budget["pages"] += 1

        try:
            result = reader_agent.invoke({
                "messages": [
                    ("user", f"Scrape and analyze this webpage: {url}")
                ]
            })

            reader_text = result["messages"][-1].content

        except Exception as exc:
            reader_text = (
                f"SOURCE URL: {url}\n"
                f"SCRAPING STATUS: Failed\n"
                f"LIMITATIONS: {exc}"
            )

        records.append({
            "url": url,
            "reader_output": reader_text
        })

    return search_text, records


# ---------------- STEP 3: EVIDENCE EXTRACTION ----------------

def _parse_evidence(records):

    parsed = []

    for item in records:

        raw = item["reader_output"] or ""

        successful = bool(re.search(
            r"(?im)^\s*(?:SCRAPING STATUS:\s*(?:\n\s*)?Successful|STATUS:\s*Successfully scraped)\s*$",
            raw
        ))

        if not successful:
            continue

        match = re.search(
            r"(?is)(?:^|\n)\s*(?:EVIDENCE|CONTENT):\s*(.*?)(?=\n\s*LIMITATIONS:|\Z)",
            raw
        )

        if not match:
            continue

        evidence = match.group(1).strip()

        if evidence:
            parsed.append({
                "url": item["url"],
                "evidence": evidence
            })

    unique = {}

    for record in parsed:
        unique.setdefault(record["url"], record)

    return list(unique.values())


# ---------------- STEP 4: SOURCE RELIABILITY ----------------

def _source_reliability(url, evidence):
    host = (urlparse(url).hostname or "").lower()
    score = 0.40
    reasons = ["neutral starting score"]

    if host.endswith((".gov", ".gov.in", ".gov.uk", "who.int")):
        score += 0.30
        reasons.append("official government/intergovernmental domain")

    elif any(host.endswith(d) for d in (
        ".edu", ".ac.in", ".ac.uk"
    )):
        score += 0.20
        reasons.append("academic domain")

    elif any(host == d or host.endswith("." + d) for d in (
        "pubmed.ncbi.nlm.nih.gov",
        "nature.com",
        "science.org",
        "thelancet.com",
        "bmj.com",
        "nejm.org",
        "jamanetwork.com"
    )):
        score += 0.25
        reasons.append("recognised scholarly publisher or index")

    elif any(d in host for d in (
        "wikipedia.org", "medium.com",
        "blogspot.", "wordpress."
    )):
        score -= 0.15
        reasons.append("general user-edited/blog platform")

    if any(word in host for word in (
        "blog", "marketing", "agency"
    )):
        score -= 0.10
        reasons.append("potentially promotional website")

    if url.lower().startswith("https://"):
        score += 0.03
        reasons.append("HTTPS transport")

    if len(evidence.split()) >= 120:
        score += 0.05
        reasons.append("adequate extracted text")

    score = max(0.0, min(1.0, score))
    return round(score, 3), "; ".join(reasons)




# ---------------- STEP 5: EVIDENCE GAP ASSESSMENT ------------

def _assess_evidence_gap(question: str, evidence: str) -> dict:
    """
    Assess evidence coverage and identify possible contradictions
    between research sources.
    """

    def lexical_fallback():
        stop_words = {
            "what", "which", "when", "where", "why", "how",
            "are", "is", "the", "of", "and", "for", "to",
            "in", "on", "with", "about", "does", "do",
            "reported", "main"
        }

        terms = {
            word.lower()
            for word in re.findall(r"[A-Za-z0-9]+", question)
            if len(word) > 2 and word.lower() not in stop_words
        }

        if not terms:
            coverage = 0.0
        else:
            evidence_lower = evidence.lower()
            matched = sum(1 for term in terms if term in evidence_lower)
            coverage = matched / len(terms)

        return {
            "coverage": round(coverage, 3),
            "gap": round(1.0 - coverage, 3),
            "supported_aspects": [],
            "missing_aspects": [],
            "conflicts": [],
            "method": "lexical fallback"
        }

    if not evidence or not evidence.strip():
        return {
            "coverage": 0.0,
            "gap": 1.0,
            "supported_aspects": [],
            "missing_aspects": ["No evidence available"],
            "conflicts": [],
            "method": "no evidence"
        }

    prompt = f"""
You are an academic research evidence assessment system.

RESEARCH QUESTION:
{question}

COLLECTED EVIDENCE FROM DIFFERENT SOURCES:
{evidence[:10000]}

TASK 1: EVIDENCE GAP ASSESSMENT

1. Identify the main aspects required to answer the question.
2. Identify aspects supported by the collected evidence.
3. Identify aspects that remain unanswered.
4. Assign a coverage score:
   0.0 = no relevant evidence
   0.25 = very limited evidence
   0.50 = partially answered
   0.75 = mostly answered
   1.0 = comprehensively answered
5. Consider relevance and quality of evidence, not just keywords.

TASK 2: CONTRADICTION DETECTION

1. Compare claims made by different sources.
2. Identify opposing findings about the same subject,
   outcome, population and context.
3. Do not flag unrelated findings as contradictions.
4. Include the source URLs and summaries of both claims.
5. If no genuine potential contradiction exists,
   return an empty conflicts list.
6. Do not decide which source is correct.

Return ONLY valid JSON:

{{
    "coverage": 0.0,
    "supported_aspects": [],
    "missing_aspects": [],
    "conflicts": [
        {{
            "claim_a": "First source claim",
            "source_a": "First source URL",
            "claim_b": "Opposing source claim",
            "source_b": "Second source URL",
            "reason": "Why these claims may contradict"
        }}
    ]
}}
"""

    try:
        response = llm.invoke(prompt)

        content = (
            response.content
            if hasattr(response, "content")
            else str(response)
        )

        match = re.search(r"\{.*\}", content, re.DOTALL)

        if not match:
            return lexical_fallback()

        data = __import__("json").loads(match.group())

        coverage = float(data.get("coverage", 0.0))

        if not 0.0 <= coverage <= 1.0:
            return lexical_fallback()

        supported = data.get("supported_aspects", [])
        missing = data.get("missing_aspects", [])
        conflicts = data.get("conflicts", [])

        if not isinstance(supported, list):
            supported = []

        if not isinstance(missing, list):
            missing = []

        if not isinstance(conflicts, list):
            conflicts = []

        return {
            "coverage": round(coverage, 3),
            "gap": round(1.0 - coverage, 3),
            "supported_aspects": supported,
            "missing_aspects": missing,
            "conflicts": conflicts,
            "method": "LLM semantic assessment"
        }

    except Exception as exc:
        print(f"Evidence-gap assessment fallback: {exc}")
        return lexical_fallback()


def _coverage_for_question(question: str, evidence: str) -> float:
    """
    Backward-compatible wrapper for the existing pipeline.
    """
    assessment = _assess_evidence_gap(question, evidence)
    return assessment["coverage"]


# ---------------- STEP 6: QUESTION ASSESSMENT ----------------
# ---------------- QUESTION ASSESSMENT ----------------

def _assess_question(question, raw_records):

    records = _parse_evidence(raw_records)

    reliability = [
        _source_reliability(record["url"], record["evidence"])
        for record in records
    ]

    semantic = _semantic_assessment(question, records)

    mean_reliability = (
        sum(item[0] for item in reliability) / len(reliability)
        if reliability else 0.0
    )

    return {
        "coverage": semantic["coverage"],
        "gap": round(1.0 - semantic["coverage"], 3),
        "sources": len(records),
        "reliability": round(mean_reliability, 3),

        "source_details": [
            {
                "url": record["url"],
                "score": reliability[i][0],
                "basis": reliability[i][1]
            }
            for i, record in enumerate(records)
        ],

        "supported_aspects": semantic["supported_aspects"],
        "contradiction_flags": semantic["conflicts"],
        "assessment_method": semantic["method"],

        "status": (
            "provisionally covered"
            if semantic["coverage"] >= 0.8
            else "evidence gap"
        )
    }
def _semantic_assessment(question, records):
    """
    Assess evidence coverage and detect contradictions
    across collected research sources.
    """

    evidence_parts = []

    for record in records:
        if not isinstance(record, dict):
            continue

        text = (
            record.get("evidence", "")
            or record.get("reader_output", "")
        )

        if text:
            url = record.get("url", "Unknown source")

            evidence_parts.append(
                f"SOURCE URL: {url}\n"
                f"EVIDENCE: {text}"
            )

    combined_evidence = "\n\n".join(evidence_parts)

    assessment = _assess_evidence_gap(
        question,
        combined_evidence
    )

    return {
        "coverage": assessment["coverage"],
        "supported_aspects": assessment["supported_aspects"],
        "missing_aspects": assessment["missing_aspects"],
        "conflicts": assessment.get("conflicts", []),
        "method": assessment["method"]
    }

    


# ---------------- STEP 7: SEARCH UTILITY ----------------

def _utility_score(assessment, estimated_cost=1.0):

    gap = assessment["gap"]

    reliability_deficit = (
        1.0 - assessment["reliability"]
    )

    conflict_signal = min(
        len(assessment["contradiction_flags"]) * 0.15,
        0.30
    )

    utility = (
        gap
        * (
            0.65
            + 0.25 * reliability_deficit
            + conflict_signal
        )
        / max(estimated_cost, 0.01)
    )

    return round(utility, 4)


# ---------------- STEP 8: FORMAT SOURCES ----------------

def _format_successful_sources(raw_records):

    formatted = []

    for record in _parse_evidence(raw_records):

        formatted.append(
            "SOURCE RECORD:\n"
            f"SOURCE URL: {record['url']}\n"
            "SCRAPING STATUS: Successful\n"
            f"EVIDENCE:\n{record['evidence']}\n"
            "LIMITATIONS: Automated assessment; consult original source."
        )

    return "\n\n".join(formatted)


# ---------------- MAIN AEGRA ALGORITHM ----------------

def run_research_pipeline(topic):

    started = time.time()

    search_agent = build_search_agent()
    reader_agent = build_reader_agent()

    questions = decompose_research_topic(topic)

    # Separate evidence ledger for each question.
    question_records = {
        question: []
        for question in questions
    }

    ledger = {
        question: _assess_question(question, [])
        for question in questions
    }

    budget = {
        "pages": 0,
        "max_pages": MAX_TOTAL_PAGES
    }

    seen_urls = set()

    search_logs = []
    retrieved = []
    decisions = []

    # PHASE 1: Initial retrieval for every research question.

    for question in questions:

        if budget["pages"] >= budget["max_pages"]:
            break

        query = (
            "Find high-quality, directly relevant research evidence "
            "answering: " + question
        )

        search_text, records = _retrieve(
            query,
            search_agent,
            reader_agent,
            seen_urls,
            budget
        )

        search_logs.append(
            f"QUERY: {question}\n{search_text}"
        )

        retrieved.extend(records)

        # Important: evidence belongs to its own question.
        question_records[question].extend(records)

        ledger[question] = _assess_question(
            question,
            question_records[question]
        )

    # PHASE 2: Adaptive evidence-gap retrieval.

    for round_no in range(1, MAX_TARGETED_ROUNDS + 1):

        if budget["pages"] >= budget["max_pages"]:

            decisions.append({
                "round": round_no,
                "decision": "stop",
                "reason": "page budget exhausted"
            })

            break

        utilities = {
            question: _utility_score(assessment)
            for question, assessment in ledger.items()
        }

        target = max(utilities, key=utilities.get)
        utility = utilities[target]

        if (
            ledger[target]["gap"] <= STOP_GAP_THRESHOLD
            or utility < MIN_UTILITY_THRESHOLD
        ):

            decisions.append({
                "round": round_no,
                "decision": "stop",
                "reason": "gap/utility threshold reached",
                "target": target,
                "utility": utility
            })

            break

        before = ledger[target]

        query = (
            "Find additional independent, high-quality evidence "
            "specifically answering this unresolved question. "
            "Prioritise primary research, systematic reviews, "
            "official guidance and corroborating evidence. "
            "Address this evidence gap: " + target
        )

        search_text, records = _retrieve(
            query,
            search_agent,
            reader_agent,
            seen_urls,
            budget
        )

        search_logs.append(
            f"TARGETED ROUND {round_no}: {target}\n{search_text}"
        )

        retrieved.extend(records)
        question_records[target].extend(records)

        after = _assess_question(
            target,
            question_records[target]
        )

        ledger[target] = after

        if not records:
            decisions.append({
                "round": round_no,
                "decision": "stop",
                "reason": "no new evidence retrieved",
                "target": target,
                "utility": utility,
                "gap": after["gap"]
            })
            break

        decisions.append({
            "round": round_no,
            "decision": "targeted_search",
            "target": target,
            "utility": utility,
            "gap_before": before["gap"],
            "gap_after": after["gap"],
            "reliability_before": before["reliability"],
            "reliability_after": after["reliability"],
            "new_pages": len(records),
            "pages_total": budget["pages"]
        })

    

    



    # PHASE 3: Prepare research state.

    successful = _format_successful_sources(retrieved)

    state = {
        "topic": topic,
        "research_questions": questions,
        "evidence_ledger": ledger,
        "retrieval_log": decisions,
        "retrieval_pages": budget["pages"],
        "search_results": "\n\n".join(search_logs),
        "scraped_content": successful,

        "question_coverage": round(
            sum(x["coverage"] for x in ledger.values())
            / max(1, len(ledger)),
            3
        ),

        "mean_evidence_reliability": round(
            sum(x["reliability"] for x in ledger.values())
            / max(1, len(ledger)),
            3
        ),

        "possible_contradictions": {
            question: assessment["contradiction_flags"]
            for question, assessment in ledger.items()
            if assessment["contradiction_flags"]
        },

        "algorithm": "AEGRA-v2"
    }

    # PHASE 4: Existing report workflow.

    if not successful:

        state.update({
            "original_report": "",
            "verification": "No successfully scraped source evidence.",
            "critic_feedback": "Not run",
            "final_report": "",
            "status": "Failed: No successful sources"
        })

    else:

        state["original_report"] = writer_chain.invoke({
            "topic": topic,
            "research": successful
        })

        state["verification"] = verification_chain({
            "report": state["original_report"],
            "research": successful
        })

        try:

            state["critic_feedback"] = critic_chain.invoke({
                "report": state["original_report"],
                "verification": state["verification"]
            })

            marker = "IMPROVED RESEARCH REPORT:"
            critic = state["critic_feedback"]

            state["final_report"] = (
                critic.split(marker, 1)[1].strip()
                if marker in critic
                else state["original_report"]
            )

            state["status"] = "Success"

        except Exception as exc:

            state["critic_feedback"] = (
                f"ERROR: Critic Agent failed: {exc}"
            )

            state["final_report"] = state["original_report"]
            state["status"] = "Completed with critic error"

    # Backward compatibility with existing application keys.

    state["feedback"] = state.get("critic_feedback", "")
    state["report"] = state.get("final_report", "")

    state["execution_time_seconds"] = round(
        time.time() - started, 2
    )

    return state


# ---------------- DIRECT EXECUTION ----------------

if __name__ == "__main__":

    topic = input("\nEnter a research topic: ")

    result = run_research_pipeline(topic)

    print("\nStatus:", result["status"])
    print("Coverage:", result["question_coverage"])

    print(
        "Mean source reliability:",
        result["mean_evidence_reliability"]
    )

    print("Pages retrieved:", result["retrieval_pages"])

    print(
        "Execution time:",
        result["execution_time_seconds"],
        "seconds"
    )
