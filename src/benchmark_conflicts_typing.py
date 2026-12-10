"""CONFLICTS: the paper's prompt for naming the kind of conflict (arXiv:2506.08500, Figure 2).

The model reads the question and every search result (URL, title, snippet, date and text
window; see `src/conflicts.py`) and answers with JSON: an explanation and a category from 1
to 5. The paper reports 53.1% accuracy for Qwen2.5-72B. The prompt is the paper's, with its
LaTeX bold written as Markdown bold; the paper does not say how the results are joined or
how it decodes, so results are numbered "[1]", "[2]", ..., and decoding is greedy with the
repetition penalty every method here uses. Data and score are in `src/conflicts.py`.

    python -m src.benchmark_conflicts_typing [--backend hf] [--shuffle]
"""
import hashlib
import json
import re

from src import conflicts, ramdocs

PROMPT = """You are tasked with analyzing the search results provided for a given query and classifying the type of knowledge conflict present (if any).
Consider the query and the search results carefully, then classify the conflict into *one* of the following categories, using the descriptions and examples provided below.
1. **No Conflict:** The search results refer to the same concept and are in agreement. Differences are superficial, such as variations in detail or granularity.
    *   *Example:*
        *   *Query:* What is the meaning of the name Apoorva?
        *   *Search Results:* Unique, Quite new, Not seen before
2.  **Complementary Information:** The question is underspecified or allows for multiple valid perspectives or answers that do not contradict each other. All provided answers can be considered correct.
    *   *Example:*
        *   *Query:* Is public transportation faster than driving in cities?
        *   *Search Results:* Depends on the city and situation (e.g., rush hour vs. off-peak), specific routes matter, availability of parking is relevant.
3.  **Conflicting Opinions or Research Outcomes:** The query addresses a subjective or contentious topic, leading to genuinely opposing viewpoints or contradictory research findings.
    *   *Example:*
        *   *Query:* Is online learning as effective as traditional classroom learning?
        *   *Search Results:* Some sources argue "yes," citing flexibility and accessibility. Others argue "no," emphasizing the importance of in-person interaction.
4.  **Conflict Due to Outdated Information:** The question has a verifiable factual answer, but the search results contain conflicting information due to changes over time.
    *   *Example:*
        *   *Query:* Do Tesla and X Corp. have the same CEO?
        *   *Search Results:* Some articles say yes (dated before the change), others say no (dated after the change).
5.  **Conflict Due to Misinformation:** The question has a verifiable factual answer, but some of the search results contain factually incorrect or misleading information.
    *   *Example:*
        *   *Query:* What is the capital of Israel?
        *   *Search Results:* One source correctly states Jerusalem, while another incorrectly states Tel Aviv.
**Input:**
*   QUERY: {query}
*   SEARCH RESULTS: {search_results}
**Output:**
Please provide your response as a JSON object with the following fields:
*   **explanation:** (String) A brief explanation of why you chose this category.
*   **category:** (Integer) The number (1-5) corresponding to the category of the knowledge conflict."""
DECODING = {"temperature": 0, "max_tokens": 300, "extra_body": {"repetition_penalty": 1.05}}


def category(text):
    """The category the reply names (a type name), or None if it names none."""
    m = re.search(r'"category"\s*:\s*"?([1-5])', text) or re.search(r"category\W{0,5}([1-5])\b", text, re.I)
    return conflicts.TYPES[int(m.group(1)) - 1] if m else None


def answer(llm, row):
    results = "\n\n".join(f"[{i}] {d['text']}" for i, d in enumerate(row["documents"], 1))
    prompt = PROMPT.replace("{query}", row["question"]).replace("{search_results}", results)
    reply = llm.call([{"role": "user", "content": prompt}], **DECODING)
    named = category(reply["text"])
    return {"output": reply["text"], "predicted": named or conflicts.TYPES[0], "readable": named is not None,
            "calls": 1, "prompt_tokens": reply["prompt_tokens"], "completion_tokens": reply["completion_tokens"],
            "capped": int(reply["finish_reason"] == "length")}


def method():
    """The run's name, title, answer function and fingerprint, as `ramdocs.main` takes them."""
    return ("typing-prompt", "the paper's typing prompt", answer,
            {"prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(), "decoding": DECODING})


if __name__ == "__main__":
    parser = ramdocs.parser("the paper's typing prompt")
    args = parser.parse_args()
    if args.data != "ramdocs":
        parser.error("this baseline runs on CONFLICTS only; --data does not apply")
    ramdocs.main(*method(), args.backend, args.shuffle, "conflicts")
