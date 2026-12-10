"""AmbigDocs: the paper's own baseline, its "gold only" prompt.

The instruction and the layout are those of the authors' code (src/eval/qa.py, chat-model
form): the instruction as the system message, then the question, one "Context: title |
text" line per document, and "Answer:". Greedy decoding with up to 300 new tokens, as
there; the repetition penalty is the one every method here uses. Data and score are in
`src/ambigdocs.py`, resuming in `src/ramdocs.py`.

    python -m src.benchmark_ambigdocs_baseline [--backend hf] [--shuffle]
"""
import hashlib

from src import ramdocs

INSTRUCTION = "Answer for the given question using only the provided context."
DECODING = {"temperature": 0, "max_tokens": 300, "extra_body": {"repetition_penalty": 1.05}}


def answer(llm, row):
    user = f"Question: {row['question']}\n" + "".join(f"Context: {d['text']}\n" for d in row["documents"]) + "Answer:"
    reply = llm.call([{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": user}], **DECODING)
    return {"output": reply["text"], "calls": 1, "prompt_tokens": reply["prompt_tokens"],
            "completion_tokens": reply["completion_tokens"],
            "capped": int(reply["finish_reason"] == "length")}


def method():
    """The run's name, title, answer function and fingerprint, as `ramdocs.main` takes them."""
    return ("baseline", "the paper's prompt", answer,
            {"prompt_sha256": hashlib.sha256(INSTRUCTION.encode()).hexdigest(), "decoding": DECODING})


if __name__ == "__main__":
    parser = ramdocs.parser("the AmbigDocs prompt")
    args = parser.parse_args()
    if args.data != "ramdocs":
        parser.error("this baseline runs on AmbigDocs only; --data does not apply")
    ramdocs.main(*method(), args.backend, args.shuffle, "ambigdocs")
