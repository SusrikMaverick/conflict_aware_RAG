"""Our AmbigDocs outputs in the input format of the authors' scorer, to check that the score
reimplemented in `src/ambigdocs.py` gives the same numbers.

The authors' scorer (github.com/lilys012/AmbigDocs, commit f5770c0, src/eval/eval.py; a
copy is in benchmarks/AmbigDocs/reference/) reads ../../exp/eval/test_m<mode>_<model>.json
and prints "R" (answer recall), "Entity" (entity recall), "EWR" (entity-answer recall, the
paper's EAR, with the share of each answer category; "failure" is "no answer") and "KP".
It then turns to Disambig-F1, which needs a separate reader's predictions; it stops there
with a missing-file error, after everything above is printed.

Each question is exported with the documents the method was shown, as "docs" and as
"documents" (the ones scored), so the authors' scorer scores exactly what was shown (the
one deliberate difference described in `src/ambigdocs.py`). For each finished run this
writes the file and prints our own numbers in the scorer's format, for a line-by-line
comparison.

    python -m src.export_ambigdocs
    cd runs/ambigdocs-official/scorer/run && python ../../../../benchmarks/AmbigDocs/reference/eval.py 0 <run name>

The scorer needs `nltk` (with `python -m nltk.downloader stopwords`) and `rouge-score`.
"""
import json

from src import ambigdocs, ramdocs

OUT = ramdocs.ROOT / "runs" / "ambigdocs-official"
NAMES = ["baseline", "pipeline-forced", "pipeline-forced-verify-entities"]  # runs to export, if finished


def passage(document):
    """A document's text without the "title | " every method was shown in front of it."""
    head = f"{document['title']} | "
    return document["text"][len(head):] if document["text"].startswith(head) else document["text"]


def main():
    rows, _ = ramdocs.load("ambigdocs")
    (OUT / "exp" / "eval").mkdir(parents=True, exist_ok=True)
    (OUT / "scorer" / "run").mkdir(parents=True, exist_ok=True)  # the scorer's paths are relative to here
    for name in NAMES:
        path = ramdocs.run_path(name, "vllm", data="ambigdocs")
        _, answers = ramdocs.read_run(path)
        if len(answers) < len(rows):
            print(f"{name}: not finished ({len(answers)}/{len(rows)}), skipped")
            continue
        shown = [[{"title": d["title"], "text": passage(d), "answer": d["answer"]} for d in row["documents"]]
                 for row in rows]
        test = [{"question": row["question"], "gen_answer": answers[i]["output"],
                 "ambiguous_entity": row["ambiguous_entity"], "docs": shown[i], "documents": shown[i]}
                for i, row in enumerate(rows)]
        target = OUT / "exp" / "eval" / f"test_m0_{name}.json"
        target.write_text(json.dumps(test, ensure_ascii=False), encoding="utf-8")

        scores = [ambigdocs.score(answers[i]["output"], row) for i, row in enumerate(rows)]
        n = len(scores)
        mean = lambda key: round(sum(s[key] for s in scores) / n, 3)
        share = lambda category: round(sum(s["category"] == category for s in scores) / n, 3)
        print(f"\n{name}: wrote {target.relative_to(ramdocs.ROOT)}. Our score, in the authors' format:")
        print("R", {"score": mean("answer_recall")})
        print("Entity", {"score": mean("entity_recall")})
        print("EWR", {"score": mean("ear"), "complete": share("complete"), "partial": share("partial"),
                      "ambiguous": share("ambiguous"), "merged": share("merged"), "failure": share("no answer")})


if __name__ == "__main__":
    main()
