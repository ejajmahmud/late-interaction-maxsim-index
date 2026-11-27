"""CLI for Late-Interaction MaxSim Index."""
import argparse
import json
from .core import MaxSimIndex


def main() -> None:
    parser = argparse.ArgumentParser(description="Search passages with MaxSim late interaction")
    parser.add_argument("--docs", required=True, help="JSON dict of doc_id -> text")
    parser.add_argument("--query", required=True, help="Search query string")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    with open(args.docs, "r", encoding="utf-8") as handle:
        corpus = json.load(handle)
    idx = MaxSimIndex()
    for doc_id, text in corpus.items():
        idx.add_document(doc_id, text)
    for hit in idx.search(args.query, top_k=args.top_k):
        print(f"{hit.doc_id}: score={hit.score:.4f} matches={hit.token_matches}")


if __name__ == "__main__":
    main()
