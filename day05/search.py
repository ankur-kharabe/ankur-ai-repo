"""Day 5: ask the handbook a question and see what each search method finds.

Run from the course folder:
    python day05/search.py "Do they have to give me food while I wait?"
    python day05/search.py "SOP-BG-07" --k 5
    python day05/search.py "food while waiting" --mock      # no model download: hash mock
Prints the top k of all three methods side by side, with scores.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import retrieval as R  # noqa: E402


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print('usage: python day05/search.py "your question" [--k 3] [--mock]')
        return
    query = args[0]
    k = int(sys.argv[sys.argv.index("--k") + 1]) if "--k" in sys.argv else 3
    s = R.Searcher()
    titles = {p["id"]: p["title"] for p in s.passages}
    bm = dict(zip(s.ids, s.bm25.scores(query)))
    vec = dict(zip(s.ids, s.vector_scores(query)))
    print(f"Question: {query}\nEmbedder: {s.embedder.name}\n")
    for mode in ("bm25", "vector", "hybrid"):
        print(f"{mode.upper():7}")
        for pos, d in enumerate(s.search(query, mode, k), start=1):
            print(f"  {pos}. {d:4} bm25={bm[d]:5.2f}  cos={vec[d]:.3f}  {titles[d]}")
    print("\nTokens BM25 searched for:", R.tokenize(query))


if __name__ == "__main__":
    main()
