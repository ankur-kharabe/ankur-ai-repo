"""Day 6: chunking. How a long document becomes the rows your retriever searches.

Day 5's handbook was already cut into 19 short passages by hand. Real binders are not: a 300-page
policy PDF has chapters, sections, tables and paragraphs of every length. Chunking is the step that
turns it into search rows, and it decides what the retriever CAN find.

Data-engineering view: chunking is file sizing and partitioning for search.
  too big    one chunk holds five rules: it matches everything a little, and the model gets noise
  too small  a rule is cut in half: the amount sits in one chunk, the condition in the next
  by section the natural partition key: one rule per chunk, with its section path as a column

Two strategies here:
  chunk_fixed(md, size, overlap)        every `size` words, ignoring headings (the naive baseline)
  chunk_by_section(md, max_words, ...)  one chunk per numbered section; long sections are split on
                                        sentence ends, with `overlap` words carried into the next chunk
Every chunk gets an id you can cite (BW-3.2#1 = section 3.2, part 1), the section path as its title,
and the binder version, like lineage columns on a silver table.
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
BINDER = HERE / "binder.md"


def read_binder(path=BINDER):
    return Path(path).read_text(encoding="utf-8")


def binder_version(md):
    m = re.search(r"^Version (\S+)", md, flags=re.M)
    return m.group(1) if m else "unknown"


def parse_sections(md):
    """'## 3 Care during waits' starts a chapter, '### 3.2 Meal vouchers ...' a section.
    Returns one dict per section: num, chapter, title, path, text (paragraph lines joined)."""
    sections, chapter, current = [], "", None
    for line in md.splitlines():
        h2 = re.match(r"^## (\d+) (.+)$", line)
        h3 = re.match(r"^### (\d+\.\d+) (.+)$", line)
        if h2:
            chapter, current = h2.group(2).strip(), None
        elif h3:
            current = {"num": h3.group(1), "chapter": chapter, "title": h3.group(2).strip(), "text": ""}
            current["path"] = f"{chapter} > {current['num']} {current['title']}"
            sections.append(current)
        elif current is not None and line.strip():
            current["text"] += (" " if current["text"] else "") + line.strip()
    return sections


def split_sentences(text):
    """Split after . ! or ? followed by a space and a capital letter or a digit.
    Keeps '1,500 km.' and 'EUR 12.' inside their sentence."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text.strip())
    return [p for p in parts if p]


def words(text):
    return text.split()


def chunk_by_section(md, max_words=120, overlap=20):
    """One chunk per section; a section longer than max_words is split on sentence ends into parts.
    The last `overlap` words of a part are repeated at the start of the next one, so a condition
    that spans the cut is still readable in both parts (like an overlapping window for late events)."""
    if overlap >= max_words:
        raise ValueError("overlap must be smaller than max_words")
    version = binder_version(md)
    chunks = []
    for s in parse_sections(md):
        parts, current = [], []
        for sentence in split_sentences(s["text"]):
            n = len(words(sentence))
            if current and len(current) + n > max_words:
                parts.append(current)
                current = current[-overlap:] if overlap else []
            current = current + words(sentence)
        if current:
            parts.append(current)
        for i, part in enumerate(parts, start=1):
            chunks.append({
                "id": f"BW-{s['num']}#{i}",
                "section": s["num"],
                "title": s["path"],
                "text": " ".join(part),
                "version": version,
            })
    return chunks


def chunk_fixed(md, size=80, overlap=0):
    """The naive baseline: strip the headings' markup, then cut every `size` words, whatever they say.
    Chunk ids are FX-001, FX-002...; 'section' is the section where the chunk STARTS (for scoring)."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    version = binder_version(md)
    tokens, owner = [], []  # every word, and the section number it belongs to
    for s in parse_sections(md):
        for w in words(s["title"] + ". " + s["text"]):
            tokens.append(w)
            owner.append(s["num"])
    chunks, start, n = [], 0, 1
    while start < len(tokens):
        piece = tokens[start:start + size]
        chunks.append({"id": f"FX-{n:03d}", "section": owner[start], "title": f"words {start + 1}-{start + len(piece)}",
                       "text": " ".join(piece), "version": version,
                       "sections": sorted(set(owner[start:start + size]))})
        n += 1
        start += size - overlap
    return chunks


def make_chunks(strategy="section", **kw):
    md = read_binder()
    if strategy == "section":
        return chunk_by_section(md, **kw)
    if strategy == "fixed":
        return chunk_fixed(md, **kw)
    raise ValueError(f"unknown chunking strategy: {strategy} (use section or fixed)")


def describe(chunks):
    sizes = [len(words(c["text"])) for c in chunks]
    return {"chunks": len(chunks), "min_words": min(sizes), "max_words": max(sizes),
            "mean_words": round(sum(sizes) / len(sizes), 1)}


if __name__ == "__main__":
    import sys
    strategy = sys.argv[1] if len(sys.argv) > 1 else "section"
    cs = make_chunks(strategy)
    print(f"Binder version {cs[0]['version']}   strategy: {strategy}   {describe(cs)}\n")
    for c in cs:
        print(f"{c['id']:10} {len(words(c['text'])):4} words  {c['title']}")
