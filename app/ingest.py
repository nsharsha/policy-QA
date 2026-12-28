"""Parse eCFR XML (41 CFR Part 301, Federal Travel Regulation) into section-level chunks."""
import glob
import json
import os
import re
import xml.etree.ElementTree as ET

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
CHUNKS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "chunks.jsonl")
MAX_WORDS = 220  # sections longer than this are split on paragraph boundaries


def _text(el):
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def parse_sections(raw_dir=RAW_DIR):
    """Yield one dict per regulation section: id, citation, title, part, paragraphs."""
    for path in sorted(glob.glob(os.path.join(raw_dir, "part_*.xml"))):
        root = ET.parse(path).getroot()
        part = root.attrib.get("N", "")
        part_title = _text(root.find("HEAD")) if root.find("HEAD") is not None else part
        for sec in root.iter("DIV8"):
            head = sec.find("HEAD")
            if head is None:
                continue
            title = re.sub(r"^§\s*[\d.\-]+\s*", "", _text(head))
            paras = []
            for child in sec:
                if child.tag in ("P", "NOTE", "TABLE", "DIV"):
                    t = _text(child)
                    if t:
                        paras.append(t)
            if not paras:  # reserved sections have no body
                continue
            sid = sec.attrib["N"]
            yield {"section_id": sid, "citation": f"41 CFR {sid}", "title": title,
                   "part": part, "part_title": part_title, "paragraphs": paras}


def chunk_section(sec):
    """Split a section into chunks of at most ~MAX_WORDS words, never splitting a paragraph."""
    chunks, cur, n = [], [], 0
    for p in sec["paragraphs"]:
        w = len(p.split())
        if cur and n + w > MAX_WORDS:
            chunks.append(cur)
            cur, n = [], 0
        cur.append(p)
        n += w
    if cur:
        chunks.append(cur)
    return [{"chunk_id": f"{sec['section_id']}#{i}", "section_id": sec["section_id"],
             "citation": sec["citation"], "title": sec["title"], "part": sec["part"],
             "text": " ".join(c)} for i, c in enumerate(chunks)]


def build(path=CHUNKS_PATH):
    chunks = [c for s in parse_sections() for c in chunk_section(s)]
    with open(path, "w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    return chunks


def load(path=CHUNKS_PATH):
    if not os.path.exists(path):
        return build(path)
    with open(path) as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    cs = build()
    print(f"{len(cs)} chunks from {len({c['section_id'] for c in cs})} sections -> {CHUNKS_PATH}")
