"""
Section-aware chunking.

1. Split the text at the document's own headings (AB-PMJAY, AAM, PM-ABHIM, ABDM, NHM ...).
2. Merge sections under MIN_WORDS into the next section.
3. Split sections over MAX_WORDS at line breaks.
Every chunk is about one topic and is 200-500 words long.
"""

MIN_WORDS, MAX_WORDS = 200, 500

# (level, heading) in document order. 1 = main section, 2 = sub-section.
HEADINGS = [
    (1, "Towards Universal Health Coverage"),
    (1, "Ayushman Bharat: Universal Health Coverage for Every Citizen"),
    (2, "Pillar 1: Public Health Insurance Through Ayushman Bharat – Pradhan Mantri Jan Aarogya Yojana (AB-PMJAY)"),
    (2, "Ayushman App"),
    (2, "A Second Chance at Life"),
    (2, "Pillar 2: Primary Care Through Ayushman Arogya Mandirs (AAM)"),
    (2, "Improving Public Health at the Grassroot Level"),
    (2, "Pillar 3: Pandemic Preparedness Through PM-ABHIM"),
    (2, "Pillar 4: Digital Health Ecosystem Through Ayushman Bharat Digital Mission (ABDM)"),
    (1, "National Health Mission: Targeting Myriad Ailments and Diseases"),
    (2, "Maternal and Child Healthcare under National Health Mission"),
    (2, "Community Health Workers Ensure Safe Institutional Births"),
    (2, "Mission Indradhanush"),
    (2, "U-WIN"),
    (1, "Eliminating Communicable Diseases"),
    (2, "Tuberculosis"),
    (2, "Malaria"),
    (2, "Other Communicable Diseases"),
    (1, "COVID-19 and Pandemic Response"),
    (1, "Prevention and Treatment of Non-Communicable Diseases"),
    (2, "Early Detection and Screening"),
    (2, "Treatment and Care"),
    (2, "Cancer Care"),
    (2, "Kidney Disease and Dialysis"),
    (2, "Prevention: Reducing NCD Risk Factors"),
    (2, "Eat Right India"),
    (2, "Fit India"),
    (2, "Tobacco Control"),
    (1, "Providing Affordable Medicines and Emergency Transport"),
    (2, "Free Diagnostics Initiative"),
    (1, "Reaching People Where They Are: Digital and Last-Mile Health Services"),
    (2, "eSanjeevani: National Telemedicine Service"),
    (2, "Tele-MANAS: Mental Health on the Phone"),
    (2, "i-DRONE for Medicine Delivery"),
    (1, "Transforming Healthcare Delivery Through Artificial Intelligence"),
    (1, "Medical Education and Workforce"),
    (1, "Alternative Healthcare"),
    (1, "Towards a Viksit Bharat 2047"),
]
STOP_AT = "References"  # everything after this is a list of links


def _is_heading(line: str, heading: str) -> bool:
    """The line is the heading, or the first line of a heading that wraps onto two lines."""
    return line == heading or (len(line) >= 25 and heading.startswith(line))


def split_sections(lines: list[str]) -> list[dict]:
    sections = [{"level": 1, "title": "Introduction", "lines": []}]
    queue = list(HEADINGS)  # headings come in order, so only look for the next one
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(STOP_AT) and len(line) < 20:
            break
        if queue and _is_heading(line, queue[0][1]):
            level, title = queue.pop(0)
            joined = line  # skip the wrapped second line of a long heading
            while joined != title and i + 1 < len(lines) and title.startswith(joined + " " + lines[i + 1]):
                i += 1
                joined += " " + lines[i]
            sections.append({"level": level, "title": title, "lines": []})
        else:
            sections[-1]["lines"].append(line)
        i += 1

    if queue:
        print(f"WARNING: {len(queue)} headings not found, first missing: {queue[0][1]!r}")

    parent = None
    for s in sections:
        if s["level"] == 1:
            parent = s["title"]
        s["parent"] = parent
    return sections


def _words(lines: list[str]) -> int:
    return sum(len(line.split()) for line in lines)


def create_chunks(lines: list[str]) -> list[dict]:
    sections = split_sections(lines)

    # 1) merge small sections forward
    groups, cur = [], None
    for s in sections:
        if cur is None:
            cur = {"parent": s["parent"], "titles": [], "lines": []}
        cur["titles"].append(s["title"])
        cur["lines"] += s["lines"]
        if _words(cur["lines"]) >= MIN_WORDS:
            groups.append(cur)
            cur = None
    if cur:  # small leftover at the end -> add to the last chunk
        groups[-1]["titles"] += cur["titles"]
        groups[-1]["lines"] += cur["lines"]

    # 2) split big groups and build the final chunks
    chunks = []
    for g in groups:
        parts, part = [], []
        for line in g["lines"]:
            if part and _words(part + [line]) > MAX_WORDS:
                parts.append(part)
                part = []
            part.append(line)
        parts.append(part)

        subs = [t for t in g["titles"] if t != g["parent"]]
        title = g["parent"] + (" > " + ", ".join(subs) if subs else "")
        for n, p in enumerate(parts, 1):
            text = "\n".join(p)
            chunks.append({
                "chunk_id": len(chunks) + 1,
                "title": title if len(parts) == 1 else f"{title} (part {n})",
                "text": text,
                "words": len(text.split()),
            })
    return chunks
