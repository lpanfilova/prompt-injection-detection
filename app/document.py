"""Split a page into lines and decide which of them to mark."""

MAX_LINE_CHARS = 1500  # line clipping used by the line models


def page_lines(text):
    """Split a page into lines, dropping trailing blank ones."""
    lines = text.replace("\r\n", "\n").split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def mark_lines(lines, report, threshold, detected):
    """Choose which line numbers to highlight, as {number: (kind, score)}.

    ``report`` holds (line, score) pairs, highest first. A flagged page marks
    every line at or above the threshold as ``hit``. Otherwise the closest
    candidates are marked ``near`` so the viewer can see what was weighed.
    """
    over = {line: score for line, score in report if score >= threshold}
    if detected and over:
        chosen, kind = over, "hit"
    else:
        count = 3 if detected else 1
        chosen, kind = over or dict(report[:count]), "near"
    marks = {}
    for number, raw in enumerate(lines, 1):
        key = raw.strip()[:MAX_LINE_CHARS]
        if key in chosen:
            marks[number] = (kind, chosen[key])
    return marks
