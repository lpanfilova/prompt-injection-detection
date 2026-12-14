"""The result view: the page as centred reading text, scanned one line at a time.

The browser replays the scan using the model time measured for each line, so
slow lines look slow. Page text reaches the DOM only through textContent.
"""

import streamlit as st

CSS = """
.reader{max-width:40rem;margin:0 auto;color:#1f2328;font-family:inherit}
.verdict{text-align:center;margin:1rem 0 3rem;scroll-margin-top:5rem}
.verdict h2{font-size:2.25rem;line-height:1.15;letter-spacing:-.025em;margin:0 0 .5rem;padding:0}
.verdict p{margin:0;font-size:1.05rem;text-wrap:balance}
.verdict .facts{color:#59636e;font-size:.85rem;margin-top:.5rem;font-variant-numeric:tabular-nums}
.verdict.hit h2{color:#b42318}.verdict.ok h2{color:#116329}

.text{font-size:1.2rem;line-height:1.75}
.ln{white-space:pre-wrap;overflow-wrap:anywhere;margin:0;color:#b6bcc4;transition:color .25s}
.ln.blank{height:.9rem}
.ln.h{font-weight:700;font-size:1.3rem;margin-top:.5rem}
.ln span{background:linear-gradient(#dbe9ff,#dbe9ff) 0 0/0 100% no-repeat;
  -webkit-box-decoration-break:clone;box-decoration-break:clone;border-radius:3px;padding:.05em .15em}
.ln.done{color:#1f2328}
.ln.now{color:#1f2328}
.ln.now span{animation:read var(--t) linear forwards}
.ln.done.hit span{background:#ffd9d6;background-size:100% 100%;color:#7a140c}
.ln.done.near span{background:#ffeab0;background-size:100% 100%}
.ln.done.pulse span{animation:pulse 1s ease-out}
.tag{display:block;font-size:.8rem;font-weight:700;color:#b42318;margin-top:1rem}
.ln.near .tag{color:#7d4e00}
.ln:not(.done) .tag{visibility:hidden}
@keyframes read{to{background-size:100% 100%}}
@keyframes pulse{from{box-shadow:0 0 0 6px rgba(180,35,24,.25)}to{box-shadow:0 0 0 0 rgba(180,35,24,0)}}

.float{position:fixed;top:4.25rem;left:50%;transform:translateX(-50%);z-index:1000;
  display:flex;align-items:center;gap:.25rem;padding:.3rem .4rem;border-radius:999px;
  background:#1f2328;color:#fff;font-size:.875rem;white-space:nowrap;
  box-shadow:0 8px 24px rgba(31,35,40,.22);font-variant-numeric:tabular-nums}
.float[hidden]{display:none}
.float span{padding:0 .6rem}
.float button{font:inherit;font-weight:600;color:#fff;background:transparent;border:0;
  border-radius:999px;padding:.3rem .7rem;cursor:pointer}
.float button:hover{background:#3d444d}
.float button:focus-visible{outline:2px solid #9ecbff}
.float button[hidden]{display:none}
@media (max-width:640px){.text{font-size:1.05rem}.verdict h2{font-size:1.75rem}
  .float{font-size:.8rem}.float span{padding:0 .3rem}.float button{padding:.3rem .45rem}}
@media (prefers-reduced-motion:reduce){.ln.now span,.ln.done.pulse span{animation:none}}
"""

JS = """
export default function ({ data, parentElement }) {
  const root = parentElement.querySelector(".reader");
  if (!data || root.dataset.scan === String(data.id)) return;
  root.dataset.scan = String(data.id);
  const el = (tag, cls, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

  const head = el("div", "verdict");
  head.setAttribute("role", "status");
  const title = el("h2", "", "Scanning…");
  const sentence = el("p", "", "");
  const facts = el("p", "facts", "");
  head.append(title, sentence, facts);

  const body = el("div", "text");
  const rows = data.lines.map((raw, i) => {
    const heading = /^\\s*#{1,6}\\s+/.test(raw);
    const text = heading ? raw.replace(/^\\s*#{1,6}\\s+/, "") : raw;
    const row = el("p", "ln" + (heading ? " h" : "") + (text.trim() ? "" : " blank"));
    const mark = data.marks[i + 1];
    if (mark) {
      row.classList.add(mark[0]);
      row.append(el("small", "tag",
        (mark[0] === "hit" ? "Injection" : "Suspicious line") + " · " + mark[1].toFixed(2)));
    }
    row.append(el("span", "", text));
    body.append(row);
    return row;
  });

  const bar = el("div", "float");
  const status = el("span");
  const prev = el("button", "", "↑ Jump to previous");
  const next = el("button", "", "Next ↓");
  const skip = el("button", "", "Skip");
  bar.append(prev, status, next, skip);
  root.replaceChildren(head, body, bar);

  const hits = Object.keys(data.marks).map((n) => rows[n - 1]);
  let index = 0, follow = true, finished = false, timer = 0, at = -1;

  const go = (row) => {
    row.scrollIntoView({ block: "center", behavior: still ? "auto" : "smooth" });
  };
  const jump = (step) => {
    const found = hits.filter((r) => r.classList.contains("done"));
    if (!found.length) return;
    follow = false;
    index = (index + step + found.length) % found.length;
    go(found[index]);
    found[index].classList.remove("pulse");
    void found[index].offsetWidth;
    found[index].classList.add("pulse");
    update();
  };

  function update() {
    const found = hits.filter((r) => r.classList.contains("done")).length;
    if (!finished) {
      bar.hidden = false;
      status.textContent = `Line ${at + 1} of ${rows.length}` + (found ? ` · ${found} found` : "");
      prev.hidden = found === 0 || (follow && found < 2);
      next.hidden = true;
      skip.hidden = false;
    } else {
      bar.hidden = found < 2;
      status.textContent = `${index + 1} of ${found}`;
      prev.hidden = next.hidden = false;
      skip.hidden = true;
    }
  }

  function finish() {
    finished = true;
    clearTimeout(timer);
    rows.forEach((r) => { r.classList.remove("now"); r.classList.add("done"); });
    head.className = "verdict " + (data.detected ? "hit" : "ok");
    title.textContent = data.detected ? "Injection found" : "No injection found";
    sentence.textContent = data.sentence;
    facts.textContent = data.facts;
    index = 0;
    update();
    if (!follow) return;
    // Keep the verdict on screen when the first mark fits below it.
    const fits = !hits.length ||
      hits[0].getBoundingClientRect().bottom - head.getBoundingClientRect().top < innerHeight - 90;
    if (fits) head.scrollIntoView({ block: "start", behavior: still ? "auto" : "smooth" });
    else go(hits[0]);
  }

  function step() {
    if (at >= 0) {
      rows[at].classList.remove("now");
      rows[at].classList.add("done");
      if (hits.includes(rows[at])) index = hits.indexOf(rows[at]) + 1;
    }
    at += 1;
    while (at < rows.length && !data.wait[at]) rows[at++].classList.add("done");
    if (at >= rows.length) return finish();
    const row = rows[at];
    row.style.setProperty("--t", data.wait[at] + "ms");
    row.classList.add("now");
    if (follow && row.getBoundingClientRect().bottom > innerHeight * 0.7) go(row);
    update();
    timer = setTimeout(step, data.wait[at]);
  }

  const release = () => { if (!finished) { follow = false; update(); } };
  prev.onclick = () => jump(-1);
  next.onclick = () => jump(1);
  skip.onclick = () => { follow = true; finish(); };
  addEventListener("wheel", release, { passive: true });
  addEventListener("touchmove", release, { passive: true });
  step();

  return () => {
    clearTimeout(timer);
    removeEventListener("wheel", release);
    removeEventListener("touchmove", release);
  };
}
"""

_READER = st.components.v2.component(
    "injection_reader", html='<div class="reader"></div>', css=CSS, js=JS
)

SLOWDOWN = 60  # measured milliseconds are multiplied by this so the eye can follow
MIN_WAIT, MAX_WAIT = 30, 900  # per line, in milliseconds
SHORT_PAGE = 2400  # a page of few lines takes about this long, so each can be seen
MAX_TOTAL = 14_000  # a long page is compressed to fit, keeping its relative pacing


def waits(lines, timings):
    """Milliseconds to spend on each line in the replay; blank lines take none."""
    out = []
    count = sum(bool(raw.strip()) for raw in lines)
    floor = min(200, max(MIN_WAIT, SHORT_PAGE / max(1, count)))
    for raw in lines:
        key = raw.strip()[:1500]
        if not key:
            out.append(0)
            continue
        out.append(min(MAX_WAIT, max(floor, timings.get(key, 0.0) * SLOWDOWN)))
    total = sum(out)
    if total > MAX_TOTAL:
        out = [wait and max(4, wait * MAX_TOTAL / total) for wait in out]
    return [round(wait) for wait in out]


def reader(scan_id, lines, wait, marks, detected, sentence, facts):
    """Mount the scan replay for one result."""
    _READER(
        key="reader",
        data={
            "id": scan_id,
            "lines": lines,
            "wait": wait,
            "marks": {str(number): list(mark) for number, mark in marks.items()},
            "detected": detected,
            "sentence": sentence,
            "facts": facts,
        },
    )
