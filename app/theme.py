"""Shared styling for every page: one stylesheet and one page heading."""

from html import escape

import streamlit as st

CSS = """
<style>
:root{--ink:#1f2328;--muted:#59636e;}
[data-testid="stMainBlockContainer"]{max-width:62rem;padding-top:4.5rem;padding-bottom:6rem}
::selection{background:#b6d7ff}
h1,h2,h3{text-wrap:balance}
.head h1{font-size:2.25rem;line-height:1.15;letter-spacing:-.025em;margin:0 0 .5rem;padding:0}
.head p{color:var(--muted);font-size:1.05rem;max-width:62ch;margin:0 0 .75rem}
.label{font-weight:600;margin:.75rem 0 0}

/* waiting for the model */
.waiting{max-width:40rem;margin:0 auto;font-size:1.2rem;line-height:1.75;color:#b6bcc4}
.waiting h2{text-align:center;color:var(--ink);font-size:1.6rem;margin:1rem 0 3rem}
.waiting p{margin:0;overflow-wrap:anywhere}

/* comparison bars */
.bars{margin:1rem 0 .5rem}
.bar{display:grid;grid-template-columns:minmax(9rem,15rem) 1fr 4.5rem;gap:1rem;
  align-items:center;padding:.55rem 0}
.bar .track{height:14px;border-radius:4px;background:#eaeef2}
.bar .track i{display:block;height:100%;border-radius:4px;background:#8c959f}
.bar.best .track i{background:var(--ink)}
.bar .v{text-align:right;font-weight:700;font-variant-numeric:tabular-nums}
.bar small{display:block;color:var(--muted)}

@media (max-width:640px){
  .head h1{font-size:1.75rem}
  .bar{grid-template-columns:1fr 4rem}
  .bar .track{grid-column:1/-1;order:3}
}
</style>
"""


def inject():
    """Add the stylesheet once per script run."""
    st.html(CSS)


def header(title, lede):
    """Show a page's heading and one plain sentence about what it is for."""
    st.html(f'<div class="head"><h1>{escape(title)}</h1><p>{escape(lede)}</p></div>')
