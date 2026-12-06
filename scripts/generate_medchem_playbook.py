#!/usr/bin/env python3
"""
Generate the Journal of Medicinal Chemistry Perspective-Grade Macrocycle
Permeability Review & Operational Playbook
======================================================================
Single-source-of-truth builder producing synchronized:
  - docs/MEDCHEM_MACROCYCLE_PERMEABILITY_PLAYBOOK.md
  - docs/MEDCHEM_MACROCYCLE_PERMEABILITY_PLAYBOOK.html
(PDF is compiled from the HTML via headless Chrome with print-optimized CSS.)

All quantitative metrics are anchored directly to verified workspace audits:
  - scratch/medchem_review/ (12,114 macrocycles + 426 experimental ΔG_hyd)
  - scratch/cycpeptmpdb_bench/ (2,176 zero-leakage train-disjoint cyclic peptides)
"""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

ROOT = Path("/Users/leelasdodda/Codes/openmm-with-docking")
HTML_OUT = ROOT / "docs/MEDCHEM_MACROCYCLE_PERMEABILITY_PLAYBOOK.html"
MD_OUT = ROOT / "docs/MEDCHEM_MACROCYCLE_PERMEABILITY_PLAYBOOK.md"

TITLE = (
    "Beyond Two-Dimensional Rules: Quantitative Structure–Permeability "
    "Relationships, Conformational Chameleonicity, and Multiparameter Design "
    "Principles for Macrocyclic Drugs"
)
SUBTITLE = (
    "A Comprehensive Medicinal Chemistry Review & Operational Playbook "
    "Across 12,000+ Macrocycles"
)


# ---------------------------------------------------------------------------
# Minimal markup converter: clean semantic tokens -> HTML and Markdown
# Tokens supported in text strings:
#   **bold** , *italic* , `code` , [text](url)
#   {{sub:x}} -> <sub>x</sub> (HTML) / $_x$ or plain sub (MD)
#   {{sup:x}} -> <sup>x</sup> (HTML) / $^x$ (MD)
#   Math tokens are written as explicit pairs via math(html_str, md_str) or
#   clean Unicode/HTML math helpers so HTML has ZERO raw '$' LaTeX and MD is crisp.
# ---------------------------------------------------------------------------

def _to_html_inline(s: str) -> str:
    # Escape raw < > & only outside our explicit HTML tags? Better:
    # Write source text in clean lightweight syntax using explicit markers:
    #   <<raw_html||raw_md>> for math expressions!
    placeholders: list[str] = []

    def _stash_math(m: re.Match[str]) -> str:
        placeholders.append(m.group(1))
        return f"\x00M{len(placeholders) - 1}\x00"

    s = re.sub(r"<<(.*?)@@@(.*?)>>", _stash_math, s)
    s = html.escape(s, quote=False)
    # Inline code
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    # Bold (allowing nested *italic*) then italic
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", s)
    # Links
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    for i, val in enumerate(placeholders):
        s = s.replace(f"\x00M{i}\x00", val)
    return s


def _to_md_inline(s: str) -> str:
    return re.sub(r"<<(.*?)@@@(.*?)>>", lambda m: m.group(2), s)


# Convenience math token helpers (HTML @@@ Markdown)
M_DG_BIL = "<<<i>&Delta;G</i><sup>&ddagger;</sup><sub>bilayer</sub>@@@$\\Delta G^\\ddagger_{\\text{bilayer}}$>>"
M_DG_TRAP = "<<<i>&Delta;G</i><sub>trap</sub>@@@$\\Delta G_{\\text{trap}}$>>"
M_DG_HYD = "<<<i>&Delta;G</i><sub>hyd</sub>@@@$\\Delta G_{\\text{hyd}}$>>"
M_Q2B = "<<(<i>q</i><sup>2</sup>/<i>B</i>)<sub>max</sub>@@@$(q^2/B)_{\\max}$>>"
M_Q2B_SUM = "<<&Sigma;(<i>q</i><sup>2</sup>/<i>B</i>)@@@$\\sum(q^2/B)$>>"
M_D3DPSA = "<<&Delta;3D-PSA@@@$\\Delta\\text{3D-PSA}$>>"
M_PKA = "<<p<i>K</i><sub>a</sub>@@@$\\text{p}K_a$>>"
M_Q74 = "<<<i>q</i><sub>7.4</sub>@@@$q_{7.4}$>>"
M_RHO = "<<<i>&rho;</i>@@@$\\rho$>>"
M_LOGP = "<<<i>c</i>Log<i>P</i>@@@$\\text{cLogP}$>>"
M_LOGPE = "<<log <i>P</i><sub>eff</sub>@@@$\\log P_{\\text{eff}}$>>"
M_LOGPAPP = "<<log <i>P</i><sub>app</sub>@@@$\\log P_{\\text{app}}$>>"
M_DLOGPE = "<<&Delta;log <i>P</i><sub>eff</sub>@@@$\\Delta\\log P_{\\text{eff}}$>>"
M_DY = "<<|&Delta;<i>y</i>|@@@$|\\Delta y|$>>"
M_EPS = "<<<i>&epsilon;</i>@@@$\\varepsilon$>>"
M_A2 = "<<&Aring;<sup>2</sup>@@@Å²>>"
M_FSP3 = "<<<i>F</i>sp<sup>3</sup>@@@$F\\text{sp}^3$>>"


class DocBuilder:
    def __init__(self) -> None:
        self.toc: list[tuple[str, str]] = []
        self.html_parts: list[str] = []
        self.md_parts: list[str] = []

    def add_h2(self, sec_id: str, title: str, toc_label: str | None = None) -> None:
        self.toc.append((sec_id, toc_label or title))
        self.html_parts.append(f'<h2 id="{sec_id}">{_to_html_inline(title)}</h2>')
        self.md_parts.append(f"\n---\n\n## {_to_md_inline(title)}\n")

    def add_h3(self, title: str) -> None:
        self.html_parts.append(f"<h3>{_to_html_inline(title)}</h3>")
        self.md_parts.append(f"\n### {_to_md_inline(title)}\n")

    def add_p(self, text: str) -> None:
        self.html_parts.append(f"<p>{_to_html_inline(text)}</p>")
        self.md_parts.append(f"{_to_md_inline(text)}\n")

    def add_ul(self, items: list[str]) -> None:
        li_html = "\n".join(f"  <li>{_to_html_inline(x)}</li>" for x in items)
        self.html_parts.append(f"<ul>\n{li_html}\n</ul>")
        li_md = "\n".join(f"- {_to_md_inline(x)}" for x in items)
        self.md_parts.append(f"{li_md}\n")

    def add_ol(self, items: list[str]) -> None:
        li_html = "\n".join(f"  <li>{_to_html_inline(x)}</li>" for x in items)
        self.html_parts.append(f"<ol>\n{li_html}\n</ol>")
        li_md = "\n".join(f"{i+1}. {_to_md_inline(x)}" for i, x in enumerate(items))
        self.md_parts.append(f"{li_md}\n")

    def add_hero_grid(self, cards: list[tuple[str, str, str, str]]) -> None:
        # (color_class, label, number, desc)
        parts = ['<div class="hero-grid" id="exec">']
        for cls, lbl, num, desc in cards:
            c = f"hero-card {cls}".strip()
            parts.append(
                f'  <div class="{c}">'
                f'<div class="lbl">{_to_html_inline(lbl)}</div>'
                f'<div class="num">{_to_html_inline(num)}</div>'
                f'<div class="desc">{_to_html_inline(desc)}</div>'
                f"</div>"
            )
        parts.append("</div>")
        self.html_parts.append("\n".join(parts))

        md_rows = ["| Metric / Milestone | Verified Benchmark | Operational Significance |", "| :--- | :---: | :--- |"]
        for _, lbl, num, desc in cards:
            md_rows.append(f"| **{_to_md_inline(lbl)}** | **{_to_md_inline(num)}** | {_to_md_inline(desc)} |")
        self.md_parts.append("\n".join(md_rows) + "\n")

    def add_abstract_box(self, text: str) -> None:
        self.html_parts.append(
            f'<div class="abstract-box"><div class="abs-title">Perspective Abstract</div>'
            f"<p>{_to_html_inline(text)}</p></div>"
        )
        self.md_parts.append(f"> **Abstract:** {_to_md_inline(text)}\n")

    def add_rule_box(self, title: str, rules: list[str]) -> None:
        li_html = "\n".join(f"  <li>{_to_html_inline(r)}</li>" for r in rules)
        self.html_parts.append(
            f'<div class="rule-box"><h3>{_to_html_inline(title)}</h3><ol>\n{li_html}\n</ol></div>'
        )
        li_md = "\n".join(f"{i+1}. {_to_md_inline(r)}" for i, r in enumerate(rules))
        self.md_parts.append(f"### {_to_md_inline(title)}\n\n{li_md}\n")

    def add_box(self, box_title: str, paragraphs: list[str], variant: str = "box") -> None:
        # variant: "box" (JMC editorial shaded box), "warn", "danger", "green", "blue", "code"
        p_html = "\n".join(f"  <p>{_to_html_inline(p)}</p>" for p in paragraphs)
        self.html_parts.append(
            f'<div class="callout {variant}"><div class="box-title">{_to_html_inline(box_title)}</div>\n{p_html}\n</div>'
        )
        p_md = "\n>\n".join(f"> {_to_md_inline(p)}" for p in paragraphs)
        self.md_parts.append(f"> **{_to_md_inline(box_title)}**\n>\n{p_md}\n")

    def add_two_col_cards(self, cards: list[tuple[str, str, list[str]]]) -> None:
        parts = ['<div class="two-col">']
        for cls, title, bullets in cards:
            li = "\n".join(f"    <li>{_to_html_inline(b)}</li>" for b in bullets)
            parts.append(
                f'  <div class="card {cls}"><h4>{_to_html_inline(title)}</h4>'
                f'<ul class="card-list">\n{li}\n  </ul></div>'
            )
        parts.append("</div>")
        self.html_parts.append("\n".join(parts))

        for _, title, bullets in cards:
            self.md_parts.append(f"**{_to_md_inline(title)}**\n")
            self.md_parts.append("\n".join(f"- {_to_md_inline(b)}" for b in bullets) + "\n")

    def add_table(
        self,
        headers: list[str],
        rows: list[list[str]],
        caption: str | None = None,
        align: list[str] | None = None,
        compact: bool = False,
    ) -> None:
        cls = ' class="compact"' if compact else ""
        ths = "".join(f"<th>{_to_html_inline(h)}</th>" for h in headers)
        tr_html = []
        for row in rows:
            tds = []
            for idx, cell in enumerate(row):
                al = f' style="text-align:{align[idx]}"' if align and idx < len(align) else ""
                tds.append(f"<td{al}>{_to_html_inline(cell)}</td>")
            tr_html.append("    <tr>" + "".join(tds) + "</tr>")
        cap_html = f'<div class="table-caption">{_to_html_inline(caption)}</div>' if caption else ""
        self.html_parts.append(
            f'<div class="table-wrap">{cap_html}<table{cls}><thead><tr>{ths}</tr></thead>'
            f'<tbody>\n' + "\n".join(tr_html) + "\n</tbody></table></div>"
        )

        md_lines = []
        if caption:
            md_lines.append(f"*{_to_md_inline(caption)}*\n")
        md_lines.append("| " + " | ".join(_to_md_inline(h) for h in headers) + " |")
        sep_map = {"left": ":---", "center": ":---:", "right": "---:"}
        seps = [sep_map.get(align[i], ":---") if align and i < len(align) else ":---" for i in range(len(headers))]
        md_lines.append("| " + " | ".join(seps) + " |")
        for row in rows:
            md_lines.append("| " + " | ".join(_to_md_inline(c).replace("\n", " ") for c in row) + " |")
        self.md_parts.append("\n".join(md_lines) + "\n")

    def add_figure(
        self,
        fig_num: int,
        rel_path: str,
        title: str,
        how_to_read: str,
        caption: str,
        takeaways: list[str],
    ) -> None:
        # Introduce with How to Read This Figure, render figure + caption, follow with Key Medicinal Chemistry Takeaways
        self.html_parts.append(
            f'<div class="fig-lead"><strong>How to Read Figure {fig_num}:</strong> {_to_html_inline(how_to_read)}</div>'
        )
        self.html_parts.append(
            f'<figure class="fig-block">\n'
            f'  <img src="{rel_path}" alt="Figure {fig_num}: {html.escape(title)}"/>\n'
            f'  <figcaption class="fig-caption"><strong>Figure {fig_num}. {_to_html_inline(title)}.</strong> {_to_html_inline(caption)}</figcaption>\n'
            f'</figure>'
        )
        tk_li = "\n".join(f"    <li>{_to_html_inline(t)}</li>" for t in takeaways)
        self.html_parts.append(
            f'<div class="takeaway-box"><div class="tk-title">Key Medicinal Chemistry Takeaways (Figure {fig_num})</div>'
            f"<ul>\n{tk_li}\n</ul></div>"
        )

        self.md_parts.append(f"**How to Read Figure {fig_num}:** {_to_md_inline(how_to_read)}\n")
        self.md_parts.append(f"![Figure {fig_num}: {_to_md_inline(title)}]({rel_path})\n")
        self.md_parts.append(f"*Figure {fig_num}. **{_to_md_inline(title)}.** {_to_md_inline(caption)}*\n")
        tk_md = "\n".join(f"- {_to_md_inline(t)}" for t in takeaways)
        self.md_parts.append(f"**Key Medicinal Chemistry Takeaways (Figure {fig_num}):**\n{tk_md}\n")

    def add_code_block(self, title: str, code: str) -> None:
        self.html_parts.append(
            f'<div class="code-box"><div class="code-title">{_to_html_inline(title)}</div>'
            f"<pre><code>{html.escape(code.strip())}</code></pre></div>"
        )
        self.md_parts.append(f"**{_to_md_inline(title)}**\n\n```python\n{code.strip()}\n```\n")

    def add_references(self, refs: list[str]) -> None:
        li_html = "\n".join(f"  <li>{_to_html_inline(r)}</li>" for r in refs)
        self.html_parts.append(f'<ol class="ref-list">\n{li_html}\n</ol>')
        li_md = "\n".join(f"{i+1}. {_to_md_inline(r)}" for i, r in enumerate(refs))
        self.md_parts.append(f"{li_md}\n")

    def render_html(self) -> str:
        toc_links = "\n    ".join(
            f'<a href="#{sid}">{_to_html_inline(lbl)}</a>' for sid, lbl in self.toc
        )
        body = "\n\n    ".join(self.html_parts)
        return HTML_TEMPLATE.format(
            title_plain=html.escape(TITLE),
            title_html=_to_html_inline(TITLE),
            subtitle_html=_to_html_inline(SUBTITLE),
            toc_links=toc_links,
            body=body,
        )

    def render_md(self) -> str:
        header = (
            f"# {TITLE}\n\n"
            f"### *{SUBTITLE}*\n\n"
            f"> **Publication Format:** *Journal of Medicinal Chemistry* Perspective / Operational Review  \n"
            f"> **Empirical Scope:** 12,114 structurally curated macrocycles (3,444 PAMPA + 757 cellular Caco-2/MDCK + 7,913 train-disjoint CycPeptMPDB cyclic peptides) + 426 experimental hydration free-energy benchmarks + 2,176 zero-leakage multi-assay independent validation peptides.  \n"
            f"> **Companion Technical Monograph:** [3D_MACROCYCLE_PERMEABILITY_MANUSCRIPT.pdf](3D_MACROCYCLE_PERMEABILITY_MANUSCRIPT.pdf)\n\n"
        )
        return header + "\n".join(self.md_parts) + "\n"


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>{title_plain}</title>
<style>
  :root {{
    --ink: #0f172a;
    --ink-soft: #1e293b;
    --muted: #475569;
    --border: #dbe3ec;
    --bg: #ffffff;
    --surface: #f8fafc;
    --teal: #0f766e;
    --teal-dark: #115e59;
    --teal-bg: #f0fdfa;
    --blue: #1d4ed8;
    --blue-bg: #eff6ff;
    --amber: #b45309;
    --amber-bg: #fffbeb;
    --red: #b91c1c;
    --red-bg: #fef2f2;
    --purple: #6d28d9;
    --purple-bg: #f5f3ff;
    --green: #047857;
    --green-bg: #ecfdf5;
    --jmc-navy: #0c2340;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    color: var(--ink); background: var(--bg); line-height: 1.62;
    -webkit-font-smoothing: antialiased;
  }}
  .layout {{ display: grid; grid-template-columns: 265px minmax(0, 1fr); max-width: 1320px; margin: 0 auto; }}
  nav.toc {{
    position: sticky; top: 0; height: 100vh; overflow-y: auto;
    border-right: 1px solid var(--border); padding: 24px 16px; background: #f8fafc;
  }}
  nav.toc h4 {{
    margin: 0 0 10px; font-size: 10.5px; letter-spacing: 0.09em;
    text-transform: uppercase; color: var(--jmc-navy); font-weight: 800;
  }}
  nav.toc a {{
    display: block; padding: 5px 8px; margin: 2px 0; border-radius: 5px;
    color: var(--ink-soft); text-decoration: none; font-size: 12.2px; font-weight: 500;
    line-height: 1.35;
  }}
  nav.toc a:hover {{ background: #e2e8f0; color: var(--jmc-navy); }}
  main {{ padding: 34px 48px 72px; max-width: 980px; }}

  .masthead {{
    border-bottom: 3px solid var(--jmc-navy);
    padding-bottom: 16px; margin-bottom: 20px;
  }}
  .kicker {{
    display: inline-block; font-size: 11px; font-weight: 800; letter-spacing: 0.09em;
    text-transform: uppercase; color: #ffffff; background: var(--jmc-navy);
    padding: 4px 11px; border-radius: 4px; margin-bottom: 11px;
  }}
  h1 {{
    margin: 0 0 8px; font-family: Georgia, "Times New Roman", serif;
    font-size: 27px; line-height: 1.24; letter-spacing: -0.015em; color: var(--jmc-navy);
  }}
  .subtitle {{
    font-size: 15px; color: var(--teal-dark); font-weight: 600; margin: 0 0 10px;
  }}
  .byline {{
    font-size: 12.2px; color: var(--muted); margin: 0;
  }}

  h2 {{
    margin: 34px 0 12px; padding-bottom: 6px; border-bottom: 2px solid var(--jmc-navy);
    font-family: Georgia, "Times New Roman", serif;
    font-size: 20px; color: var(--jmc-navy); letter-spacing: -0.01em;
  }}
  h3 {{
    margin: 22px 0 8px; font-size: 15.5px; color: var(--teal-dark); font-weight: 700;
  }}
  p {{ margin: 0 0 11px; font-size: 14px; color: var(--ink-soft); text-align: left; }}
  li {{ font-size: 13.8px; margin: 4.5px 0; color: var(--ink-soft); }}
  ul, ol {{ margin: 6px 0 13px; padding-left: 22px; }}
  code {{
    background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 3px;
    padding: 0.5px 4.5px; font-size: 0.87em;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    color: #0f172a;
  }}
  th code {{
    background: rgba(255,255,255,0.16); border-color: rgba(255,255,255,0.28); color: #ffffff;
  }}

  .abstract-box {{
    background: #f8fafc; border: 1px solid #cbd5e1; border-left: 4px solid var(--jmc-navy);
    border-radius: 0 8px 8px 0; padding: 14px 18px; margin: 16px 0 20px;
  }}
  .abstract-box .abs-title {{
    font-size: 11px; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--jmc-navy); margin-bottom: 6px;
  }}
  .abstract-box p {{ margin: 0; font-size: 13.5px; line-height: 1.58; }}

  .hero-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 11px; margin: 16px 0 22px; }}
  .hero-card {{
    border: 1px solid var(--border); border-top: 4px solid var(--teal);
    border-radius: 7px; padding: 11px 12px; background: #f8fafc;
  }}
  .hero-card.blue {{ border-top-color: var(--blue); }}
  .hero-card.purple {{ border-top-color: var(--purple); }}
  .hero-card.amber {{ border-top-color: var(--amber); }}
  .hero-card .lbl {{ font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 700; color: var(--muted); }}
  .hero-card .num {{ font-size: 21px; font-weight: 800; color: var(--jmc-navy); margin: 3px 0; }}
  .hero-card .desc {{ font-size: 11.7px; color: var(--muted); line-height: 1.38; }}

  .rule-box {{
    background: var(--teal-bg); border: 1.5px solid #5eead4; border-radius: 9px;
    padding: 15px 19px; margin: 16px 0 22px;
  }}
  .rule-box h3 {{ margin: 0 0 9px; color: var(--teal-dark); font-size: 15.5px; }}
  .rule-box ol {{ margin: 0; }}

  .callout {{
    border: 1px solid #cbd5e1; border-left: 4px solid var(--jmc-navy);
    background: #f8fafc; border-radius: 0 8px 8px 0;
    padding: 13px 16px; margin: 15px 0 18px;
  }}
  .callout .box-title {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 14px; font-weight: 700; color: var(--jmc-navy); margin-bottom: 6px;
  }}
  .callout p {{ font-size: 13.4px; margin: 0 0 7px; }}
  .callout p:last-child {{ margin-bottom: 0; }}
  .callout.warn {{ border-left-color: var(--amber); background: var(--amber-bg); border-color: #fde68a; }}
  .callout.warn .box-title {{ color: #92400e; }}
  .callout.danger {{ border-left-color: var(--red); background: var(--red-bg); border-color: #fecaca; }}
  .callout.danger .box-title {{ color: #991b1b; }}
  .callout.green {{ border-left-color: var(--green); background: var(--green-bg); border-color: #a7f3d0; }}
  .callout.green .box-title {{ color: #065f46; }}
  .callout.blue {{ border-left-color: var(--blue); background: var(--blue-bg); border-color: #bfdbfe; }}
  .callout.blue .box-title {{ color: #1e40af; }}

  .fig-lead {{
    background: #f1f5f9; border-left: 3px solid var(--teal);
    padding: 8px 12px; border-radius: 0 6px 6px 0;
    font-size: 13.1px; color: var(--ink-soft); margin: 16px 0 8px;
  }}
  .fig-block {{
    border: 1px solid var(--border); border-radius: 8px; padding: 11px 13px;
    margin: 0 0 9px; background: #ffffff;
  }}
  .fig-block img {{
    width: 100%; height: auto; display: block; border-radius: 4px; margin: 0 auto;
  }}
  .fig-caption {{
    font-size: 12.2px; color: var(--muted); margin-top: 8px; line-height: 1.48;
  }}
  .fig-caption strong {{ color: var(--ink); }}

  .takeaway-box {{
    background: #f0fdfa; border: 1px solid #99f6e4; border-radius: 7px;
    padding: 10px 14px; margin: 0 0 20px;
  }}
  .takeaway-box .tk-title {{
    font-size: 11.5px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.06em;
    color: var(--teal-dark); margin-bottom: 5px;
  }}
  .takeaway-box ul {{ margin: 0; padding-left: 19px; }}
  .takeaway-box li {{ font-size: 13px; margin: 3px 0; }}

  .table-wrap {{ margin: 14px 0 20px; }}
  .table-caption {{
    font-size: 12.5px; font-weight: 700; color: var(--jmc-navy); margin-bottom: 5px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.6px; }}
  table.compact {{ font-size: 11.8px; }}
  th {{
    background: var(--jmc-navy); color: #ffffff; text-align: left;
    padding: 7.5px 8px; font-weight: 700; line-height: 1.3;
  }}
  td {{ padding: 6.5px 8px; border-bottom: 1px solid var(--border); vertical-align: top; line-height: 1.4; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}

  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 13px; margin: 13px 0 18px; }}
  .card {{ border: 1px solid var(--border); border-radius: 8px; padding: 13px 15px; background: #ffffff; }}
  .card h4 {{ margin: 0 0 7px; font-size: 14px; color: var(--jmc-navy); }}
  .card.green {{ border-top: 4px solid var(--green); background: #f0fdf4; }}
  .card.amber {{ border-top: 4px solid var(--amber); background: #fffbeb; }}
  .card.red {{ border-top: 4px solid var(--red); background: #fef2f2; }}
  .card.blue {{ border-top: 4px solid var(--blue); background: #eff6ff; }}
  .card-list {{ margin: 0; padding-left: 18px; }}
  .card-list li {{ font-size: 12.9px; margin: 4px 0; }}

  .code-box {{
    border: 1px solid #cbd5e1; border-radius: 8px; overflow: hidden; margin: 14px 0 18px;
  }}
  .code-box .code-title {{
    background: #1e293b; color: #f8fafc; font-size: 12px; font-weight: 700;
    padding: 6px 12px; letter-spacing: 0.03em;
  }}
  .code-box pre {{
    margin: 0; padding: 12px 14px; background: #0f172a; color: #e2e8f0;
    overflow-x: auto; font-size: 11.8px; line-height: 1.48;
  }}
  .code-box pre code {{
    background: transparent; border: none; color: #e2e8f0; padding: 0;
  }}

  .ref-list {{ padding-left: 24px; }}
  .ref-list li {{ font-size: 11.9px; line-height: 1.45; margin: 3.5px 0; color: var(--muted); }}

  @media print {{
    nav.toc {{ display: none !important; }}
    .layout {{ display: block; max-width: 100%; }}
    main {{ padding: 0 2px; max-width: 100%; }}
    body {{ font-size: 10.6px; line-height: 1.44; }}
    h1 {{ font-size: 19px; }}
    .subtitle {{ font-size: 12px; }}
    h2 {{ font-size: 14.5px; margin: 18px 0 8px; break-after: avoid; page-break-after: avoid; }}
    h3 {{ font-size: 12px; margin: 12px 0 5px; break-after: avoid; page-break-after: avoid; }}
    p, li {{ font-size: 10.2px; }}
    .abstract-box, .hero-grid, .rule-box, .callout, .fig-block, .takeaway-box, .two-col, .card, .code-box, tr {{
      break-inside: avoid; page-break-inside: avoid;
    }}
    .fig-lead {{
      font-size: 9.8px; padding: 6px 9px; margin: 10px 0 5px;
      break-after: avoid; page-break-after: avoid;
    }}
    .fig-block {{ padding: 7px 9px; margin: 0 0 6px; }}
    .fig-block img {{ max-height: 5.8in; width: auto; max-width: 100%; }}
    .fig-caption {{ font-size: 9.2px; margin-top: 5px; }}
    .takeaway-box {{ padding: 7px 10px; margin: 0 0 12px; }}
    .takeaway-box li {{ font-size: 9.6px; }}
    .hero-card {{ padding: 7px 8px; }}
    .hero-card .num {{ font-size: 15px; }}
    .hero-card .desc {{ font-size: 9px; }}
    table {{ font-size: 8.9px; }}
    table.compact {{ font-size: 8.3px; }}
    th, td {{ padding: 4px 5px; }}
    .code-box pre {{ font-size: 8.6px; padding: 8px 10px; }}
    .ref-list li {{ font-size: 8.2px; line-height: 1.28; margin: 1.4px 0; }}
    @page {{ size: letter portrait; margin: 0.44in 0.46in 0.46in 0.46in; }}
  }}
</style>
</head>
<body>
<div class="layout">
  <nav class="toc">
    <h4>J. Med. Chem. Perspective</h4>
    {toc_links}
  </nav>
  <main>
    <div class="masthead">
      <div class="kicker">Journal of Medicinal Chemistry &middot; Perspective &amp; Operational Playbook</div>
      <h1>{title_html}</h1>
      <div class="subtitle">{subtitle_html}</div>
      <p class="byline">Synthesized across 12,114 curated macrocycles (3,444 PAMPA, 757 cellular Caco-2/MDCK, 7,913 train-disjoint CycPeptMPDB cyclic peptides), 426 experimental hydration free-energy standards, and 2,176 zero-leakage multi-assay independent validation peptides.</p>
    </div>

    {body}
  </main>
</div>
</body>
</html>
"""


# ===========================================================================
# Content Assembly: Sections 0 through 3
# ===========================================================================

def _build_abstract_and_sec1_to_3(doc: DocBuilder) -> None:
    # --- Abstract & Executive Design Summary ---
    doc.add_abstract_box(
        "Macrocycles occupy a privileged structural frontier in modern drug discovery, "
        "combining the extended contact surfaces required to modulate flat protein–protein "
        "interfaces with the preorganization needed to achieve oral bioavailability well beyond "
        "traditional Rule-of-5 (bRo5) boundaries. Yet two-dimensional descriptors such as "
        "topological polar surface area (TPSA), hydrogen-bond donor (HBD) count, and calculated "
        f"lipophilicity ({M_LOGP}) routinely fail when confronted with conformational "
        "chameleonicity, stereochemical folding cliffs, interfacial deprotonation, and "
        "high-lipophilicity membrane trapping. Here we synthesize quantitative structure–"
        "permeability relationships across **12,114 curated macrocycles** (3,444 PAMPA, 757 "
        "cellular Caco-2/MDCK, and 7,913 strictly train-disjoint CycPeptMPDB cyclic peptides), "
        f"**426 experimental hydration free-energy ({M_DG_HYD}) standards**, and a **2,176-peptide "
        "zero-leakage multi-assay independent benchmark** spanning PAMPA, Caco-2, MDCK, RRCK, "
        "and experimental exposed polar surface area (EPSA). By unifying three-dimensional "
        f"implicit-membrane transfer physics ({M_DG_BIL}, {M_DG_TRAP}, atomic donor exposure "
        f"{M_Q2B}) with large-scale matched molecular pair (MMP) mining and monomer-level SAR, "
        "we resolve long-standing apparent paradoxes—including the low-lipophilicity uptick, "
        "the basic-charge Simpson's paradox, and inter-laboratory PAMPA offsets—and deliver an "
        "operational design playbook for active medicinal chemistry DMTA cycles."
    )

    doc.add_hero_grid([
        (
            "",
            "Unseen Series Triage (m = 0)",
            "91.8%",
            f"Permeable vs. impermeable scaffold accuracy across 73 unseen series anchors via zero-fit bilayer PMF ({M_RHO} = +0.800).",
        ),
        (
            "blue",
            "Experimental EPSA Validation",
            f"{M_RHO} = +0.799",
            f"Hydration-unified zero-fit IMM1-GB + HCT(1.00) on 56 unseen CycPeptMPDB peptides (r = +0.812 vs. 2D TPSA {M_RHO} = +0.244).",
        ),
        (
            "purple",
            "Conformational & Stereo Cliffs",
            "86.6–91.0%",
            "Zero-polar cliff direction accuracy via asymmetric Born desolvation (75.9% on 29 exact stereoisomer cliffs where 2D TPSA ties 100%).",
        ),
        (
            "amber",
            "Zero-Shot Cellular Transfer",
            "0.88 AUC",
            f"Passive Caco-2 discrimination zero-shot from PAMPA; {M_RHO} = +0.631 on unseen RRCK and +0.67–0.71 inside patent MDCK series.",
        ),
    ])

    doc.add_rule_box(
        "Executive Design Summary: Five Quantitative Principles for Macrocycle Project Teams",
        [
            f"**Never triage a bRo5 macrocycle on 2D TPSA alone:** Across 54 train-disjoint CycPeptMPDB peptides with experimental EPSA, 100% bury polar surface area below 2D TPSA (median burial −96.9 {M_A2}; EPSA/TPSA = 0.413). In our PAMPA corpus, the 24-membered macrocycle `MC-0141` (TPSA = 241.8 {M_A2}) permeates **635× faster** than the smaller unshielded macrocycle `MC-2692` (TPSA = 186.3 {M_A2}) because internal hydrogen bonds and steric folding halve its bilayer entry barrier ({M_DG_BIL} = 11.2 vs. 23.4 kcal/mol).",
            f"**Remediate the single worst exposed H-bond donor first (The Weakest-Link Principle):** Experimental {M_DG_HYD} ladders (N = 426) confirm that unshielded amides (−9.71 kcal/mol) and phenols (−6.27 kcal/mol) pay vastly steeper desolvation penalties than ethers (−2.16 kcal/mol) or esters (−2.54 kcal/mol). At matched HBD = 4, purely endocyclic macrocycles remain 90.0% permeable (median −4.90) versus 2.9% for analogs with exocyclic donors (−7.00; p = 1.2 × 10⁻¹⁹). Surgically capping the highest-{M_Q2B} donor via selective N-methylation or O-methylation (`OH → OMe`: median +0.85 log, 71% improved) unlocks 10–500× flux gains.",
            f"**Respect the lipophilicity bell curve—stop stripping polarity above {M_LOGP} ≈ 4.5–5.0:** Passive PAMPA flux peaks at {M_LOGP} 4.0–5.0 (median −5.46) and reverses downward above 5.0 (CycPeptMPDB collapses from −5.48 at {M_LOGP} 3–4 to −6.99 at {M_LOGP} 5–6). Above {M_LOGP} 4.5, adding a chlorine (`H → Cl`, n = 15) improves 0.0% of analogs and degrades 66.7% (median −0.43 log) as hydrocarbon-core trapping ({M_DG_TRAP}) locks molecules inside the bilayer.",
            f"**Audit basicity ({M_PKA}) and charge state ({M_Q74}) within congeneric series—never from global averages:** Global averages falsely suggest dications permeate faster than neutrals because charged libraries happen to carry 27 {M_A2} lower TPSA. In tight TPSA-matched local MMPs (n = 401), introducing a basic charge ({M_Q74}: 0 → +1) reduces permeability by −0.50 log (3.2× slower), and adding a second basic HBD (+1 → +2, n = 24) imposes a further −0.63 log drop (4.3× slower). Attenuate basicity early via morpholine (66.2% permeable) or β-fluoro/α-CF₃ amines (94.4% cellular permeable).",
            "**Separate passive diffusion from P-gp efflux and calibrate every new series with 2–5 shrunk anchors:** In cellular Caco-2 assays (N = 138 with measured ER), P-gp efflux (ER > 2) tracks high bilayer barrier (AUC = 0.758) and heteroatom density (`N + O ≥ 8` jumps efflux prevalence 8.5×, from 6.5% to 55.1%). When launching an unseen scaffold or translating PAMPA to Caco-2/MDCK, measuring 3–5 early analogs with Empirical-Bayes shrinkage (`w₃ = 0.52`, `w₅ = 0.65`) removes vertical scaffold offsets (slashing high-bias series RMSE by −0.201 log) without injecting single-point assay noise.",
        ],
    )

    # =========================================================================
    # SECTION 1
    # =========================================================================
    doc.add_h2(
        "sec1",
        "1. Introduction: Two Decades of Beyond-Rule-of-5 (bRo5) Macrocycles & the 2D Ceiling",
        "1. Introduction & the 2D Ceiling",
    )

    doc.add_p(
        "Since Lipinski and co-workers formulated the Rule of 5 (Ro5) for oral drug-likeness [1] and "
        "Veber et al. highlighted polar surface area (TPSA ≤ 140 " + M_A2 + ") and rotatable bond count "
        "(RotB ≤ 10) as determinants of rodent oral bioavailability [2], medicinal chemistry has operated "
        "with clear physicochemical guardrails for classical small-molecule pockets. However, as therapeutic "
        "focus shifted toward shallow protein–protein interaction (PPI) interfaces, allosteric crypts, and "
        "undruggable transcription factors, drug hunters increasingly turned to **beyond-Rule-of-5 (bRo5) "
        "macrocycles** spanning 500–1,400 Da [3–5]. Seminal analyses by Whitty, Villar, Kihlberg, Over, "
        "Lokey, and Rossi Sebastiano demonstrated that clinical oral macrocycles—epitomized by cyclosporine A "
        "(MW 1,203 Da, 2D TPSA 279 " + M_A2 + "), erythromycin derivatives, and modern synthetic macrocyclic "
        "inhibitors such as lorlatinib, simeprevir, and the KRAS-targeting cyclic peptide LUNA18—routinely "
        "transgress 2D property limits by exploiting **conformational preorganization** and **environmental "
        "chameleonicity** [6–12,42–45]."
    )

    doc.add_p(
        "At its core, the failure of two-dimensional descriptors in macrocyclic space is a thermodynamic "
        "accounting error. Passive transcellular permeation across a phospholipid bilayer is governed not by "
        "the sum of polar atoms drawn on paper, but by the **free-energy profile** <<<i>G</i>(<i>z</i>)@@@$G(z)$>> "
        "along the membrane normal <<<i>z</i>@@@$z$>> as a solute transitions from high-dielectric bulk water "
        f"({M_EPS} = 78.5) across the zwitterionic headgroup interface ({M_EPS} ≈ 15) into the low-dielectric "
        f"hydrocarbon core ({M_EPS} = 2.0) and exits into the receiving aqueous compartment [13–15]. A flexible "
        "macrocycle capable of adopting an open, solvent-exposed conformation in water (preserving aqueous "
        "solubility and target binding) while collapsing into an internally hydrogen-bonded, low-polarity state "
        "at the membrane interface pays only a fraction of its nominal 2D desolvation cost. Conversely, a "
        "smaller rigid macrocycle with lower 2D TPSA whose amide N–H or hydroxyl O–H protons are geometrically "
        "locked outward into solvent faces an insurmountable desolvation wall, while an overly lipophilic "
        "macrocycle partitions irreversibly into the hydrocarbon interior and fails to exit [16,17]."
    )

    doc.add_figure(
        1,
        "media/medchem_playbook/figM3_rdkit_four_archetypes.png",
        "Four Iconic Macrocycle Permeability Archetypes Shattering 2D Rules",
        "Compare the 2D structural highlights (coral = H-bond donors N–H/O–H; sky blue = polar acceptors/amines; amber = greasy lipophilic chains) against the measured PAMPA permeability and 3D implicit-membrane energetics beneath each compound. Notice how the two fastest compounds span opposite ends of 2D TPSA (61 vs. 242 Å²), while the two slowest compounds die from opposite thermodynamic mechanisms.",
        "Four verified benchmark macrocycles illustrating the four fundamental regimes of bilayer transport. `MC-0141` (24-membered thiazole-amide ring, MW 763 Da, TPSA = 241.8 "
        + M_A2 + ", 4 HBD) achieves rapid permeability (" + M_LOGPE + " = −4.72) by burying polar surface area (3D polar SASA 132.1 "
        + M_A2 + ", burial ratio 0.55) to keep its bilayer barrier at 11.2 kcal/mol—crossing **635× faster** than the smaller unshielded polar brick `MC-2692` (TPSA = 186.3 "
        + M_A2 + ", 7 HBD, " + M_DG_BIL + " = 23.4 kcal/mol, " + M_LOGPE + " = −7.52) and **322× faster** than the low-TPSA lipophilic trap `MC-4998` (TPSA = 25.3 "
        + M_A2 + ", " + M_LOGP + " > 6, " + M_DG_TRAP + " = 5.6 kcal/mol, " + M_LOGPE + " = −7.23). `MC-3008` (" + M_LOGPE + " = −4.77) exemplifies the compact, zero-donor sweet spot.",
        [
            "**Opposite failure modes require opposite medicinal chemistry:** Polar bricks (`MC-2692`) require donor shielding, selective N-methylation, or IMHB stabilization to lower " + M_DG_BIL + "; lipophilic traps (`MC-4998`) require *adding* shielded polarity or trimming hydrocarbon bulk to reduce " + M_DG_TRAP + ".",
            "**2D TPSA cannot separate chameleons from bricks:** `MC-0141` carries +55.5 " + M_A2 + " *more* 2D TPSA than `MC-2692` yet permeates nearly three orders of magnitude faster because its exposed donor SASA drops to just 1.19 " + M_A2 + ".",
            "**Balanced core energetics define the sweet spot:** High-flux macrocycles combine a manageable entry barrier (" + M_DG_BIL + " < 11 kcal/mol) with shallow membrane-core retention (" + M_DG_TRAP + " < 1.5 kcal/mol).",
        ],
    )

    doc.add_p(
        "To provide medicinal chemists with a unified physical mental model for the rest of this Perspective, "
        "Figure 2 maps the four dominant transport pathways across the three dielectric zones of a lipid "
        "bilayer—linking structural motifs directly to the thermodynamic observables that govern passive flux."
    )

    doc.add_figure(
        2,
        "media/medchem_playbook/figM_P1_bilayer_chameleonic_anatomy.png",
        "Mechanistic Anatomy of Macrocycle Lipid Bilayer Crossing",
        "Read the bilayer horizontally from Bulk Water (left, ε = 78.5) through the Polar Headgroup Interface (ε ≈ 15) into the Hydrocarbon Core (center, ε = 2.0) and out to the Receiver Aqueous Phase (right). Follow each colored trajectory to see where energetic penalties or wells arise along the membrane normal.",
        "Three-zone continuum-bilayer anatomy contrasting the four physical mechanisms that control macrocycle permeability: **(1) Chameleonic IMHB folding** (teal), where open aqueous conformers close into internally hydrogen-bonded low-3D-PSA states at the interface to cross smoothly; **(2) The weakest-link naked donor wall** (coral), where a single solvent-exposed amide N–H or phenolic O–H incurs an ~8–9 kcal/mol desolvation penalty; **(3) Interfacial deprotonation** (violet), where monocations and especially dications must shed protons at the headgroup region before entering the apolar core; and **(4) Hydrocarbon-core trapping** (amber), where overly greasy tails (" + M_LOGP + " > 5.0) sink into a deep negative free-energy well and fail to exit into the receiver compartment.",
        [
            "**Every design problem reduces to two free-energy terms:** Crossing requires minimizing both the aqueous-to-core desolvation barrier (" + M_DG_BIL + ") and the core-to-water exit barrier (" + M_DG_TRAP + ").",
            "**Chameleonicity is a kinetic and thermodynamic switch:** The optimal oral macrocycle is *not* permanently hydrophobic—it displays polarity in water for solubility and target binding, then conceals it upon encountering the " + M_EPS + " ≈ 15 headgroup dielectric.",
            "**Ionization multiplies desolvation cost nonlinearly:** Because neutral species dominate bilayer core crossing, each basic amine whose " + M_PKA + " exceeds physiological pH 7.4 adds a pH-dependent deprotonation cost on top of neutral polar desolvation.",
        ],
    )

    # =========================================================================
    # SECTION 2
    # =========================================================================
    doc.add_h2(
        "sec2",
        "2. Chemical Space & Structural Taxonomy Across 12,114 Macrocycles",
        "2. Chemical Space & Taxonomy",
    )

    doc.add_p(
        "A persistent pitfall in macrocycle QSPR literature is extrapolating rules derived from a single "
        "narrow chemotype—for instance, 12-membered semi-peptidic synthetic libraries—to 30-membered cyclic "
        "peptides, or vice versa. To ground every rule in this Perspective across the full breadth of modern "
        "macrocyclic medicinal chemistry, we unified and rigorously deduplicated **12,114 unique macrocycles** "
        "spanning three complementary empirical corpora (Table 1): **(i) Combined PAMPA (N = 3,444)**, "
        "comprising the Rzepiela et al. industrial macrocycle library (3,220 compounds across 75 congeneric "
        "scaffold series) [18] augmented by 224 curated external literature PAMPA macrocycles; **(ii) Cellular "
        "Caco-2/MDCK (N = 757)**, comprising 410 Caco-2 and 347 MDCK compounds from diverse pharmaceutical "
        "patents and peer-reviewed publications (99.1% scaffold-novel at ECFP4 Tanimoto < 0.50 relative to "
        "PAMPA; zero InChIKey-14 overlap with CycPeptMPDB); and **(iii) CycPeptMPDB Train-Disjoint (N = 7,913)**, "
        "derived from CycPeptMPDB v1.2 (8,466 raw entries) [19,20] after strictly removing all 75 InChIKey-14 "
        "connectivity matches (73 exact stereoisomers plus 2 diastereomers) overlapping the PAMPA training set "
        "and deduplicating to 7,913 unique InChIKey-27 cyclic peptides (7,131 with reported PAMPA values, "
        "of which 6,860 are uncensored above the −10.0 detection limit)."
    )

    doc.add_table(
        headers=[
            "Macrocycle Corpus / Chemotype",
            "N",
            "% bRo5",
            "Med MW (Da)",
            "Med Ring",
            "Med TPSA (" + M_A2 + ")",
            "Med " + M_LOGP,
            "Med HBD",
            "Med " + M_LOGPE + " / " + M_LOGPAPP,
            "% Perm (≥ −6.0)",
        ],
        rows=[
            ["**Rzepiela Industrial PAMPA**", "3,220", "49.2%", "489.6", "13", "86.3", "3.34", "1", "−6.02", "49.4%"],
            ["**External Literature PAMPA**", "224", "67.9%", "565.7", "17", "148.7", "1.68", "5", "−6.02", "50.0%"],
            ["**Cellular Caco-2 / MDCK**", "757", "50.7%", "499.6", "14", "104.2", "3.03", "2", "−5.43", "72.5%"],
            ["**CycPeptMPDB (Train-Disjoint)**", "7,913", "99.3%", "861.1", "22", "178.4", "2.84", "4", "−5.70*", "66.2%*"],
            ["*Non-Peptidic (≤1 amide, pooled)*", "579", "42.3%", "460.6", "14", "68.6", "4.50", "1", "−5.70", "65.6%"],
            ["*Semi-Peptidic (2 amides, pooled)*", "1,682", "28.3%", "468.6", "12", "76.9", "3.53", "1", "−5.55", "69.0%"],
            ["*Unmethylated Cyclic Peptides (≥3 amides, 0 N-Me)*", "1,838", "88.9%", "671.3", "18", "157.0", "2.62", "4", "−6.21", "41.7%"],
            ["*N-Methylated Cyclic Peptides (≥3 amides, ≥1 N-Me)*", "5,853", "98.3%", "814.0", "21", "168.5", "2.89", "3", "−5.60", "70.4%"],
            ["*Depsipeptides / Macrolactones*", "1,835", "96.2%", "1,016.3", "22", "244.2", "2.60", "4", "−5.84", "58.7%"],
            ["*Sulfonamide Macrocycles*", "327", "33.6%", "466.6", "13", "93.7", "2.81", "1", "−5.85", "53.3%"],
        ],
        caption="Table 1. Structural Taxonomy and Permeability Profiles Across 12,114 Curated Macrocycles (Six Mutually Exclusive Chemotypes Sum to N = 12,114; *CycPeptMPDB PAMPA metrics computed on n = 7,131 entries with reported PAMPA, comprising 6,860 uncensored and 271 detection-limit −10.0 values).",
        align=["left", "right", "right", "right", "right", "right", "right", "right", "right", "right"],
        compact=True,
    )

    doc.add_p(
        "Table 1 immediately exposes a sharp **bimodal architecture** across modern macrocycle space. "
        "Non-peptidic (4.8% of corpus) and semi-peptidic synthetic macrocycles (13.9%) cluster around compact "
        "12–14-membered rings (median MW 461–469 Da, TPSA 69–77 " + M_A2 + ", HBD = 1) with high baseline "
        "permeability (65.6–69.0% ≥ −6.0). In stark contrast, peptidic macrocycles dominate the deep bRo5 "
        "regime: N-methylated cyclic peptides represent 48.3% of the combined corpus (n = 5,853; median MW "
        "814 Da, ring size 21, TPSA 168.5 " + M_A2 + ") yet achieve **70.4% permeability** (median −5.60), "
        "outperforming unmethylated cyclic peptides (n = 1,838; median TPSA 157.0 " + M_A2 + ", 41.7% permeable, "
        "median −6.21) by +0.61 log units despite being 143 Da heavier! Depsipeptides and macrolactones "
        "(n = 1,835; median MW 1,016 Da, TPSA 244.2 " + M_A2 + ", " + M_FSP3 + " = 0.81) retain 58.7% "
        "permeability by replacing backbone amide donors with ester linkages."
    )

    doc.add_figure(
        3,
        "media/medchem_playbook/figM_R1_chemotype_ring_gallery.png",
        "Structural Taxonomy and Chemotype Gallery Across 12,114 Macrocycles",
        "Each panel shows a verified representative macrocycle from one of the six mutually exclusive chemotypes. Color highlights isolate the macrocycle core ring (slate), endocyclic H-bond donors (peach-coral), exocyclic H-bond donors (crimson), and N-methyl/ester polarity caps (mint).",
        "Verified 2×3 RDKit chemotype archetype gallery spanning the full 12,114-macrocycle corpus: **Non-Peptidic** (`MC-0689`, MW 454 Da, Ring 12, TPSA 63.5 "
        + M_A2 + ", " + M_LOGPE + " = −5.76), **Semi-Peptidic** (`MC-2419`, MW 469 Da, Ring 15, TPSA 76.9 "
        + M_A2 + ", −5.57), **Unmethylated Cyclic Peptide** (`MC-2220`, MW 531 Da, Ring 14, TPSA 126.1 "
        + M_A2 + ", 3 HBD, −6.68), **N-Methylated Cyclic Peptide** (`MC-3304`, MW 566 Da, Ring 15, TPSA 120.5 "
        + M_A2 + ", −6.62), **Depsipeptide / Macrolactone** (`MC-0593`, MW 528 Da, Ring 13, TPSA 121.0 "
        + M_A2 + ", −6.39), and **Sulfonamide Macrocycle** (`MC-1007`, MW 503 Da, Ring 14, TPSA 100.7 "
        + M_A2 + ", −5.77).",
        [
            "**Ring topology determines donor exposure geometry:** Compact non-peptidic and semi-peptidic rings easily operate at 0–1 HBD, whereas peptide backbones inherently introduce ≥3 amides that must be masked via N-methylation, ester substitution, or transannular IMHBs.",
            "**Exocyclic donors (crimson) are disproportionately lethal:** Even within N-methylated cyclic peptides (`MC-3304`) or depsipeptides (`MC-0593`), peripheral side-chain OH or secondary amide tails can negate backbone shielding.",
            "**Sulfonamide macrocycles occupy an intermediate niche:** Despite higher TPSA (93.7 " + M_A2 + " median), tertiary sulfonamide linkers (`MC-1007`, 0 HBD) maintain solid passive flux (−5.77) while enhancing three-dimensionality (" + M_FSP3 + " = 0.68).",
        ],
    )

    doc.add_figure(
        4,
        "media/medchem_playbook/figM_S1_chemspace_heatmap_bellcurve.png",
        "3D Shape Space (PMI), Empirical cLogP × HBD Permeability Grid, and Multi-Assay Lipophilicity Bell Curves",
        "Inspect Panel A for 3D conformational shape (rod–disc–sphere principal moments of inertia, NPR1 vs. NPR2), Panel B for the joint empirical permeability landscape across cLogP and HBD in the 3,444-compound PAMPA corpus, and Panel C for the non-monotonic cLogP bell curves across PAMPA, Cellular Caco-2/MDCK, and CycPeptMPDB.",
        "Global physicochemical geography of macrocycle permeability. **(A)** Normalized Principal Moments of Inertia (PMI) triangle across 3,444 membrane-minimized macrocycles showing that macrocycles cluster predominantly along the rod–disc axis (median NPR1 = 0.438, NPR2 = 0.856), with larger cyclic peptides shifting slightly toward disc-like and globular folded geometries (higher NPR1, lower NPR2). **(B)** Empirical " + M_LOGP + " × HBD heatmap across 3,444 PAMPA macrocycles demonstrating that permeability peaks cleanly in the `HBD = 0–1, cLogP = 3–5` basin (78–85% permeable, median −5.36 to −5.49) and erodes steeply both as HBD climbs (≥3) and as " + M_LOGP + " exceeds 5.0. **(C)** Overlaid " + M_LOGP + " curves across Rzepiela PAMPA (3,220), pooled PAMPA (3,444), Cellular Passive Caco-2, and CycPeptMPDB PAMPA/Caco-2, exposing both the external-study composition artifact at " + M_LOGP + " < 0 and the universal right-tail lipophilic collapse above " + M_LOGP + " = 5.0.",
        [
            "**The 3D shape of permeable macrocycles is compact-disc rather than flat-rod:** Folding toward slightly more globular states minimizes minimum cross-sectional area (median 73–76 " + M_A2 + ") and facilitates bilayer insertion.",
            "**HBD and cLogP trade off asymmetrically:** At HBD = 0, macrocycles remain 73–92% permeable all the way down to " + M_LOGP + " = 1–2 (median −5.26), whereas at HBD ≥ 3 even " + M_LOGP + " 4–5 yields only 30.4% permeability unless donors are internally shielded.",
            "**Always stratify global curves by assay and library source:** As Panel C reveals, pooling heterogeneous literature studies can create illusory trends at distribution extremes (detailed in Box 1 and Section 6).",
        ],
    )

    doc.add_box(
        "Box 1. Beware of Dataset Composition & Simpson's Paradox in Macrocycle QSAR",
        [
            "Across our 12,114-macrocycle audit, **three distinct manifestations of Simpson's Paradox** would mislead any medicinal chemist relying on unstratified pooled statistics:",
            "**1. The Low-cLogP Left-Tail Mirage (Section 6):** In pooled PAMPA (N = 3,444), compounds with " + M_LOGP + " < 0 appear *more* permeable (mean −6.68, 22.0% permeable) than those at " + M_LOGP + " 0–1 (mean −6.92, 7.5%). Stratification reveals this is 100% an external-study artifact: within the homogeneous Rzepiela library (n = 66), permeability falls monotonically to −7.16 (3.0% permeable), whereas two specialized external papers with heavily pre-selected cyclic peptides (`10.1021/jacs.6c01490`, n = 24, 66.7% permeable; `WO2024191821A1`, n = 14) inflate the pooled bin.",
            "**2. The Global Basic-Charge Illusion (Section 7):** Unstratified PAMPA averages make dications (" + M_Q74 + " = +2, median −5.69, 63.8% permeable) appear *faster* than neutral macrocycles (" + M_Q74 + " = 0, median −6.03, 48.9%), solely because the dicationic sub-libraries happen to carry 27 " + M_A2 + " lower TPSA and +0.66 higher " + M_LOGP + ". Inside tight TPSA-matched local MMPs, adding positive charge consistently *penalizes* permeability by −0.50 to −0.63 log units.",
            "**3. The Inter-Laboratory CycPeptMPDB PAMPA Offset (Section 9):** Pooling 16 independent PAMPA laboratories in CycPeptMPDB mixes high-flux large-peptide protocols (`2013_CHUGAI`: median MW 1,331 Da, TPSA 307 " + M_A2 + ", median PAMPA −4.68) with stricter low-MW protocols (`2021_Comeau`: MW 445 Da, TPSA 108 " + M_A2 + ", median PAMPA −6.78), collapsing pooled 2D TPSA correlation to " + M_RHO + " = +0.014 even though within-lab correlations are strongly positive.",
            "**Editorial Principle:** Never infer causal medicinal chemistry SAR from cross-library scatter plots. Always verify directionality via **within-series matched molecular pairs (MMPs)** and **within-laboratory stratification**.",
        ],
        variant="warn",
    )

    # =========================================================================
    # SECTION 3
    # =========================================================================
    doc.add_h2(
        "sec3",
        "3. Quantitative Matched Molecular Pair (MMP) Transformation Atlas",
        "3. Matched Molecular Pair Atlas",
    )

    doc.add_p(
        "Bench medicinal chemists optimize molecules one structural transformation at a time. To replace "
        "anecdotal heuristics with rigorous statistical expectations, we systematically mined **context-stratified "
        "matched molecular pairs (MMPs)** across both the 3,444-compound PAMPA corpus (strictly within the same "
        "chemical series and assay source) and the 7,913-compound train-disjoint CycPeptMPDB corpus (strictly "
        "within the same laboratory source). Table 2 summarizes 15 canonical medicinal chemistry edits, reporting "
        "sample size, median " + M_DLOGPE + ", interquartile range (IQR), percentage of pairs achieving a "
        "meaningful gain (≥ +0.30 log, ≥ 2×) versus loss (≤ −0.30 log), and two-sided Wilcoxon signed-rank "
        "significance."
    )

    doc.add_table(
        headers=[
            "Transformation",
            "Corpus & Context Regime",
            "Pairs (n)",
            "Median " + M_DLOGPE,
            "IQR [Q25, Q75]",
            "% Improved (≥ +0.3)",
            "% Worsened (≤ −0.3)",
            "Wilcoxon p",
        ],
        rows=[
            ["**OH → OMe** (hydroxyl capping)", "PAMPA 3,444 (All)", "69", "**+0.852**", "[+0.14, +1.38]", "**71.0%**", "13.0%", "4.0 × 10⁻⁸"],
            ["**NH₂ → H** (primary amine/amide removal)", "PAMPA 3,444 (All)", "9", "**+0.610**", "[+0.40, +0.66]", "**77.8%**", "0.0%", "3.9 × 10⁻³"],
            ["**OH → H** (dehydroxylation)", "PAMPA 3,444 (All)", "24", "**+0.375**", "[+0.09, +1.41]", "58.3%", "12.5%", "3.5 × 10⁻³"],
            ["**NH → N-Me** (pure single N-Me)", "PAMPA 3,444 — Exposed HBD (" + M_Q2B + " ≥ med)", "110", "**+0.200**", "[−0.20, +0.68]", "45.5%", "14.5%", "7.3 × 10⁻⁴"],
            ["**NH → N-Me** (pure single N-Me)", "PAMPA 3,444 — Shielded HBD (" + M_Q2B + " < med)", "109", "+0.100", "[−0.10, +0.30]", "28.4%", "11.9%", "3.7 × 10⁻⁴"],
            ["**NH → N-Me** (backbone peptide)", "CycPeptMPDB — High HBD (≥ 4)", "2,218", "**+0.320**", "[+0.02, +0.69]", "**51.3%**", "9.1%", "< 10⁻¹⁰⁰"],
            ["**NH → N-Me** (backbone peptide)", "CycPeptMPDB — Low HBD (≤ 2)", "479", "+0.120", "[−0.06, +0.42]", "33.6%", "9.8%", "4.1 × 10⁻¹⁸"],
            ["**L → D Stereoisomer Flip** (magnitude |Δy|)", "CycPeptMPDB (All; signed med = −0.010)", "7,445", "**0.260** (|Δy|)", "[0.11, 0.50]", "21.3% up", "23.1% dn", "< 10⁻¹⁰⁰"],
            ["**H → Cl** (aryl chlorination)", "PAMPA 3,444 — Low/Mod " + M_LOGP + " (< 4.0)", "17", "**+0.212**", "[−0.30, +0.57]", "47.1%", "29.4%", "0.225"],
            ["**H → Cl** (aryl chlorination)", "PAMPA 3,444 — High " + M_LOGP + " (≥ 4.5)", "15", "**−0.431**", "[−0.55, −0.26]", "**0.0%**", "**66.7%**", "6.1 × 10⁻⁵"],
            ["**Ph → Pyridine / Pyrimidine** (CH → N)", "PAMPA 3,444 — Low/Mod " + M_LOGP + " (< 4.0)", "235", "**−0.301**", "[−0.70, +0.17]", "19.6%", "50.2%", "9.5 × 10⁻⁹"],
            ["**Ph → Pyridine / Pyrimidine** (CH → N)", "PAMPA 3,444 — High " + M_LOGP + " (≥ 4.5)", "42", "−0.150", "[−0.72, +0.14]", "16.7%", "40.5%", "0.040"],
            ["**Lipophilic Alkyl Growth** (+CH₂ / chain)", "PAMPA 3,444 — High " + M_LOGP + " (≥ 4.5)", "46", "**−0.253**", "[−0.38, −0.15]", "**4.3%**", "39.1%", "1.7 × 10⁻⁵"],
            ["**Lipophilic Sidechain Growth**", "CycPeptMPDB — Low " + M_LOGP + " (< 3.5)", "420", "**+0.375**", "[−0.25, +1.04]", "**52.1%**", "24.3%", "7.0 × 10⁻¹¹"],
            ["**Charge Edit: " + M_Q74 + " 0 → +1**", "PAMPA 3,444 — Tight TPSA (|ΔTPSA| ≤ 5)", "401", "**−0.500**", "[−1.36, +0.17]", "21.2%", "**58.6%**", "2.2 × 10⁻²³"],
            ["**Charge Edit: " + M_Q74 + " +1 → +2**", "PAMPA 3,444 — Adding Basic HBD Amine", "24", "**−0.631**", "[−1.59, −0.13]", "8.3%", "**70.8%**", "8.3 × 10⁻⁴"],
            ["**Ether O → CH₂**", "PAMPA 3,444 (All)", "401", "+0.088", "[−0.31, +0.43]", "32.2%", "25.9%", "0.032"],
            ["**H → F** (single fluorination)", "PAMPA 3,444 (All)", "84", "−0.096", "[−0.20, +0.07]", "7.1%", "13.1%", "3.3 × 10⁻³"],
            ["**Ring Expansion (+1 / +2 CH₂, ΔTPSA=0)**", "PAMPA 3,444 (All)", "87 / 30", "0.000 / +0.050", "[−0.30, +0.20]", "20.7% / 6.7%", "27.6% / 3.3%", "0.37 / 0.60"],
        ],
        caption="Table 2. Quantitative Matched Molecular Pair (MMP) Transformation Atlas Across 3,444 PAMPA Macrocycles and 7,913 Train-Disjoint CycPeptMPDB Cyclic Peptides.",
        align=["left", "left", "right", "right", "center", "right", "right", "right"],
        compact=True,
    )

    doc.add_p(
        "Three structural laws jump directly out of Table 2. First, **removing or capping an unshielded "
        "exocyclic donor is the single highest-leverage permeability edit in macrocyclic medicinal chemistry**: "
        "`OH → OMe` lifts permeability by a median of **+0.852 log units (7.1×)** with a 71.0% hit rate, and "
        "`NH₂ → H` gains **+0.610 log units (4.1×)** with 0.0% degradation. Second, **N-methylation payoff "
        "scales directly with 3D donor exposure**: in PAMPA 3,444, N-methylating an exposed amide (" + M_Q2B + " "
        "above median) yields twice the median gain (+0.200 vs. +0.100) and 1.6× the success rate (45.5% vs. "
        "28.4%) of methylating an already shielded amide; in CycPeptMPDB (n = 4,159 pairs), backbone "
        "N-methylation delivers +0.320 log (51.3% improved) at HBD ≥ 4 versus +0.120 log at HBD ≤ 2. Third, "
        "**pure methylene ring expansion (+1 or +2 ring carbons at constant TPSA) is permeability-neutral** "
        "(median 0.000 and +0.050 log; p > 0.35), proving that the global permeability drop observed in larger "
        "rings is driven by *added polar atoms and unshielded backbone amides*, not ring circumference per se."
    )

    doc.add_figure(
        5,
        "media/medchem_playbook/figM_R2_mmp_works_vs_backfires.png",
        "Context-Dependent MMP Atlas: When Identical 2D Edits Work vs. When They Backfire",
        "Read each row left-to-right as a paired contrast: the left column displays a verified benchmark MMP where the chemical edit produced a massive permeability gain (green banner), while the right column displays the exact same 2D transformation backfiring dramatically (red banner) due to 3D conformational or lipophilicity context.",
        "4×2 MCS-aligned RDKit MMP Atlas contrasting regime-dependent sign inversions across four flagship medicinal chemistry transformations: **(Row 1, NH → N-Me)** Masking an exposed amide in a polar 15-membered cyclic peptide (`MC-4598 → MC-4601`, HBD 5 → 4, " + M_LOGP + " 1.38 → 1.72) boosts PAMPA **513× (+2.71 log)**, whereas exact single-atom N-methylation of an amide flanking a polar diol tail (`MC-0278 → MC-0816`, " + M_LOGP + " 2.93 → 3.28, TPSA 93.1 → 84.3 " + M_A2 + ") disrupts local amide–diol H-bond shielding and drops flux **6.8× (−0.83 log)**. **(Row 2, Ph → Pyr)** Inserting a ring nitrogen into a trapped " + M_LOGP + " = 5.59 phenyl analog (`MC-0913 → MC-0927`) rescues permeability **65× (+1.81 log)**, whereas the exact single-atom `C(=O)Ph → C(=O)(4-Pyr)` swap at moderate lipophilicity (`MC-2884 → MC-2769`, " + M_LOGP + " 4.26 → 3.66, TPSA 59.1 → 72.0 " + M_A2 + ") crashes flux **37× (−1.57 log)**. **(Row 3, " + M_Q74 + " 0 → +1)** Introducing a basic amine at constant TPSA typically kills flux (`MC-3004 → MC-3376`, **−2.67 log, 463× drop**), except when it relieves extreme lipophilic trapping (`MC-3239 → MC-1299`, +1.39 log). **(Row 4, OH → OMe)** Capping an exposed hydroxyl (`MC-3021 → MC-2985`) drops " + M_DG_BIL + " from 9.31 to 5.46 kcal/mol (**+2.19 log, 153× gain**), whereas exact stereochemistry-matched `[S,S,S,S]` Tyr O-methylation (`MC-3428 → MC-3468`, " + M_LOGP + " 1.57 → 1.87, TPSA 148.7 → 137.7 " + M_A2 + ") disrupts internal folding and loses **−0.77 log (5.9× drop)**.",
        [
            "**Check your regime before making the edit:** Never apply an aryl-to-pyridine or halogenation rule blindly—verify whether the parent sits on the desolvation-limited left limb (" + M_LOGP + " < 4.0) or the trap-limited right limb (" + M_LOGP + " ≥ 4.5).",
            "**Inspect IMHB participation before capping an OH or NH:** While `OH → OMe` succeeds 71% of the time, methylating a donor that stabilizes a transannular H-bond network (`MC-3428 → MC-3468`) can unfold the macrocycle and expose *multiple* backbone amides.",
            "**Halogenation exhibits a sharp sign inversion:** `H → Cl` adds +0.21 log below " + M_LOGP + " 4.0 but drops −0.43 log (0% improved!) above " + M_LOGP + " 4.5. Single fluorination (`H → F`) is largely passive-neutral (80% within ±0.3 log) unless positioned β to a basic amine to modulate " + M_PKA + ".",
        ],
    )

    doc.add_box(
        "Box 2. Context Is Everything — Why Identical Edits Invert Sign Across Regimes",
        [
            "Why do two chemists making the exact same chemical modification—say, replacing phenyl with 4-pyridyl, or adding a chlorine atom—observe opposite 50-fold permeability shifts? The answer lies in the **derivative of the permeability bell curve**.",
            "When a lead macrocycle resides on the **desolvation-limited left limb** (" + M_LOGP + " < 3.5, " + M_DG_BIL + " > 10 kcal/mol), permeability rises steeply with lipophilicity and falls sharply with added polarity: `H → Cl` helps (+0.21 log), alkyl growth in CycPeptMPDB helps (+0.38 log), and `Ph → Pyr` hurts (−0.30 log). Conversely, once a lead crosses the **lipophilic summit** (" + M_LOGP + " ≥ 4.5–5.0, " + M_DG_TRAP + " > 2.0 kcal/mol), the thermodynamic bottleneck flips from membrane *entry* to membrane *exit* and aqueous solubility: `H → Cl` fails 100% of the time (median −0.43 log), alkyl growth degrades flux (−0.25 log, only 4.3% improved), and inserting a polar heterocycle (`Ph → Pyr`, `MC-0913 → MC-0927`) rescues flux by 65×.",
            "**Practical Rule:** Before committing synthetic FTEs to a potency-neutral physicochemical edit, read the parent's coordinates on the " + M_DG_BIL + " vs. " + M_DG_TRAP + " plane (Section 10). The exact same functional-group swap is either a breakthrough or a liability depending on which wall is rate-limiting.",
        ],
        variant="blue",
    )

    doc.add_figure(
        6,
        "media/medchem_playbook/figM4_rdkit_matched_pairs_cliffs.png",
        "Three Flagship Activity Cliffs (32×, 125×, and 385×) Where 2D Rules Fail",
        "Compare the MCS-aligned pairs row by row: pay special attention to the 2D TPSA column (identical in Row 1, lower for the *worse* compound in Row 3!) versus the 3D bilayer physics metrics and model predictions on the right.",
        "Upgraded MCS-aligned RDKit matched-pair cliff gallery illustrating the three highest-leverage design regimes in macrocycle lead optimization. **(Row 1 — 32× Stereoisomer Cliff, `MC-3451` vs. `MC-3443`):** Exact 2D constitutional twins (identical TPSA = 148.7 " + M_A2 + ") differing only in two ring stereocenters (`S,R,R,S → S,S,S,S`); 2D TPSA ties and a Standard 3D-GNN Baseline inverts, while asymmetric Born desolvation (`HCT_asym1`, +1.78 kcal/mol) and our physics-residual 3D model call the cliff cleanly. **(Row 2 — 125× Dication Cliff, `MC-2237` vs. `MC-3384`):** Replacing a difluorobenzyl tail (" + M_Q74 + " = +1, −5.12) with a hydroxyethyl-piperazine (" + M_Q74 + " = +2, −7.22) more than doubles " + M_DG_BIL + " (2.05 → 4.79 kcal/mol), crashing flux 125×; zero-fit IMM1-GB ranks this 20-member scaffold series at " + M_RHO + " = +0.685 versus −0.649 for the Standard 3D-GNN Baseline. **(Row 3 — 385× Lipophilic Trap Cliff, `MC-2970` vs. `MC-3387`):** Swapping 4-pyridyl (" + M_LOGP + " 4.59, TPSA 76.6 " + M_A2 + ") for *p*-chlorophenethyl (" + M_LOGP + " 5.89, TPSA 63.7 " + M_A2 + ") *reduces* 2D TPSA by 12.9 " + M_A2 + " yet crashes permeability **385×** (−4.94 → −7.52) via hydrocarbon-core trapping.",
        [
            "**Stereochemistry can substitute for polarity removal:** Before sacrificing target-binding polar contacts, run a systematic D/L-stereocenter inversion screen—a 32× permeability recovery can be unlocked at zero change in 2D formula.",
            "**Avoid introducing a second basic amine on an already monocationic core:** Moving from " + M_Q74 + " = +1 to +2 (`MC-2237 → MC-3384`) triggers an immediate two-order-of-magnitude collapse.",
            "**A 4-pyridyl swap is a surgical escape hatch from membrane trapping:** When " + M_LOGP + " approaches 5.5–6.0, replacing a halogenated phenyl with pyridine lowers " + M_LOGP + " by ~1.3 units without introducing any H-bond donor.",
        ],
    )


# ===========================================================================
# Content Assembly: Sections 4 through 7
# ===========================================================================

def _build_sec4_to_7(doc: DocBuilder) -> None:
    # =========================================================================
    # SECTION 4
    # =========================================================================
    doc.add_h2(
        "sec4",
        "4. Not All Hydrogen-Bond Donors Are Equal: Functional-Group Desolvation, Hydration Thermodynamics & Monomer Building-Block SAR",
        "4. HBD Hierarchy & Monomer SAR",
    )

    doc.add_p(
        "Standard medicinal chemistry heuristics treat the integer HBD count as a uniform tax: every N–H "
        "or O–H is counted as \"+1\" regardless of hybridization, acidity, electronic environment, or "
        "three-dimensional burial. Experimental solvation thermodynamics proves this counting scheme is "
        "grossly imprecise. Across **426 small-molecule experimental hydration free-energy (" + M_DG_HYD + ") "
        "benchmarks** (Table 3), functional groups span an **11.5 kcal/mol continuum** from strongly hydrated "
        "amides (median −9.71 kcal/mol) down to hydrophobic alkanes (+1.83 kcal/mol) [21,22]. Crucially, "
        "proton-donating functional groups carry roughly **2.5× to 4.5× the desolvation penalty** of pure "
        "hydrogen-bond acceptors of comparable 2D TPSA: an amide (−9.71 kcal/mol) costs 3.8× as much to "
        "strip of water as an ester (−2.54 kcal/mol) and 4.5× as much as an ether (−2.16 kcal/mol), while "
        "a phenolic O–H (−6.27 kcal/mol) costs 1.70 kcal/mol more than an aliphatic alcohol (−4.57 kcal/mol)."
    )

    doc.add_table(
        headers=[
            "Functional Group Class",
            "n (Exp.)",
            "HBD Present",
            "Median " + M_DG_HYD + " (kcal/mol)",
            "IQR [Q25, Q75]",
            "Desolvation Interpretation for Macrocycle Design",
        ],
        rows=[
            ["**Amide (CONHR / CONH₂)**", "7", "57%", "**−9.71**", "[−9.95, −8.93]", "Steepest neutral desolvation wall; prime target for IMHB or N-Me."],
            ["**Carboxylic Acid (neutral COOH)**", "6", "100%", "**−6.29**", "[−6.44, −6.18]", "Severe even when neutral; deprotonated at pH 7.4 adds >10 kcal/mol."],
            ["**Phenol (Ar–OH)**", "32", "100%", "**−6.27**", "[−7.67, −5.92]", "Strong acidic HBD; O-methylation or ortho-IMHB delivers huge gains."],
            ["**Primary Amine (R–NH₂, neutral)**", "24", "100%", "−5.52", "[−7.29, −4.47]", "Two N–H bonds plus high pKₐ protonation liability at pH 7.4."],
            ["**Pyridine / Azine (sp² N)**", "25", "0%", "−4.87", "[−5.73, −4.69]", "Strong acceptor without HBD; ideal polarity handle above cLogP 4.5."],
            ["**Aliphatic Alcohol (R–OH)**", "35", "100%", "−4.57", "[−5.48, −4.33]", "Moderate donor; `OH → OMe` yields +0.85 log median PAMPA gain."],
            ["**Secondary Amine (R₂NH, neutral)**", "7", "100%", "−4.08", "[−4.50, −3.46]", "Lower intrinsic hydration than NH₂, but high pKₐ dominates at pH 7.4."],
            ["**Nitrile (R–C≡N)**", "5", "0%", "−3.64", "[−3.85, −3.52]", "Compact dipole/acceptor with zero HBD; well tolerated on scaffolds."],
            ["**Tertiary Amine (R₃N, neutral)**", "6", "0%", "−3.62", "[−3.86, −3.28]", "Modest neutral cost; permeation governed by pKₐ attenuation."],
            ["**Ketone / Aldehyde (C=O)**", "23", "0%", "−3.29", "[−4.16, −2.90]", "Acceptors are far cheaper to desolvate than HBD amides."],
            ["**Ester (RCOOR')**", "32", "0%", "**−2.54**", "[−2.86, −2.34]", "Core biophysical basis of depsipeptide permeability gains (~7 kcal/mol cheaper than amide)."],
            ["**Ether (R–O–R')**", "16", "0%", "**−2.16**", "[−2.97, −1.15]", "Cheapest polar linker for tuning solubility and ring flexibility."],
            ["**Aryl / Alkyl Halide (F, Cl, Br)**", "69", "0%", "−0.74", "[−1.28, −0.10]", "Near-zero hydration cost; drives lipophilicity and core trapping."],
            ["**Alkane / Alkene**", "77", "0%", "+1.58", "[+0.40, +2.48]", "Hydrophobic partitioning drives membrane entry—and trapping above cLogP 5."],
        ],
        caption="Table 3. Experimental Hydration Free-Energy Ladder Across 426 Benchmark Compounds (Ordered from Strongest Aqueous Hydration to Hydrophobic Partitioning).",
        align=["left", "right", "center", "right", "center", "left"],
        compact=True,
    )

    doc.add_h3("Endocyclic vs. Exocyclic Donors and the Functional-Group Permeability Hierarchy")
    doc.add_p(
        "Even for identical donor counts, **topological placement inside versus outside the macrocycle ring** "
        "dramatically alters solvent exposure and membrane flux. Across our 3,444-compound PAMPA corpus, "
        "comparing macrocycles with *purely endocyclic* donors (zero exocyclic HBD) against analogs carrying "
        "*at least one exocyclic donor* at strictly matched total HBD count reveals an astonishing divergence "
        "(Figure 7B): at **HBD = 1**, purely endocyclic analogs (n = 426) achieve median " + M_LOGPE + " = −5.58 "
        "(**72.3% permeable**) versus −6.04 (**49.3% permeable**) for exocyclic donors (n = 456; Mann–Whitney "
        "p = 1.4 × 10⁻¹¹); at **HBD = 3**, endocyclic macrocycles (n = 54) retain −5.96 (**51.9% permeable**) "
        "versus −6.75 (**18.1% permeable**, p = 2.8 × 10⁻⁷) for exocyclic analogs; and at **HBD = 4**, purely "
        "endocyclic rings (n = 40) maintain **−4.90 (90.0% permeable!)** while analogs with exocyclic donors "
        "(n = 173) plummet to **−7.00 (2.9% permeable; p = 1.2 × 10⁻¹⁹)**! Mechanistically, endocyclic backbone "
        "N–H bonds can fold inward across the ring cavity to form transannular hydrogen bonds or sit sterically "
        "shielded by flanking side chains (median exposed donor SASA 6.7–14.8 " + M_A2 + "), whereas exocyclic "
        "donors project radially into bulk water (exposed donor SASA 20.4–79.5 " + M_A2 + ") where they cannot "
        "self-shield."
    )

    doc.add_p(
        "Stratifying the 3,444-compound corpus by **donor subtype** at matched HBD = 1–2 confirms that "
        "medicinal chemists should prioritize eliminating exocyclic acidic/dipolar donors before touching "
        "ring amides: **Zero-HBD macrocycles** (n = 821, median −5.44, 80.9% permeable) > **Amide NH** "
        "(HBD 1–2, n = 1,193, −5.80, 58.3% permeable) > **Heteroaryl NH** (indole/pyrazole, n = 75, −6.41, "
        "40.0%) > **Aliphatic OH** (n = 457, −6.48, 27.8%; " + M_Q2B + " = 0.130 vs. 0.042 for amide NH) > "
        "**Primary Amide CONH₂** (n = 12, −6.84, 0.0%) ≈ **Phenol OH** (n = 6, −6.88, 0.0%; all-corpus n = 81, "
        "−7.17, 3.7% permeable) ≈ **Sulfonamide NH** (n = 16, −6.98, 25.0%). Notice that within every constant-HBD "
        "stratum (HBD = 1, 2, 3, 4), the full 3D implicit-membrane barrier " + M_DG_BIL + " (" + M_RHO + " = "
        "0.37–0.54) consistently outperforms 2D TPSA (0.19–0.41) and raw donor exposure because it integrates "
        "both the worst weakest-link donor (" + M_Q2B + ") and cumulative polar desolvation (" + M_Q2B_SUM + ")."
    )

    doc.add_figure(
        7,
        "media/medchem_playbook/figM_S2_hydration_hbd_charge_paradox.png",
        "Experimental Hydration Thermodynamics, Endocyclic vs. Exocyclic HBD Shielding, and Resolution of the Charge Simpson's Paradox",
        "Read Panel A from top (steepest water-to-oil desolvation penalty) to bottom (hydrophobic partitioning); compare coral (endocyclic) vs. crimson (exocyclic) bars at matched total HBD in Panel B; then inspect Panel C (analyzed in detail in Section 7) contrasting deceptive global charge averages against true within-series matched-pair penalties.",
        "Three-panel mechanistic dissection of polar and ionic desolvation. **(A)** Experimental " + M_DG_HYD + " ladder across 426 benchmark compounds establishing the 11.5 kcal/mol spread from amides (−9.71 kcal/mol) and phenols (−6.27) to esters (−2.54), ethers (−2.16), and alkanes (+1.58). **(B)** Matched-HBD comparison across 3,444 PAMPA macrocycles demonstrating that purely endocyclic donors outperform exocyclic donors by 0.46 to 2.10 log units (reaching 90.0% vs. 2.9% permeability at HBD = 4), alongside the donor-subtype ranking showing phenol OH (−7.17) and primary CONH₂ (−6.82) as the harshest liabilities. **(C)** Resolution of the basic-charge Simpson's paradox contrasting global " + M_Q74 + " means with tight local MMP charge shifts (0 → +1: −0.50 log; +1 → +2 with HBD: −0.63 log) and the amine chemotype hierarchy (Section 7).",
        [
            "**Move necessary H-bond donors inside the ring or pair them with a 1,5-acceptor:** An endocyclic amide N–H can fold away from water; an exocyclic phenol OH, primary amide CONH₂, or sulfonamide NH almost always acts as an unshielded anchor.",
            "**Ester and ether replacements save ~6–7.5 kcal/mol per backbone site:** Replacing a single non-essential amide with an ester (depsipeptide) or ether drastically reduces " + M_DG_BIL + " while preserving acceptor capability.",
            "**Pair Panels A and B with atomic donor exposure maps:** Prioritizing the single donor with the largest " + M_Q2B + " (e.g., aliphatic OH at 0.130 or phenol OH at 0.152 vs. shielded amide NH at 0.042) focuses chemistry directly on the energetic bottleneck.",
        ],
    )

    doc.add_h3("CycPeptMPDB 385-Monomer Permeability Building-Block Atlas")
    doc.add_p(
        "For cyclic peptide and peptidomimetic campaigns, medicinal chemists select building blocks one residue "
        "at a time. Mining all **385 distinct monomers** across the 7,913 train-disjoint CycPeptMPDB cyclic "
        "peptides (79 well-powered monomers appearing in n ≥ 20 uncensored peptides; corpus median PAMPA = −5.66) "
        "yields a quantitative building-block atlas that separates genuine permeability enhancers from "
        "permeability enhancers from library-enrichment artifacts (Figure 8B and Figure 9A), extending classic "
        "cyclic-peptide building-block and N-methylation studies by Lokey, Craik, and co-workers [38–41,46–49]. "
        "Computing both raw median PAMPA and "
        "**within-source residual deltas** (subtracting each laboratory's baseline median to control for "
        "inter-lab protocol offsets) uncovers three vital lessons for peptide chemists:"
    )

    doc.add_ul([
        "**Top Backbone Permeability Boosters:** N-methylated aliphatic/aromatic residues dominate raw flux—`meI` (−4.62, 94.5% perm, n = 182), `meF` (−4.71, 88.5%, n = 790), `meV` (−4.72, 92.1%, n = 277), `Sar` (−4.82, 79.7%, n = 449), `meA` (−5.46, n = 1,906), and `meL` (−5.47, n = 3,833)—alongside O-protected `Ser(tBu)` (−4.59, 95.8%, n = 168) and β-branched `Bal(3-Me)` (−4.52, 100%, n = 93). After controlling for source baselines, **N-alkyl peptoid glycines** and lipophilic N-Me residues deliver the strongest *within-series* lifts: `Me_Nle` (+0.37 log), `pentyl_Gly` (+0.35, n = 140), `cHexCH2_Gly` (+0.32, n = 140), `iBu_Gly` (+0.24, n = 110), `MeOEt_Gly` (+0.20, n = 43), and `Pr_Gly` (+0.18, n = 600).",
        "**Critical Chemical Audit — The Aspartic Acid (`D`) Illusion:** Raw frequency tables rank `D` (Asp, n = 707) among top performers (raw median −4.70, 90.0% permeable)! Careful structural inspection of the SMILES exposes a classic database trap: **99.9% of those entries originate from the `2013_CHUGAI` lariat library where 706/707 Asp side chains are cyclized into neutral backbone lactams (0% free –COOH!)**, and its within-source delta is −0.02 log. Never infer that free anionic Asp is membrane-permeable from uncurated monomer counts.",
        "**Dual-Tail Permeability Killers (Both Polar AND Hyper-Lipophilic!):** Monomers kill cyclic peptide permeability from *both* opposite ends of polarity. On the **polar desolvation tail**, unshielded side-chain HBD residues crush flux: `Q` (Gln, −8.05, only 4.5% permeable, n = 22), `Y` (Tyr, −6.53, 31.4%, n = 70; capping to `meY` recovers +0.71 log to −5.82!), `R` (Arg, −6.40), and `W` (Trp, −6.39). Equally striking, on the **lipophilic trapping tail**, hyper-greasy aromatic monomers crash PAMPA far below their own source baselines: `Me_Phe(3-Cl)` (−6.96 raw, **−2.28 log within-source**!), `Nal` (2-naphthylalanine, −6.80 raw, **−1.03 within-source**, n = 101), and `Bn(4-Cl)_Gly` (−6.30 raw, −0.53 within-source, n = 37).",
    ])

    doc.add_figure(
        8,
        "media/medchem_playbook/figM_S3_mmp_monomer_efflux.png",
        "Quantitative MMP Forest Plot, CycPeptMPDB 385-Monomer Impact Ladder, and P-gp Efflux Risk Landscape",
        "Panel A plots median Δlog Peff with interquartile whiskers and % improved annotations for our systematic MMP atlas (Section 3); Panel B ranks the top permeability-boosting vs. dual-tail permeability-killing cyclic peptide monomers (n ≥ 20); Panel C quantifies P-gp efflux (ER > 2) predictor ROC-AUCs and the TPSA × (N+O) efflux risk boundary (analyzed in Section 8).",
        "Integrated three-panel SAR synthesis across transformations, monomers, and cellular efflux. **(A)** Systematic MMP forest plot highlighting the huge positive shift of `OH → OMe` (+0.85) and exposed `NH → N-Me` (+0.20 to +0.32), the sign inversion of `H → Cl` and alkyl growth above " + M_LOGP + " 4.5, and the consistent penalty of introducing basic charge (" + M_Q74 + " 0 → +1: −0.50; +1 → +2: −0.63). **(B)** CycPeptMPDB monomer permeability ladder contrasting top raw/within-source boosters (`meI`, `meF`, `Ser(tBu)`, `Me_Nle`, `pentyl_Gly`) against dual-tail killers (polar `Q`, `Y` and lipophilic trapping `Me_Phe(3-Cl)`, `Nal`), with an explicit warning flag on lactam-cyclized `D`. **(C)** Univariate ROC-AUC ranking for P-gp efflux (`ER > 2`, N = 138 Caco-2 macrocycles) showing " + M_DG_BIL + " (AUC 0.758) and `N + O` heteroatom count (AUC 0.755) leading the efflux risk landscape.",
        [
            "**Treat monomer selection as a balanced polarity budget:** Pair N-Me aliphatic/peptoid spacers (`meL`, `meV`, `Pr_Gly`, `Sar`) with at most 1–2 shielded polar anchors; avoid *both* naked polar side chains (`Q`, `Y`, `R`) and hyper-lipophilic trapping aromatics (`Me_Phe(3-Cl)`, `Nal`).",
            "**O-alkylation converts polar serine/tyrosine liabilities into assets:** `Ser(tBu)` achieves 95.8% permeability (−4.59) and `meY` gains +0.71 log over `Y`.",
            "**Always audit monomer connectivity before mining cyclic peptide libraries:** Side-chain lactams, thioethers, and lariat caps alter functional-group identity completely (`D` in `2013_CHUGAI`).",
        ],
    )

    doc.add_box(
        "Box 3. Polar Heterocycles vs. Unshielded Donors — Buying Solubility Without Killing Flux",
        [
            "Medicinal chemists frequently hesitate to add *any* polar atom when optimizing permeability. Our hydration thermodynamics (Table 3) and MMP atlas (Table 2) demonstrate why **polar H-bond acceptors (ethers, esters, tertiary amides, N-alkyl triazoles, pyridines, pyrimidines, morpholines)** belong in a completely different biophysical category from **unshielded H-bond donors (phenols, primary amides, alcohols, secondary amides)**.",
            "Replacing a phenyl ring with a pyridine costs only ~1.5–2.5 kcal/mol in incremental desolvation (and *improves* permeability by up to +1.81 log above " + M_LOGP + " 4.5 by preventing lipid-core trapping), while lowering " + M_LOGP + " by ~0.6–1.3 units to boost kinetic solubility and reduce CYP inhibition. In contrast, introducing a single exocyclic phenolic O–H or primary –CONH₂ imposes a 6.3–9.7 kcal/mol desolvation hit that routinely erases 1–2 orders of magnitude of passive flux. **Rule:** Spend your TPSA budget on *non-donor* heterocycles and masked acceptors, reserving H-bond donors strictly for essential target pharmacophores or internally hydrogen-bonded ring positions.",
        ],
        variant="green",
    )

    # =========================================================================
    # SECTION 5
    # =========================================================================
    doc.add_h2(
        "sec5",
        "5. Stereochemistry, Backbone Geometry, and Dynamic Chameleonicity",
        "5. Stereochemistry & Chameleonicity",
    )

    doc.add_p(
        "Nothing illustrates the breakdown of two-dimensional QSAR more vividly than **exact stereoisomer "
        "permeability cliffs**: diastereomeric macrocycles sharing identical molecular formula, identical "
        "heavy-atom graph, identical InChIKey-14 connectivity, and identical 2D TPSA, HBD, HBA, and " + M_LOGP + ", "
        "yet differing by 10- to 120-fold in membrane permeability [9,12,23,37,40,41,45]. Across our 3,444-compound PAMPA "
        "corpus, we identified **95 exact InChIKey-14 stereoisomer pairs** (median " + M_DY + " = 0.28 log, "
        "max = 2.08 log, 120×), including **42 substantial cliffs** (" + M_DY + " ≥ 0.30, median 0.67), "
        "**29 major cliffs** (" + M_DY + " ≥ 0.50, median 0.82), and **6 extreme cliffs** (" + M_DY + " ≥ 1.00). "
        "Extending this audit to **7,445 single-residue L → D stereoisomer pairs** in train-disjoint CycPeptMPDB "
        "reveals a profound design principle: the *signed* median shift of L → D inversion is **−0.010 log** "
        "(21.3% improved ≥ +0.30 vs. 23.1% worsened ≤ −0.30)—proving there is **no universal preference for "
        "D-amino acids**—yet **44.4% of all single stereochemical flips alter permeability by ≥ 2×** (median "
        "magnitude " + M_DY + " = 0.26 log, IQR [0.11, 0.50]). Stereochemistry is thus a pure *conformational "
        "switch* whose sign depends entirely on whether a given D/L pattern stabilizes or breaks transannular "
        "intramolecular hydrogen bonds (IMHBs) and steric backbone shielding."
    )

    doc.add_table(
        headers=[
            "3D Conformational / Stereochemical Cliff Benchmark",
            "Pairs (n)",
            "2D TPSA Acc.",
            "IMHB Tight Shift (%)",
            "Zero-Fit `IMM1-GB`",
            "Zero-Fit `HCT_asym1`",
            "Pure 3D-ML Ensemble",
            "Physics-Residual 3D-GeoGNN",
        ],
        rows=[
            ["**Exact Stereoisomers (All InChIKey-14 pairs)**", "95", "0% (100% tied)", "75.0% (p=1.7×10⁻⁴)", "51.6%", "62.1% (p=0.002)", "49.5%", "**66.3%**"],
            ["**Exact Stereoisomers (|Δy| ≥ 0.30 log)**", "42", "0% (100% tied)", "**87.0%** (p=2.7×10⁻⁴)", "52.4%", "59.5%", "40.5%", "**69.0%**"],
            ["**Exact Stereoisomers (|Δy| ≥ 0.50 log)**", "29", "0% (100% tied)", "**83.3%** (p=0.0020)", "55.2%", "62.1% (p=0.027)", "41.4%", "**75.9%**"],
            ["**Exact Stereoisomers (|Δy| ≥ 1.00 log)**", "6", "0% (100% tied)", "50.0% (n=2 non-tied)", "83.3%", "83.3%", "50.0%", "**100.0%** (6/6)"],
            ["**Zero-Polar Conf. Cliffs (ECFP4 ≥ 0.85, ΔTPSA=0, |Δy| ≥ 0.8)**", "97", "0% (100% tied)", "50.7%", "78.4% (p<10⁻⁶)", "**86.6%** (p<10⁻⁶)", "43.3%", "77.3%"],
            ["**Zero-Polar Conf. Cliffs (ECFP4 ≥ 0.85, ΔTPSA=0, |Δy| ≥ 1.0)**", "76", "0% (100% tied)", "42.3%", "81.6% (p<10⁻⁶)", "**88.2%** (p<10⁻⁶)", "43.4%", "75.0%"],
            ["**Core Conformational Cliffs (Benchmark Panel)**", "89", "0% (100% tied)", "—", "80.9%", "**91.0%**", "46.1%", "78.7%"],
        ],
        caption="Table 4. Mechanistic Physics Signatures and Model Direction Accuracy Across Exact Stereoisomer and Zero-Polar-Delta Conformational Cliffs (2D TPSA Ties on 100% of Pairs).",
        align=["left", "right", "center", "center", "right", "right", "right", "right"],
        compact=True,
    )

    doc.add_p(
        "Table 4 illuminates the exact biophysical mechanism governing stereochemical cliffs. Across the 42 "
        "exact stereoisomer cliffs with " + M_DY + " ≥ 0.30 (and 29 with ≥ 0.50), whenever the non-tied tight "
        "membrane-state IMHB count changes, the more permeable diastereomer possesses **more tight internal "
        "hydrogen bonds 87.0% and 83.3% of the time** (p = 2.7 × 10⁻⁴ and 0.0020), accompanied by reduced "
        "exposed donor SASA (median −1.96 to −12.2 " + M_A2 + " for ≥ 1.0 log cliffs) and reduced membrane 3D-PSA "
        "(median −4.61 to −9.61 " + M_A2 + "). Across the broader set of 97 zero-polar-delta conformational "
        "cliffs (ECFP4 ≥ 0.85, identical TPSA/HBD/HBA/heavy-atom count, " + M_DY + " ≥ 0.80), a pure data-driven "
        "3D ML ensemble collapses to chance (43.3%), whereas zero-fit asymmetric Born desolvation (`HCT_asym1`) "
        "achieves **86.6–91.0% direction accuracy** and the physics-residual 3D model reaches **75.9% on exact "
        "stereoisomer cliffs** (100% on the 6 cliffs ≥ 1.0 log)!"
    )

    doc.add_figure(
        9,
        "media/medchem_playbook/figM_R3_monomer_and_stereo_cliffs.png",
        "CycPeptMPDB Monomer Building-Block Atlas and Identical-2D Stereoisomer Cliffs",
        "Panel A displays capped structures and median PAMPA shifts for top CycPeptMPDB boosters (teal) versus polar and lipophilic-trap killers (coral/amber). Panel B displays two verified exact InChIKey-14 stereoisomer pairs where chiral inversion alone shifts PAMPA by 3.2× to 120× at zero change in 2D TPSA.",
        "Composite RDKit structural gallery bridging monomer SAR and stereochemical folding. **(A)** Top permeability-enhancing monomers (`meI`, `meF`, `Ser(tBu)`, `Pr_Gly`) contrasted with dual-tail killers (`Q`, `Y` polar desolvation vs. `Me_Phe(3-Cl)`, `Nal` hydrocarbon-core trapping). **(B)** Two verified exact diastereomer cliffs: **`MC-3459` vs. `MC-3469`** (17-membered cyclic peptide, identical TPSA = 139.9 " + M_A2 + ", HBD = 5; a single stereocenter flip `S,S,S,S → S,S,S,R` at the tyrosine residue crashes PAMPA **120×**, −5.96 → −8.04) and **`MC-3716` vs. `MC-3720`** (16-membered cyclic peptide, identical TPSA = 99.3 " + M_A2 + ", HBD = 4; inverting two of three ring stereocenters `S,S,R → R,R,R` converts `MC-3716` into a true diastereomer that abolishes transannular IMHBs from 0.48 → 0.00, expands 3D-PSA by +9.8 " + M_A2 + " [83.6 → 93.4 " + M_A2 + "], and drops PAMPA **3.2×**, −4.40 → −4.90).",
        [
            "**1,5- and 1,7-IMHB turns are stereochemistry-gated:** Classic β- and γ-turn motifs in 16–22-membered rings require alternating D/L or strategically placed Pro/N-Me turn inducers (`MC-3716` vs. `MC-3720`); flipping stereocenters in a diastereomer can snap the turn open.",
            "**Run a virtual stereoisomer scan before pruning polar target-binding groups:** Because 44.4% of L → D flips in cyclic peptides shift flux by ≥ 2×, testing diastereomeric cores with `HCT_asym1` and physics-residual 3D scoring is an extraordinarily high-ROI early-discovery filter.",
            "**Watch the ring-size transition carefully:** Across 12,114 macrocycles, permeability dips across 14–15-membered rings (where amide crowding restricts clean transannular IMHB geometry: PAMPA median −6.40 to −6.68) and then *rebounds* in 18–24-membered cyclic peptides (median −5.60 to −5.73) where rings gain enough conformational freedom to fold chameleonic β-hairpins.",
        ],
    )

    doc.add_h3("Experimental EPSA Directly Validates Dynamic Polar Surface Burial")
    doc.add_p(
        "Supercritical fluid chromatography **experimental polar surface area (EPSA)** provides the gold-standard "
        "experimental readout of effective polarity in a low-dielectric membrane-mimetic environment [24,25]. "
        "Across all **54 deduplicated train-disjoint CycPeptMPDB peptides** with measured EPSA (56 total records "
        "in our Section 9 validation cohort), **100.0% exhibit EPSA strictly lower than 2D TPSA**! Median "
        "experimental EPSA is just **76.5 " + M_A2 + "** (IQR 16.3) despite a median 2D TPSA of **169.9 " + M_A2 + "**—a "
        "median polar burial of **−96.9 " + M_A2 + "** (median EPSA/TPSA ratio = **0.413**). Remarkably, 2D TPSA "
        "barely correlates with experimental EPSA (" + M_RHO + " = +0.279 on n = 54; +0.244 on n = 56). "
        "Extreme chameleons such as CycPeptMPDB ID 1863 (`2017_Price`, MW 1,019 Da, 2D TPSA 238.3 " + M_A2 + ", "
        "4 HBD) bury **−177.3 " + M_A2 + "** of polar surface area to register an experimental EPSA of just "
        "**61.0 " + M_A2 + "**—comparable to a Ro5 small molecule! As detailed in Section 9, our hydration-unified "
        "zero-fit implicit-membrane barrier (`IMM1-GB + HCT(1.00/1.00)`) predicts experimental EPSA at "
        "**" + M_RHO + " = +0.799 (Pearson r = +0.812)** with zero fitting, quantitatively proving that 3D "
        "bilayer desolvation captures genuine chameleonic polar shielding."
    )

    doc.add_box(
        "Box 4. When N-Methylation Hurts Instead of Helps",
        [
            "Selective N-methylation is rightly celebrated as the workhorse tactic of cyclic peptide optimization [9,26], improving permeability in 45–51% of exposed-donor MMPs (Table 2). Yet in **9–15% of matched pairs, N-methylation degrades permeability by ≥ 2×** (e.g., exact single-atom edit `MC-0278 → MC-0816`, −0.83 log, 6.8× drop). Three recurring physical mechanisms explain when N-methylation backfires:",
            "**1. Breaking an Existing Transannular or Local IMHB:** If the targeted amide N–H is already internally hydrogen-bonded (low " + M_Q2B + ") or stabilizes a flanking polar substituent (`MC-0278 → MC-0816`, amide–diol H-bond; `MC-3731 → MC-3737`, transannular IMHB dropping 0.35 → 0.00), replacing the proton with a methyl group destroys the intramolecular tether, springs the macrocycle open, and exposes *two or more* previously buried carbonyls or neighboring donors.",
            "**2. Inducing Unfavorable *cis*-Amide Steric Clash:** N-methylation lowers the *trans*/*cis* amide isomerization barrier and introduces A¹˒³ allylic strain with flanking α-branched side chains (Val, Ile, Thr), occasionally forcing polar backbone carbonyls outward into a high-dipole open conformer.",
            "**3. Pushing a Lipophilic Lead Over the cLogP 5.0 Trap Cliff:** Each N-Me adds ~+0.34 " + M_LOGP + " units. On an already greasy 1-HBD scaffold operating near or above " + M_LOGP + " 4.5–5.0, eliminating a weakly exposed N–H yields minimal desolvation gain while pushing the analog deeper into the hydrocarbon-core trapping zone (" + M_DG_TRAP + " > 2.0 kcal/mol). **Rule:** N-methylate *only* solvent-exposed amides (top-ranked " + M_Q2B + ") on scaffolds with " + M_LOGP + " < 4.5.",
        ],
        variant="warn",
    )

    # =========================================================================
    # SECTION 6
    # =========================================================================
    doc.add_h2(
        "sec6",
        "6. The Lipophilicity Bell Curve, Membrane Trapping, and the Macrocycle MPO Window",
        "6. Lipophilicity Bell Curve & MPO",
    )

    doc.add_p(
        "Classical Overton-rule intuition treats lipophilicity as monotonically beneficial for passive membrane "
        "diffusion. Across all 12,114 macrocycles—spanning artificial PAMPA filters, living Caco-2/MDCK "
        "monolayers, and CycPeptMPDB cyclic peptides—the true relationship is a **sharp inverted-U bell curve** "
        "bounded by polar desolvation on the left and hydrocarbon-core membrane trapping on the right (Table 5, "
        "Figure 4C). Resolving both tails of this bell curve prevents two of the costliest strategic errors in "
        "lead optimization."
    )

    doc.add_table(
        headers=[
            M_LOGP + " Bin",
            "Rzepiela PAMPA (3,220) Med / %Perm",
            "Pooled PAMPA (3,444) Med / %Perm",
            "IMM1-GB Barrier / Trap (kcal/mol)",
            "Cellular Passive Caco-2 (ER≤2) Med / %Perm",
            "CycPeptMPDB PAMPA (6,860†) Med / %Perm",
        ],
        rows=[
            ["**< 0**", "**−7.16** / 3.0% (n=66)", "−6.72 / 22.0%* (n=109)", "18.54 / 0.00", "−5.96 / 50.0% (n=2)", "−6.66 / 42.0% (n=50)"],
            ["**0 – 1**", "−7.00 / 4.8% (n=186)", "−7.00 / 7.5% (n=199)", "13.11 / 0.32", "−6.12 / 0.0% (n=1)", "−5.55 / 63.2% (n=182)"],
            ["**1 – 2**", "−6.82 / 13.3% (n=347)", "−6.80 / 18.1% (n=441)", "11.08 / 0.48", "−4.88 / 80.0% (n=10)", "−6.25 / 43.7% (n=924)"],
            ["**2 – 3**", "−6.37 / 37.5% (n=686)", "−6.29 / 39.4% (n=728)", "9.40 / 0.66", "−5.04 / 70.0% (n=10)", "−5.69 / 69.9% (n=3,332)"],
            ["**3 – 4**", "−5.86 / 56.7% (n=956)", "−5.86 / 56.6% (n=973)", "6.72 / 0.88", "**−4.42** / 95.5% (n=22)", "**−5.48** / **83.9%** (n=1,646)"],
            ["**4 – 5**", "**−5.46** / **76.6%** (n=661)", "**−5.46** / **76.5%** (n=667)", "4.98 / 1.10", "**−4.43** / 92.9% (n=14)", "−5.64 / 73.2% (n=583)"],
            ["**5 – 6**", "−5.63 / 74.3% (n=261)", "−5.63 / 74.1% (n=262)", "3.77 / **1.42**", "−4.49 / 100.0% (n=12)", "**−6.99** / **30.6%** (n=108)"],
            ["**≥ 6**", "**−5.75** / **61.4%** (n=57)", "**−5.73** / **64.6%** (n=65)", "3.27 / **1.94**", "**−6.23** / **50.0%** (n=6)", "**−7.00** / **31.4%** (n=35)"],
        ],
        caption="Table 5. Multi-Assay Lipophilicity Bell Curve Across PAMPA, Cellular Passive Caco-2, and CycPeptMPDB (*Pooled PAMPA cLogP < 0 is inflated by external pre-selected studies; †n = 6,860 unique train-disjoint InChIKey-27 uncensored entries with PAMPA > −9.99, excluding 271 censored −10.0 values from the 7,131 total in Table 1; Section 9's multi-record pool holds 6,883 uncensored rows).",
        align=["center", "center", "center", "center", "center", "center"],
        compact=True,
    )

    doc.add_h3("Unpacking Both Tails: External-Study Artifact at cLogP < 0 vs. Universal Trapping Above cLogP 5.0")
    doc.add_p(
        "**Left Tail (" + M_LOGP + " < 0) — Composition Artifact Resolved:** A naive plot of pooled PAMPA "
        "(N = 3,444) shows a puzzling uptick below " + M_LOGP + " = 0 (mean −6.68, 22.0% permeable vs. −6.92, "
        "7.5% at " + M_LOGP + " 0–1). Source-level decomposition completely resolves this paradox: inside the "
        "homogeneous Rzepiela industrial library (n = 66), permeability decays strictly monotonically to "
        "**−7.16 (only 3.0% permeable)** with high barriers (median " + M_DG_BIL + " = 16.6 kcal/mol). The "
        "apparent pooled rebound is caused exclusively by 43 external literature macrocycles (mean −6.01, "
        "51.2% permeable), chiefly 24 perfluorinated bicyclic/peptidic macrocycles from `10.1021/jacs.6c01490` "
        "(median −5.89, 66.7% permeable despite median TPSA 297 " + M_A2 + " and " + M_LOGP + " −1.76, where "
        "C(F)₂ bridges and rigid bicyclic architecture modulate local polarity) and 14 patent structures from "
        "`WO2024191821A1` (median −6.30). For standard discovery scaffolds, operating below " + M_LOGP + " = 1.0 "
        "remains overwhelmingly impermeable unless specialized chameleonic or paracellular pathways apply."
    )

    doc.add_p(
        "**Right Tail (" + M_LOGP + " > 5.0) — Universal Membrane Trapping & Poor Recovery:** Unlike the left "
        "tail, the right-side turnover replicates across **every single corpus and assay platform**. In PAMPA "
        "(3,444), flux peaks at " + M_LOGP + " 4.0–5.0 (−5.46, 76.5% permeable) and declines steadily through "
        "5–6 (−5.63) and ≥ 6 (−5.73, 64.6%; within-bin " + M_RHO + "(" + M_LOGPE + ", " + M_LOGP + ") = −0.253 "
        "in both neutral and charged cohorts) as IMM1-GB interfacial trapping (" + M_DG_TRAP + ") rises nearly "
        "six-fold from 0.32 to 1.94 kcal/mol (and 16× deeper at the upper quartile). In **CycPeptMPDB PAMPA**, "
        "the turnover is even sharper: permeability peaks at **" + M_LOGP + " 3.0–4.0 (−5.48, 83.9% permeable)** "
        "and then collapses by **−1.51 log units (32×!)** at " + M_LOGP + " 5.0–6.0 (**−6.99, 30.6% permeable**), "
        "mirroring the catastrophic failure of hyper-lipophilic monomers `Me_Phe(3-Cl)` and `Nal` (Section 4). "
        "In **Passive Caco-2 (ER ≤ 2)**, permeability plateaus at −4.42 to −4.49 across " + M_LOGP + " 3–6 before "
        "plummeting to **−6.23** at " + M_LOGP + " ≥ 6.0 as bilayer retention, nonspecific plastic binding, and "
        "precipitation choke receiver-chamber recovery [16,27,48,49]."
    )

    doc.add_figure(
        10,
        "media/medchem_playbook/figM_P2_macrocycle_mpo_compass.png",
        "The Macrocycle Multiparameter Optimization (MPO) Compass",
        "Locate the central teal oral bRo5 sweet spot (cLogP 2.5–4.2, HBD ≤ 3 or IMHB-shielded) and trace outward along the five competing ADME/potency axes (Passive Permeability, Target Potency, P-gp Efflux Avoidance, Metabolic/CYP Stability, Aqueous Solubility) to see how each medicinal chemistry lever balances competing liabilities.",
        "Strategic multiparameter optimization (MPO) compass for oral macrocyclic drug discovery. While isolated PAMPA flux peaks near " + M_LOGP + " 4.5–5.0, real oral candidates must simultaneously satisfy five orthogonal constraints: **(1) Passive Permeability** (low " + M_DG_BIL + " and " + M_DG_TRAP + "), **(2) Aqueous Solubility** (eroding steeply above " + M_LOGP + " 4.0 and high crystal packing), **(3) Metabolic / CYP3A4 Stability** (oxidative liability surges above " + M_LOGP + " 4.2, especially on exposed N-Me and electron-rich aromatics), **(4) P-gp Efflux Avoidance** (triggered by high `N+O ≥ 8`, high HBA, and high barrier), and **(5) Target Potency** (often demanding exposed pharmacophoric H-bonds). Five actionable levers reconcile these vectors inside the **oral bRo5 sweet spot (" + M_LOGP + " 2.5–4.2, HBD ≤ 3 or IMHB-masked)**.",
        [
            "**Target cLogP 2.5–4.2 rather than the PAMPA peak at 4.8:** For 450–900 Da macrocycles, " + M_LOGP + " 2.5–4.2 (and 3.0–4.0 for large cyclic peptides) captures >80% of maximum passive flux while preserving kinetic solubility, lowering plasma protein binding (PPB), and avoiding CYP3A4/membrane-trapping cliffs.",
            "**Use polar heterocycles and conformational chameleonicity to decouple solubility from permeability:** Pyridine/pyrimidine/morpholine handles and transannular IMHBs let molecules stay soluble at pH 7.4 without inflating " + M_DG_BIL + ".",
            "**Guard N-methyl groups against metabolic demethylation:** N-Me caps dramatically aid permeability (Section 3), but excessive N-methylation accelerates CYP3A4 N-demethylation; combine selective N-Me with strategic stereochemical IMHBs and deuteration/steric flanking where metabolic turnover dominates.",
        ],
    )

    doc.add_box(
        "Box 5. Why Chasing the PAMPA Peak at cLogP 4.8 Is Often an MPO Mirage",
        [
            "In early lead optimization, teams routinely celebrate an analog that jumps from PAMPA −6.0 to −5.2 after adding a chloro-phenyl or *tert*-butyl-benzyl substituent—pushing " + M_LOGP + " from 3.8 to 4.9. In isolation, PAMPA (often run with 1–5% DMSO co-solvent and sink surfactants) rewards that edit.",
            "Yet the moment that lead enters living Caco-2 cells, microsomal stability, and oral PK profiling, **four hidden taxes arrive simultaneously**: (1) kinetic aqueous solubility drops 10–100×, creating dissolution-limited oral absorption; (2) CYP3A4 clearance and time-dependent inhibition spike sharply above " + M_LOGP + " 4.2 [28]; (3) free fraction in plasma (*f*ᵤ) collapses below 0.1%, erasing unbound target coverage; and (4) a single additional greasy edit pushes the series over the " + M_LOGP + " 5.0 wall where even PAMPA reverses downward! **Operational Discipline:** Treat " + M_LOGP + " = 4.2 as a soft MPO ceiling for non-peptidic/semi-peptidic macrocycles (and 4.0 for large cyclic peptides). Whenever flux is too low at " + M_LOGP + " = 3.8, solve it by *hiding an exposed HBD* (IMHB, stereocenter flip, selective N-Me) rather than bolting on grease.",
        ],
        variant="danger",
    )

    # =========================================================================
    # SECTION 7
    # =========================================================================
    doc.add_h2(
        "sec7",
        "7. Ionization, Basicity (" + M_PKA + "), and Charge-State Chemistry",
        "7. Ionization, pKa & Charge State",
    )

    doc.add_p(
        "Basic amines are ubiquitous in macrocyclic drug discovery—serving as salt-bridge pharmacophores, "
        "solubility enhancers, and synthetic handles—yet their effect on membrane permeability is one of the "
        "most frequently misunderstood relationships in bRo5 SAR. As highlighted in Box 1 and Figure 7C, "
        "**unstratified global averages create a severe Simpson's paradox**: across all 3,444 PAMPA macrocycles, "
        "dications (" + M_Q74 + " = +2, n = 163) exhibit a *higher* median permeability (−5.69, 63.8% permeable) "
        "than neutral molecules (" + M_Q74 + " = 0, n = 1,805, −6.03, 48.9% permeable) or monocations (+1, "
        "n = 1,453, −6.06, 48.6%). Why? Because in the Rzepiela industrial corpus, basic amine libraries were "
        "built on dramatically less polar scaffolds—dications carry a median TPSA of **66.9 " + M_A2 + "** and " +
        M_LOGP + " of **3.84**, compared to **93.9 " + M_A2 + "** and **3.18** for neutrals (a 27.0 " + M_A2 + " "
        "confounding advantage!)."
    )

    doc.add_p(
        "Controlling for scaffold polarity via **tight local matched molecular pairs** completely reverses the "
        "illusion and exposes the true causal thermodynamic penalty of ionization (Figure 7C): across **401 "
        "tight TPSA-matched pairs** (|ΔTPSA| ≤ 5 " + M_A2 + ", |ΔHA| ≤ 3), converting a neutral group into a "
        "pH 7.4 monocation (" + M_Q74 + ": 0 → +1) reduces PAMPA permeability by a median of **−0.500 log "
        "units (3.2× slower; 58.6% worsened, p = 2.2 × 10⁻²³)**—and by −0.398 log across 1,185 broader "
        "unconfounded pairs (p = 1.6 × 10⁻⁴⁶). Adding a second protonated basic HBD amine (" + M_Q74 + ": "
        "+1 → +2 with ΔHBD ≥ 1, n = 24) imposes a further **−0.631 log penalty (4.3× slower; 70.8% worsened, "
        "p = 8.3 × 10⁻⁴)**, consistent with the 125× dication cliff (`MC-2237 → MC-3384`, Figure 6) and the "
        "high energetic cost of transferring or deprotonating two cationic centers at the membrane interface "
        "(where our models systematically over-predict polycations " + M_Q74 + " ≥ +2/+3 by +0.35 log unless "
        "interfacial " + M_PKA + " shifts are explicitly penalized). Notably, in living **Caco-2/MDCK cells**, "
        "monocations (" + M_Q74 + " = +1, median −5.06, 83.5% permeable) frequently outperform neutrals "
        "(−5.61, 67.4%) partly due to favorable electrostatic attraction to negatively charged phosphatidylserine "
        "headgroups and lower TPSA (91.9 vs. 111.8 " + M_A2 + "), but dications (+2, −5.32) and trications "
        "(+3, −5.93) still degrade systematically."
    )

    doc.add_table(
        headers=[
            "Amine / Basic Chemotype",
            "PAMPA 3,444 n / Med y / %Perm",
            "PAMPA % Charged (" + M_Q74 + " ≥ 1 / ≥ 2)",
            "Cellular 757 n / Med y / %Perm",
            "Cellular Med ER (% ER > 2)",
            "Medicinal Chemistry Basicity & Design Guidance",
        ],
        rows=[
            ["**Morpholine** (pKₐ ≈ 6.5–7.4)", "604 / **−5.68** / **66.2%**", "32.8% / 1.7%", "—", "—", "Gold-standard attenuated base; mostly neutral at interface, 0 HBD."],
            ["**β-Fluoro / α-CF₃ Amine** (pKₐ ≈ 6.0–7.5)", "—", "—", "18 / **−5.16** / **94.4%**", "—", "Surgical inductive pKₐ tuning (−1.5 to −2.5 units); elite cellular flux."],
            ["**Benzylamine** (pKₐ ≈ 8.2–9.0)", "967 / −5.85 / 55.3%", "100.0% / 15.9%", "77 / **−4.66** / **89.6%**", "0.76 (33.3%)", "Lower pKₐ than alkylamines + aromatic shielding; strong cellular transfer."],
            ["**Pyridine / Basic Azine** (pKₐ ≈ 4.5–5.5)", "1,392 / −5.94 / 53.0%", "46.1% / 4.1%", "349 / −5.43 / 73.1%", "4.02 (55.3%)", "Neutral at pH 7.4; monitor `N+O` count in Caco-2 for P-gp efflux."],
            ["**Piperazine** (bis-basic, pKₐ ≈ 8.5–9.5)", "122 / −6.06 / 48.4%", "97.5% / **49.2%**", "26 / −4.95 / 76.9%", "—", "High dication risk (49% q≥+2); N-acylate or N-sulfonyl-cap second N."],
            ["**Piperidine / Pyrrolidine** (pKₐ ≈ 9.5–10.5)", "1,141 / −6.30 / 41.0%", "54.3% / 7.3%", "296 / −5.76 / 59.1%", "1.40 (41.2%)", "Strongly basic; attenuate with β-F, 3-OMe, or morpholine swap."],
            ["**Acyclic Aliphatic Amine** (pKₐ ≈ 9.5–10.5)", "291 / −6.32 / 44.3%", "99.0% / 1.4%", "135 / −5.31 / 74.8%", "2.00 (48.3%)", "High pKₐ + conformational entropy + elevated P-gp efflux (48% ER>2)."],
            ["**Aniline / Heteroaryl-NH₂**", "61 / **−6.60** / **36.1%**", "54.1% / 6.6%", "72 / −5.71 / 77.8%", "1.40 (40.0%)", "Two exposed N–H donors plus mutagenicity/metabolic alert; replace or cap."],
            ["**No Basic Amine (Neutral Control)**", "1,778 / −6.02 / 49.3%", "0.0% / 0.0%", "408 / −5.66 / 65.0%", "1.61 (47.4%)", "Reference neutral distribution (higher median TPSA 93.7–105.2 Å²)."],
        ],
        caption="Table 6. Quantitative Amine Chemotype Permeability & Efflux Hierarchy Across 3,444 PAMPA and 757 Cellular Macrocycles.",
        align=["left", "center", "center", "center", "center", "left"],
        compact=True,
    )

    doc.add_h3("The Basicity Attenuation Toolkit & Anionic/Zwitterionic Liabilities")
    doc.add_p(
        "Table 6 delivers an immediately actionable medicinal chemistry toolkit for basic macrocycles. "
        "Because passive core crossing scales exponentially with the neutral fraction <<<i>f</i><sub>0</sub> = "
        "(1 + 10<sup>p<i>K</i><sub>a</sub> &minus; 7.4</sup>)<sup>&minus;1</sup>@@@$f_0 = (1 + 10^{\\text{p}K_a - 7.4})^{-1}$>>, "
        "lowering an amine's " + M_PKA + " from 9.8 (piperidine/acyclic alkylamine) into the **6.8–7.8 window** "
        "raises the neutral interfacial population 100-fold while retaining enough basicity at acidic endosomal "
        "or aqueous dissolution pH to preserve solubility [29,30]. Four proven structural swaps achieve this cleanly:"
    )

    doc.add_ul([
        "**Piperidine → Morpholine (Δ" + M_PKA + " ≈ −2.5 units):** In PAMPA 3,444, morpholine-bearing macrocycles (n = 604) jump **+0.62 log units** over piperidine/pyrrolidine analogs (−5.68 vs. −6.30; 66.2% vs. 41.0% permeable) because only 32.8% remain protonated at pH 7.4.",
        "**β-Fluorination / β-Difluorination / α-CF₃ Substitution (Δ" + M_PKA + " ≈ −1.5 to −3.0 units):** Introducing an inductive fluorine two bonds from the basic nitrogen suppresses protonation without adding H-bond donors or heavy-atom bulk; in our 757-compound cellular dataset, β-fluoro/α-CF₃ amines (n = 18) achieve a remarkable **94.4% cellular permeability** (median −5.16).",
        "**Oxetane, β-Ether, or Spiro-Azetidine Bioisosteres (Δ" + M_PKA + " ≈ −1.0 to −2.0 units):** Replacing a piperidine methylene with an oxygen or strained 4-membered ring attenuates basicity while improving metabolic stability and reducing hERG risk.",
        "**Anionic (" + M_Q74 + " = −1) and Zwitterionic Liabilities:** Free carboxylic acids (" + M_PKA + " ≈ 4.0–4.5) are >99.9% ionized at pH 7.4 and face an additional electrostatic repulsion from negatively charged membrane headgroups. In Cellular Caco-2, anionic macrocycles (n = 6) suffer a severe median drop to **−6.73 (only 33.3% permeable)** with high barriers (median 17.9 kcal/mol). Zwitterions carrying both a basic amine and a free acid suffer dual desolvation penalties unless they form a tight intramolecular salt bridge/IMHB (as in specialized clinical macrolides or fluoroquinolones) or are delivered as ester/acylsulfonamide prodrugs (bioisosteres raising " + M_PKA + " into the 5.5–7.0 range).",
    ])


# ===========================================================================
# Content Assembly: Sections 8 and 9
# ===========================================================================

def _build_sec8_and_9(doc: DocBuilder) -> None:
    # =========================================================================
    # SECTION 8
    # =========================================================================
    doc.add_h2(
        "sec8",
        "8. Living Monolayers (Caco-2 & MDCK) and Quantitative P-gp Efflux SAR",
        "8. Cellular Monolayers & P-gp Efflux",
    )

    doc.add_p(
        "Artificial PAMPA filters isolate passive lipid-bilayer diffusion, whereas oral absorption in humans "
        "requires crossing living epithelial monolayers expressing tight junctions, unstirred water layers, "
        "metabolizing enzymes, and ATP-binding cassette (ABC) efflux transporters—principally **P-glycoprotein "
        "(P-gp / MDR1 / ABCB1)** and BCRP [31–33]. To quantify how rigorously PAMPA-derived 3D bilayer physics "
        "translates into cellular reality, we evaluated our PAMPA-trained models **strictly zero-shot** (zero "
        "cellular training labels ever seen) across **757 unseen cellular macrocycles** (410 Caco-2 + 347 MDCK; "
        "99.1% scaffold-novel at ECFP4 Tanimoto < 0.50 relative to the 3,444-compound PAMPA corpus) and conducted "
        "a dedicated P-gp efflux structure–activity analysis across all **N = 138 Caco-2 macrocycles** with "
        "measured bidirectional efflux ratios (<<ER = <i>P</i><sub>app, B&rarr;A</sub> / <i>P</i><sub>app, A&rarr;B</sub>@@@$\\text{ER} = P_{\\text{app, B}\\to\\text{A}} / P_{\\text{app, A}\\to\\text{B}}$>>)."
    )

    doc.add_figure(
        11,
        "media/medchem_playbook/figM6_cellular_translation_gate.png",
        "Zero-Shot Translation Gate from Artificial PAMPA to Living Caco-2 and MDCK Monolayers",
        "Follow the left-to-right translation architecture: passive membrane physics carries directly from PAMPA into cellular monolayers once you apply two essential gates—(1) correcting the systematic +0.3 to +1.0 log assay-scale offset via 2–5 Empirical-Bayes cellular anchors, and (2) separating passive diffusion failure from active P-gp efflux (ER > 2).",
        "Mechanistic workflow governing zero-shot PAMPA-to-cellular translation across 757 unseen Caco-2 and MDCK macrocycles. Passive bilayer desolvation governs transcellular ranking in both PAMPA and efflux-free monolayers (achieving **ROC-AUC = 0.882** on passive Caco-2 and **" + M_RHO + " = +0.67–0.71** within unseen patent MDCK series), while active P-gp/MDR1 efflux acts as an orthogonal directional filter that suppresses apical-to-basolateral (`A → B`) transport and elevates basolateral-to-apical (`B → A`) flux.",
        [
            "**Never pool A → B and B → A cellular measurements:** In efflux-active monolayers (MDCK-MDR1 / Caco-2), `B → A` is pump-accelerated (median −4.5) while `A → B` is pump-suppressed (median −5.9); pooling directions corrupts both QSAR models and SAR decisions.",
            "**Expect a +0.3 to +1.0 log upward shift from PAMPA to Caco-2:** Use zero-shot 3D scores for immediate *within-series ranking*, then apply 2–5 Empirical-Bayes cellular anchors (Section 10) for calibrated absolute " + M_LOGPAPP + " predictions.",
            "**Treat ER > 2 with low passive barrier as a distinct P-gp recognition problem:** Optimizing passive desolvation further will not rescue an efflux-trapped lead once " + M_DG_BIL + " is already below 8–10 kcal/mol.",
        ],
    )

    doc.add_figure(
        12,
        "media/medchem_playbook/figM7_cross_assay_caco2_mdck.png",
        "Quantitative Zero-Shot Cellular Benchmark Across 757 Unseen Caco-2 and MDCK Macrocycles",
        "Left panel compares zero-shot Spearman ρ across six external cellular cohorts (including passive Caco-2, charged Caco-2, and two modern pharmaceutical patent MDCK series); right panel plots measured Caco-2 log Papp against PAMPA-trained 3D predictions, color-coding passive (ER ≤ 2) vs. efflux-impacted (ER > 2) macrocycles.",
        "Zero-shot cellular validation across 757 unseen macrocycles (zero Caco-2 or MDCK labels used in training). **(Left)** Zero-fit `IMM1-GB PMF` nearly doubles standard `OBC2` on external Caco-2 (+0.609 vs. +0.314), sustains strong performance on charged Caco-2 macrocycles (`3D_Combo_Cal` **+0.649**, `PhysRes_3D_GeoGNN_v2` **+0.644**, AUC = 0.847 vs. `OBC2` collapse at +0.150), reaches **ROC-AUC = 0.882** (`r = +0.663`) on passive Caco-2 (`ER ≤ 2`, n = 77 vs. 2D TPSA AUC 0.718), and achieves **" + M_RHO + " = +0.714** on unseen patent MDCK series `US20250092063A` (n = 43) while `HCT_asym1` hits **+0.702** (near-zero bias −0.01) on `WO2021108628A1` (n = 40). **(Right)** Scatter of measured Caco-2 " + M_LOGPAPP + " vs. PAMPA-trained predictions visualizing the systematic +1.06 log assay-scale shift and clean separation of passive versus efflux-suppressed points.",
        [
            "**Implicit-membrane physics transfers cleanly across charged cellular macrocycles:** Standard continuum GB (`OBC2`) collapses (+0.150) on charged Caco-2 macrocycles, whereas membrane-slab IMM1-GB and physics-residual hybrids preserve " + M_RHO + " = +0.60–0.65.",
            "**Unseen patent MDCK projects show strong zero-shot ranking:** Even before measuring a single MDCK analog, 3D physics ranks analogs at " + M_RHO + " = +0.70–0.71 inside real industrial macrocycle series.",
            "**Efflux victims sit vertically below the passive parity line:** Comparing measured Caco-2 A → B against passive 3D predictions immediately flags compounds suffering P-gp subtraction.",
        ],
    )

    doc.add_h3("Quantitative P-gp Efflux SAR Across N = 138 Bidirectional Caco-2 Macrocycles")
    doc.add_p(
        "Among the 138 Caco-2 macrocycles with curated bidirectional efflux ratios, **61 (44.2%) are active "
        "P-gp substrates (ER > 2)** and **77 (55.8%) are passive (ER ≤ 2)**. Auditing 20 physicochemical and 3D "
        "conformational descriptors reveals a crisp, mechanistically interpretable hierarchy of P-gp recognition "
        "risk (Table 7, Figure 8C). Because P-gp binds substrates *from within the inner leaflet of the lipid "
        "bilayer* via a spacious hydrophobic cavity lined with polar hydrogen-bond-donating residues (Tyr, Gln, "
        "Ser, Asn) [34,35], efflux probability scales most strongly with **multi-point hydrogen-bond acceptor "
        "density (`N + O` and HBA) and bilayer desolvation barrier**—not raw molecular weight or isolated HBD count."
    )

    doc.add_table(
        headers=[
            "Rank & Descriptor",
            "ROC-AUC (ER > 2)",
            "Spearman " + M_RHO + " (log₁₀ ER)",
            "Med (ER ≤ 2 vs. ER > 2)",
            "Mann–Whitney p",
            "Actionable Efflux Risk Threshold (ER > 2 Rate)",
        ],
        rows=[
            ["**1. Bilayer Barrier (" + M_DG_BIL + ")**", "**0.758**", "**+0.475**", "6.73 vs. 9.14 kcal/mol", "2.1 × 10⁻⁷", "`Barrier > 10`: **71.8%** (n=39) vs. 33.3% (n=99)"],
            ["**2. Heteroatom Count (`N + O`)**", "**0.755**", "**+0.458**", "8.0 vs. 9.0", "1.8 × 10⁻⁷", "`N+O ≥ 8`: **55.1%** (n=107) vs. **6.5%** (n=31) — **8.5× jump!**"],
            ["**3. H-Bond Acceptors (HBA)**", "**0.741**", "+0.452", "6.0 vs. 7.0", "5.6 × 10⁻⁷", "`HBA ≥ 8`: **67.9%** (n=28) vs. 38.2% (n=110)"],
            ["**4. Fraction sp³ (" + M_FSP3 + ")**", "0.717", "+0.393", "0.48 vs. 0.58", "1.2 × 10⁻⁵", "`Fsp³ ≥ 0.40`: 51.3% (n=119) vs. 0.0% (n=19)"],
            ["**5. 2D TPSA**", "0.710", "+0.412", "92.1 vs. 110.0 " + M_A2, "2.4 × 10⁻⁵", "`TPSA > 90`: **56.6%** vs. **12.8%** (`>120`: 67.6%)"],
            ["**6. 3D Polar SASA (mem)**", "0.705", "+0.402", "101.5 vs. 127.2 " + M_A2, "3.7 × 10⁻⁵", "`3D-PSA > 110`: **58.3%** vs. 28.8%"],
            ["**7. Lipophilicity (" + M_LOGP + ")**", "0.647", "−0.386", "3.81 vs. 2.31", "3.1 × 10⁻³", "`cLogP < 3.0`: **62.9%** vs. 28.9% (slower passive refill)"],
            ["**8. Worst Exposed Donor (" + M_Q2B + ")**", "0.614", "+0.192", "0.044 vs. 0.057", "0.021", "`(q²/B)_max > 0.05`: 53.3% vs. 33.3%"],
            ["**9. Molecular Weight (MW)**", "0.574", "+0.089", "521.7 vs. 508.6 Da", "0.137 (ns)", "`MW > 600`: 51.4% vs. 41.6% (weak standalone driver)"],
            ["**10. Total HBD Count**", "0.535", "−0.028", "2.0 vs. 2.0", "0.471 (ns)", "Weak univariate filter inside narrow HBD 1–3 cellular sets"],
        ],
        caption="Table 7. Quantitative P-gp Efflux (ER > 2) Descriptor Hierarchy Across N = 138 Bidirectional Caco-2 Macrocycles (61 ER > 2 vs. 77 ER ≤ 2).",
        align=["left", "right", "right", "center", "right", "left"],
        compact=True,
    )

    doc.add_p(
        "Table 7 unveils a vital kinetic insight often missed in classic small-molecule guidelines: why is "
        "passive bilayer barrier (" + M_DG_BIL + ", AUC 0.758) the **#1 predictor of measured P-gp efflux ratio** "
        "even ahead of `N + O` (0.755) and HBA (0.741)? Because observed efflux ratio reflects a **kinetic race** "
        "between active pump extrusion (<<<i>P</i><sub>efflux</sub>@@@$P_{\\text{efflux}}$>>) and passive "
        "transmembrane re-entry (<<<i>P</i><sub>passive</sub>@@@$P_{\\text{passive}}$>>): "
        "<<ER &approx; 1 + <i>P</i><sub>efflux</sub> / <i>P</i><sub>passive</sub>@@@$\\text{ER} \\approx 1 + P_{\\text{efflux}} / P_{\\text{passive}}$>> "
        "[36]. Raising passive diffusion speed lowers measured ER by outrunning the transporter, whereas adding "
        "polar acceptors (`N + O ≥ 8`, `TPSA > 90`) simultaneously *slows* passive crossing and *strengthens* "
        "P-gp active-site recognition—producing the dramatic **8.5-fold jump in efflux incidence** (6.5% → 55.1%) "
        "the moment a macrocycle crosses `N + O = 8`!"
    )

    doc.add_figure(
        13,
        "media/medchem_playbook/figM_R4_passive_vs_pgp_efflux_pairs.png",
        "Matched Low-Barrier Caco-2 Passive Winners vs. P-gp-Trapped Analogs",
        "All four matched pairs possess low passive bilayer barriers (< 10 kcal/mol), meaning all eight compounds can physically cross lipid membranes—yet the right-hand analog in each pair suffers a 10× to 121× surge in P-gp efflux ratio (ER > 12).",
        "2×2 MCS-aligned RDKit gallery of verified low-barrier Caco-2 matched pairs decoupling passive diffusion from P-gp efflux (`10.1038/nchembio.2203`): **(Pair 1 — `MC-3562` vs. `MC-3564`, Tanimoto = 1.00 diastereomers)** Identical 2D structure (`N+O = 9`, TPSA 93.0 " + M_A2 + "), yet inverting a single ring methyl stereocenter jumps ER **18×** (1.09 → 19.4) while expanding exposed donor SASA (7.9 → 13.8 " + M_A2 + ") and dipole (1.01 → 1.50 D). **(Pair 2 — `MC-3658` vs. `MC-3680`)** Replacing an N-benzyl group (" + M_LOGP + " 4.68, ER = 0.28, " + M_LOGPAPP + " = −4.13) with a smaller N-methyl amine (" + M_LOGP + " 3.11) explodes ER **121×** (0.28 → 33.8) and drops A → B flux 17× (−4.13 → −5.36) even though MW drops by 76 Da! **(Pair 3 — `MC-3592` vs. `MC-3578`)** Swapping an N-propyl chain (`N+O = 7`, TPSA 71.1 " + M_A2 + ", ER = 1.33) for a methoxyacetyl amide (`N+O = 9`, TPSA 97.4 " + M_A2 + ", dipole 1.20 → 4.66 D) jumps ER **12.5×** (1.33 → 16.7). **(Pair 4 — `MC-3498` vs. `MC-3499`, 0 HBD)** Even with zero H-bond donors, adding a single ring ether/carbonyl oxygen (`N+O 8 → 9`, TPSA 92.1 → 101.3 " + M_A2 + ") triggers a **10.1× ER cliff** (1.22 → 12.4) and a 5.4× A → B flux loss (−4.29 → −5.02).",
        [
            "**P-gp recognizes 3D stereochemistry and dipole presentation, not just 2D counts:** Exact diastereomers (`MC-3562` vs. `MC-3564`) can switch from non-substrate (ER 1.09) to severe substrate (ER 19.4).",
            "**Keep `N + O ≤ 7` and `TPSA ≤ 90 Å²` whenever CNS penetration or efflux-free oral absorption is required:** Crossing `N + O = 8` (`MC-3592 → MC-3578`, `MC-3498 → MC-3499`) triggers P-gp even at HBD = 0.",
            "**Do not cut lipophilicity recklessly on P-gp-sensitive scaffolds:** Trimming a benzyl cap to N-methyl (`MC-3658 → MC-3680`) can unmask a basic amine to P-gp and collapse net A → B absorption.",
        ],
    )

    doc.add_box(
        "Box 6. Operational Diagnostic — Decoupling Passive Diffusion Failure from P-gp Efflux",
        [
            "When a macrocycle returns low Caco-2 or MDCK A → B permeability (< −5.7), consult a simple 2×2 matrix before designing the next synthesis wave:",
            "**Case A — Low PAMPA (< −6.0) OR High 3D Barrier (" + M_DG_BIL + " > 11 kcal/mol), Low ER (≤ 2):** Pure *passive diffusion failure*. Fix the worst exposed HBD (" + M_Q2B + "), run a D/L or N-Me scan, or reduce excess " + M_DG_TRAP + " if " + M_LOGP + " > 5.0.",
            "**Case B — High PAMPA (> −5.5) AND Low 3D Barrier (< 9 kcal/mol), High ER (> 2, and B → A >> A → B):** Pure *active P-gp efflux*. Confirm by repeating Caco-2 with a P-gp inhibitor (zosuquidar or elacridar): if A → B jumps >3×, stop chasing passive permeability and instead **trim `N + O` below 8, reduce HBA below 7, lower dipole moment, sterically shield basic amines, or scan diastereomers**.",
            "**Case C — High Barrier (> 11 kcal/mol) AND High ER (> 2):** *Compound kinetic trap* (slow passive diffusion lets P-gp clear the entire flux). Attack passive barrier first (cutting exposed HBD/HBA simultaneously helps both axes!).",
        ],
        variant="box",
    )

    # =========================================================================
    # SECTION 9
    # =========================================================================
    doc.add_h2(
        "sec9",
        "9. Independent Zero-Leakage Validation Across CycPeptMPDB (PAMPA, Caco-2, MDCK, RRCK & EPSA)",
        "9. Independent CycPeptMPDB Validation",
    )

    doc.add_p(
        "The ultimate stress test of any permeability framework is **strict zero-leakage generalization** to "
        "brand-new, much larger cyclic peptides from dozens of independent academic and pharmaceutical "
        "laboratories—with **zero retraining and zero parameter tuning**. Starting from all 8,466 rows in "
        "CycPeptMPDB v1.2 [19,20], we enforced an airtight leakage barrier: removing all **75 InChIKey-14 "
        "connectivity matches** to our 3,444-compound PAMPA training set (73 exact InChIKey-27 matches plus "
        "2 diastereomers) left 7,913 unique train-disjoint cyclic peptides (0 InChIKey-14 overlap with our "
        "757 cellular benchmark). From this pool we constructed a zero-selection-bias benchmark cohort of "
        "**N = 2,176 unique cyclic peptides** comprising 100% of all train-disjoint MDCK (64), RRCK (176; "
        "175 uncensored), EPSA (56), and all 51 literature/pharma papers with ≤ 250 compounds, plus stratified "
        "150-compound samples from each of the five giant libraries (`2020_Townsend`, `2021_Kelly`, `2013_CHUGAI`, "
        "`2016_Furukawa`, `2018_CHUGAI`; fixed seed 42). Critically, **83.7% (1,822 / 2,176) are strictly "
        "scaffold-novel (`ECFP4 Tanimoto < 0.50`, median Tanimoto = 0.394)**, and median MW jumps from 490 Da "
        "(training PAMPA) to **891–1,350 Da** (nearly 2–3× heavier!). Every single peptide was processed with "
        "100% MMFF94s conformational sampling and 100% AIMNet2 quantum-mechanical charges [50] (0 fallbacks), and "
        "detection-limit censored entries (recorded as `−10.0` in CycPeptMPDB: 75 PAMPA, 22 Caco-2, 1 RRCK) "
        "were strictly excluded from continuous rank correlations and evaluated separately via censored-vs-"
        "uncensored ROC-AUC."
    )

    doc.add_table(
        headers=[
            "Model Family & Method",
            "EPSA (n=56, 98% Nov) " + M_RHO + " / r",
            "Within-Lab PAMPA (16 labs) Med / Mean " + M_RHO,
            "Within-Lab Caco-2 (8 labs) Med / Mean " + M_RHO,
            "RRCK All / Novel (n=175 / 116) " + M_RHO,
            "Caco-2 MW≤1000 (n=194) " + M_RHO,
            "MDCK All / Novel (n=64 / 49) " + M_RHO,
            "PAMPA / Caco-2 Censored AUC",
        ],
        rows=[
            ["*2D Baseline:* `2D TPSA`", "+0.244 / +0.255", "+0.274 / +0.309 (14*)", "+0.237 / +0.273", "+0.583 / +0.435", "+0.411", "**+0.590** / **+0.545**", "0.544 / 0.230"],
            ["*3D Static:* `min 3D-PSA`", "+0.379 / +0.401", "+0.256 / +0.259", "+0.189 / +0.193", "+0.576 / +0.464", "+0.446", "+0.560 / +0.533", "— / —"],
            ["*Physics (Std):* `OBC2 (300K)`", "+0.508 / +0.452", "+0.133 / +0.149 (8/16)", "+0.173 / +0.173", "+0.418 / +0.357", "+0.408", "+0.282 / +0.169", "0.593 / 0.235"],
            ["*Physics (Zero-Fit):* `IMM1-GB PMF (0.85/0.85)`", "+0.647 / +0.626", "+0.325 / +0.314 (12/16)", "+0.326 / +0.319", "+0.561 / +0.465", "+0.558", "+0.456 / +0.444", "0.613 / 0.491"],
            ["*Physics (Unified):* **`IMM1-GB + HCT(1.00/1.00)`**", "**+0.799** / **+0.812**", "+0.283 / +0.325 (**15/16**)", "+0.364 / +0.331", "+0.533 / +0.444", "+0.539", "+0.431 / +0.424", "**0.639** / **0.664**"],
            ["*Physics (Cliff):* `HCT_asym1_kT40`", "+0.568 / +0.522", "+0.231 / +0.252 (13/16)", "+0.176 / +0.245", "+0.587 / +0.472", "+0.465", "+0.370 / +0.279", "0.600 / 0.266"],
            ["*ML-Only (3D):* `Pure3D_SVR`", "—", "+0.373 / +0.346 (15/16)", "+0.346 / +0.295", "+0.227 / +0.177", "+0.464", "+0.219 / +0.325", "— / —"],
            ["*ML-Only (3D):* `Pure3D_GeoGNN_v2`", "+0.680 / +0.671", "+0.382 / +0.365 (14/16)", "**+0.414** / **+0.466**", "+0.596 / +0.518", "+0.619", "+0.505 / +0.478", "0.613 / **0.878**"],
            ["*Hybrid (PhysRes):* `PhysRes_3D_GeoGNN_v2`", "+0.726 / +0.675", "+0.343 / +0.362 (**15/16**)", "+0.380 / +0.402", "+0.596 / +0.509", "+0.597", "+0.468 / +0.474", "0.623 / 0.700"],
            ["*Hybrid (Flagship):* **`3D_Combo_Cal_RMSE`**", "+0.697 / +0.674", "**+0.401** / **+0.395** (**15/16**)", "+0.380 / +0.395", "+0.613 / +0.536", "**+0.630**", "+0.520 / +0.525", "0.635 / 0.686"],
            ["*Hybrid (Rank):* **`3D_Combo_Rank`**", "—", "+0.363 / +0.380 (**15/16**)", "+0.365 / +0.365", "**+0.631** / **+0.554**", "**+0.630**", "+0.481 / +0.474", "— / —"],
        ],
        caption="Table 8. Independent Zero-Leakage Validation Across N = 2,176 Train-Disjoint CycPeptMPDB Cyclic Peptides (Zero Retraining; *2D TPSA is undefined NaN on constant-TPSA isomer sets `2024_Faris` n=207 and `2024_Koch` n=42; counts in parentheses indicate sources with ρ > 0.10).",
        align=["left", "center", "center", "center", "center", "center", "center", "center"],
        compact=True,
    )

    doc.add_h3("Four Landmark Scientific Findings From the Independent CycPeptMPDB Audit")
    doc.add_ol([
        "**Landmark Validation on Experimental EPSA (n = 56, 98.2% Novel):** Our hydration-unified zero-fit implicit-membrane barrier `IMM1-GB + HCT(1.00/1.00)` achieves **#1 performance overall at " + M_RHO + " = +0.799 [95% CI: +0.631, +0.902], Pearson r = +0.812**—crushing `2D TPSA` (+0.244, a **+0.555 Spearman leap!**), static `min 3D-PSA` (+0.379), standard `OBC2` (+0.508), and even standard `IMM1-GB (0.85/0.85)` (+0.647, r = +0.626) by **+0.152 Spearman (+0.186 Pearson)**! Removing the arbitrary 0.85 Born-radius scaling factor unifies hydration thermodynamics with bilayer transfer physics, simultaneously improving pooled PAMPA (+0.137 vs. +0.087), `PAMPA MW ≤ 750 Da` (**+0.411 #1 overall** vs. +0.357 and `2D TPSA` +0.168), censored `-10` detection-limit AUCs (0.639 / 0.664 vs. 0.613 / 0.491), and within-lab consistency (15/16 PAMPA labs > 0.10).",
        "**Resolution of the Inter-Lab PAMPA Protocol Simpson's Paradox & Standout Single-Lab Wins:** Pooling all 1,534 uncensored PAMPA peptides mixes heterogeneous protocols (`2013_CHUGAI` med MW 1,331 Da, med PAMPA −4.68 vs. `2021_Comeau` MW 445 Da, med PAMPA −6.78), collapsing pooled `2D TPSA` (+0.014) and `OBC2` (−0.004). Evaluated properly **within each of the 16 individual PAMPA laboratories** (n = 1,309), **`3D_Combo_Cal_RMSE` wins #1 overall (median " + M_RHO + " = +0.401, mean +0.395, N-weighted +0.343, 15/16 labs > 0.10)**, followed by `3D_Combo_Rank` (+0.363/+0.380), `PhysRes_3D_GeoGNN_v2` (+0.343/+0.362), and zero-fit `IMM1-GB + HCT(1.00)` (+0.283/+0.325, 15/16)—all decisively beating `OBC2` (+0.133, 8/16) and `2D TPSA` (which is undefined `NaN` on the constant-TPSA isomer libraries `2024_Koch` [n = 42: `Pure3D_SVR` **+0.556**, `3D_Combo_Cal` **+0.416**, `IMM1-GB` **+0.307**] and `2024_Faris` [n = 207: `Pure3D_SVR` **+0.148**, `3D_Combo_Cal` **+0.136**, `IMM1-GB + HCT(1.00)` **+0.105**]). Standout single-lab benchmarks include `2015_Wang` [40,41] PAMPA/Caco-2 (`3D_Combo` **+0.847 / +0.783**, `IMM1-GB+HCT(1.00)` **+0.819 / +0.716**), `2020_Townsend` [38] (`IMM1-GB` **+0.486 #1**), `2021_Kelly` [39] (`Pure3D_GeoGNN` **+0.511**, `PhysRes` **+0.452**), `2022_Bhardwaj` [37] PAMPA/Caco-2 (`PhysRes` **+0.421 / +0.392** vs. `2D TPSA` +0.248 / −0.022), and Chugai's clinical KRAS macrocycle series `2023_Ohta` [12] LUNA18 Caco-2 (all n = 310: `Pure3D_GeoGNN` **+0.375**, `PhysRes` **+0.306** vs. `2D TPSA` +0.205; unique n = 246: `3D_Combo_Rank` **+0.341 #1**).",
        "**Robust Zero-Shot Cellular Generalization (RRCK, Caco-2, MDCK):** On **RRCK** (n = 175 / novel 116), **`3D_Combo_Rank` ranks #1 overall (" + M_RHO + " = +0.631 [+0.531, +0.720], AUC ≥ −6.0 = 0.808, AUC ≥ −5.5 = 0.836; novel +0.554, AUC 0.782)**, decisively beating `2D TPSA` (+0.435 novel), `OBC2` (+0.357 novel), and `cLogP` (+0.014). On **Caco-2** across the drug-like macrocycle window `MW ≤ 1,000 Da` (n = 194), `3D_Combo_Cal/Rank` hit **+0.630** and zero-fit `IMM1-GB` hits **+0.558** vs. `2D TPSA` (+0.411)—rising to **+0.744 (`Pure3D_GeoGNN`), +0.725 (`PhysRes`), and +0.706 (`IMM1-GB`)** in the `1,000–1,250 Da` range (n = 66)! Within the 8 individual Caco-2 laboratories (n = 716), `Pure3D_GeoGNN` (+0.414/+0.466, 8/8 labs), `PhysRes` (+0.380/+0.402), `3D_Combo_Cal` (+0.380/+0.395), and `IMM1-GB + HCT(1.00)` (+0.364/+0.331) all substantially outperform `2D TPSA` (+0.237) and `OBC2` (+0.173).",
        "**Honest Extreme-MW (> 1,250 Da / ≥ 12-mer) Extrapolation & Complementary Failure Modes:** Evaluating peptides 2.5–3× larger than any training molecule exposes *two complementary failure boundaries* that justify hybrid physics–ML architectures: **(a) Pure ML Sign Inversion Rescued by Physics:** On `2013_CHUGAI` PAMPA (n = 150, MW 1,331 Da), `PAMPA Len ≥ 12` (n = 93, MW 1,404 Da), and `PAMPA MW > 1,250 Da` (n = 107), `Pure3D_GeoGNN` **inverts sign completely to " + M_RHO + " = −0.260 / −0.300 / −0.304**, whereas zero-fit physics stays robustly positive (`HCT_asym1` **+0.428 / +0.404 / +0.291**, `IMM1-GB` **+0.359 / +0.284 / +0.263**) and physics-anchored hybrids rescue the GNN (`PhysRes` +0.185 / +0.140 / +0.165; `3D_Combo_Rank` **+0.374 / +0.299 / +0.295**). **(b) Vacuum ETKDG / Continuum Saturation on Giant Heavily N-Me Lariats:** Conversely, on `Caco-2 MW > 1,250 Da` (n = 481, mostly `2018_CHUGAI` & `2023_Ohta` 10–13-mer lariats with N-Me ≥ 5), 8 vacuum ETKDG conformers under-sample folding of 35-membered rings and continuum GB saturates (11.1% of `MW > 1,000 Da` peptides hit the −3.5 SD winsorization floor, flattening `IMM1-GB` to −0.027), while `Pure3D_GeoGNN` (+0.410) and `min 3D-PSA` (+0.351) still extract local burial signal. Across all giant cyclic peptides, extrapolating zero-shot from 490 Da training PAMPA induces a −0.57 to −1.06 log systematic bias—directly motivating the 2–5 anchor Empirical-Bayes calibration protocol in Section 10.",
    ])

    doc.add_figure(
        14,
        "media/medchem_playbook/figM_S4_cycpeptmpdb_independent_bench.png",
        "Independent Zero-Leakage Validation Across 2,176 Train-Disjoint CycPeptMPDB Cyclic Peptides",
        "Panel A compares 2D, Physics-Only, ML-Only, and Hybrid models across EPSA, Within-Lab PAMPA, Within-Lab Caco-2, RRCK, and MDCK; Panel B maps per-source Spearman ρ across seven landmark literature/pharma series; Panel C tracks PAMPA extrapolation from 6-mers to ≥12-mers (MW > 1,400 Da), highlighting where Pure ML inverts sign while Physics and Hybrid ensembles stay positive.",
        "Zero-leakage CycPeptMPDB external benchmark (N = 2,176 unique train-disjoint peptides, 83.7% Tanimoto < 0.50, 100% AIMNet2 QM, zero retraining). **(A)** Multi-assay comparison led by the landmark EPSA discovery (`IMM1-GB + HCT(1.00/1.00)` " + M_RHO + " = +0.799 vs. `2D TPSA` +0.244), #1 within-lab PAMPA (`3D_Combo_Cal_RMSE` +0.401), and #1 RRCK (`3D_Combo_Rank` +0.631). **(B)** Seven-series heatmap covering `2023_Ohta` LUNA18, `2022_Bhardwaj`, `2020_Townsend`, `2021_Kelly`, `2013_CHUGAI`, `2016_Furukawa`, and constant-TPSA isomers `2024_Faris`/`2024_Koch` (where `2D TPSA` is undefined). **(C)** Monomer-length extrapolation curve from 6-mer to ≥12-mer PAMPA demonstrating that `Pure3D_GeoGNN` suffers catastrophic sign inversion (−0.300) at ≥12-mers whereas zero-fit `HCT_asym1` (+0.404), `IMM1-GB` (+0.284), and `3D_Combo_Rank` (+0.299) maintain physically faithful ranking.",
        [
            "**Pair physics with ML rather than choosing one over the other:** Pure ML excels on local atomic patterns inside `MW ≤ 1,250 Da` Caco-2 lariats, while zero-fit physics dominates experimental EPSA (+0.799), constant-TPSA conformational series, and extreme-MW PAMPA extrapolation where pure ML inverts sign.",
            "**Use `IMM1-GB + HCT(1.00/1.00)` as the premier zero-fit chameleonic polarity estimator:** Validated at r = +0.812 against experimental EPSA across 56 unseen peptides, it replaces slow SFC-EPSA measurements during virtual enumeration.",
            "**For MW > 1,250 Da lariats, invest in enhanced conformational sampling:** Vacuum ETKDG with 8 conformers under-samples 35-membered ring collapse; adding explicit low-dielectric minimization or metadynamics closes the remaining continuum gap (Section 11).",
        ],
    )


# ===========================================================================
# Content Assembly: Sections 10 and 11 + Entrypoint
# ===========================================================================

def _build_sec10_and_11(doc: DocBuilder) -> None:
    # =========================================================================
    # SECTION 10
    # =========================================================================
    doc.add_h2(
        "sec10",
        "10. Translating 3D Physics into Active DMTA Cycles",
        "10. Active DMTA Deployment",
    )

    doc.add_p(
        "A common failure mode in computational medicinal chemistry is applying a single black-box QSAR model "
        "uniformly from hit identification to late-stage candidate selection. Every phase of a macrocycle "
        "Design–Make–Test–Analyze (DMTA) cycle poses a fundamentally different chemical decision and demands "
        "the right match between zero-fit physics, hybrid 3D learning, and Empirical-Bayes series calibration "
        "(Table 9, Figure 15)."
    )

    doc.add_figure(
        15,
        "media/medchem_playbook/figM1_drug_discovery_workflow.png",
        "End-to-End Strategic Deployment of 3D Bilayer Physics Across Macrocycle DMTA Phases",
        "Read left-to-right across the four discovery milestones—from virtual DEL/mRNA-display scaffold triage (zero experimental permeability points) through early lead calibration (2–5 analogs), surgical atomic SAR editing, and cellular Caco-2/MDCK gating.",
        "Four-stage operational DMTA playbook pairing each medicinal chemistry milestone with its validated computational engine: zero-fit `IMM1-GB PMF` for unseen scaffold triage (Stage 1), Empirical-Bayes-calibrated `PhysRes_3D_GeoGNN_v2` / `3D_Combo_Cal_RMSE` for virtual side-chain library ranking (Stage 2), `HCT_asym1` and atomic " + M_Q2B + " maps for stereochemical and selective N-methylation editing (Stage 3), and zero-shot cellular transfer + P-gp efflux gating (Stage 4).",
        [
            "**Match the tool to the data regime:** Use zero-fit physics (`IMM1-GB` / `IMM1-GB + HCT(1.00)`) before lab data exist; activate Empirical-Bayes-calibrated hybrid 3D models once 2–5 series analogs return.",
            "**Run atomic donor exposure ranking before making N-Me libraries:** Targeting the single highest-" + M_Q2B + " amide cuts synthetic effort by 3–5× versus exhaustive N-methylation scans.",
            "**Gate cellular progression with both passive barrier and efflux predictors:** Separate passive rescue from P-gp evasion before committing animal PK studies.",
        ],
    )

    doc.add_table(
        headers=[
            "DMTA Stage",
            "Core Medicinal Chemistry Question",
            "Recommended Physical / Hybrid Engine",
            "Verified Benchmark Accuracy",
            "Concrete Go / No-Go Decision Rule",
        ],
        rows=[
            [
                "**1. Hit & Scaffold Triage** (*m* = 0 lab data)",
                "Which of 15 virtual cores from DEL or mRNA display has a permeable baseline?",
                "Zero-Fit `IMM1-GB PMF` + `IMM1-GB + HCT(1.00)`",
                "**91.8%** series quadrant acc; **" + M_RHO + " = +0.800** (73 anchors); **+0.799** on EPSA",
                "**Advance:** " + M_DG_BIL + " < 11, " + M_DG_TRAP + " < 1.5 kcal/mol. **Redesign:** Barrier > 15 or Trap > 2.5.",
            ],
            [
                "**2. Early Lead-Op** (*m* = 2–5 lab points)",
                "How do we rank 100 side-chain ideas on our chosen core with accurate absolute " + M_LOGPE + "?",
                "`3D_Combo_Cal_RMSE` / `PhysRes_3D_GeoGNN_v2` + **EB Anchor Shift**",
                "**RMSE = 0.566–0.571** across 75 unseen series (High-bias series drop **−0.201** log!)",
                "Measure 3 diverse early analogs → apply EB weight (`w₃ = 0.52`) → prioritize top virtual designs.",
            ],
            [
                "**3. Atomic SAR Editing** (Stereo & N-Me)",
                "Which 1 of 5 amide N–Hs to N-methylate, or which D/L isomer folds best?",
                "`HCT_asym1` + per-atom " + M_Q2B + " + `PhysRes_3D_GeoGNN_v2`",
                "**86.6–91.0%** on conformational cliffs; **75.9%** on 29 exact stereoisomer cliffs",
                "Sort donors by " + M_Q2B + "; synthesize top-2 N-Me or D/L inversions dropping barrier ≥ 1.5 kcal/mol.",
            ],
            [
                "**4. Cellular & Efflux Gate** (Caco-2 / MDCK)",
                "Will passive ranking hold in cells, or is P-gp efflux blocking absorption?",
                "`3D_Combo_Rank` + `IMM1-GB` + `N+O` / " + M_Q74 + " / ER audit",
                "**0.882 AUC** passive Caco-2; **+0.631** RRCK; **+0.67–0.71** unseen patent MDCK",
                "Anchor +0.3 to +1.0 log cellular offset; if ER > 2 with low barrier, shift to P-gp SAR (`N+O ≤ 7`).",
            ],
        ],
        caption="Table 9. Project-Stage Deployment Matrix Mapping Medicinal Chemistry Questions to Verified 3D Permeability Tools.",
        align=["left", "left", "left", "left", "left"],
        compact=True,
    )

    doc.add_h3("Chemical-Space Traffic Light & Atomic SAR Diagnostic Roadmap")
    doc.add_p(
        "During weekly SAR meetings, teams need an immediate visual triage map linking a lead compound's "
        "lipophilicity, charge state, and three scalar physics diagnostics (" + M_DG_BIL + ", " + M_Q2B + ", "
        "and " + M_DG_TRAP + ") to next-week synthesis vectors (Figures 16 and 17)."
    )

    doc.add_figure(
        16,
        "media/medchem_playbook/figM2_medchem_escape_map.png",
        "Chemical-Space Traffic-Light and Synthetic Escape Map Across 3,444 Macrocycles",
        "Plot your lead on the horizontal cLogP axis and vertical Exposed Polarity / Charge axis to identify both local model reliability (Green vs. Amber vs. Red) and the exact synthetic vector pointing back into the permeable basin.",
        "Global chemical-space traffic-light map synthesized across 3,444 PAMPA macrocycles and 75 congeneric series. Passive flux and predictive reliability peak inside the **Green Sweet Spot** (Neutral, " + M_LOGP + " 1.5–4.75, HBD ≤ 3; " + M_RHO + " = +0.71). Crossing outside triggers three distinct failure walls—the **Lipophilic Trap Zone** (" + M_LOGP + " > 5.0 or " + M_DG_TRAP + " > 2.5), the **Polar Exclusion Wall** (HBD ≥ 4 or HA ≥ 45), and the **Basic Amine Wall** (" + M_Q74 + " ≥ +2/+3)—each requiring an opposing synthetic escape vector.",
        [
            "**Know your confidence zone before trusting rank order:** Neutral leads with HBD ≤ 3 and " + M_LOGP + " 1.5–4.75 sit in the peak-accuracy regime (" + M_RHO + " = +0.71); above HBD ≥ 4 or HA ≥ 45, measure early experimental anchors.",
            "**Escape vectors are orthogonal:** Polar walls require hiding donors; lipophilic trap walls require *re-introducing* shielded acceptors (`Ph → Pyr`, morpholine); polycation walls require " + M_PKA + " attenuation.",
        ],
    )

    doc.add_figure(
        17,
        "media/manuscript_3d/fig6_medchem_sar_roadmap.png",
        "Atomic 3D Diagnostic and Next-Week Synthesis Decision Roadmap",
        "Start at the top with the three scalar outputs computed for your lead macrocycle—bilayer barrier, worst atomic donor exposure, and amphiphilic trap depth—and follow the color-coded decision branches to concrete functional-group edits.",
        "Operational decision tree translating three physical observables (" + M_DG_BIL + ", " + M_Q2B + ", and " + M_DG_TRAP + ") directly into prioritized medicinal chemistry interventions—contrasting weakest-link donor masking, IMHB/stereochemical folding scans, basicity attenuation, and lipophilic-trap de-greasing.",
        [
            "**Three numbers replace twenty correlated 2D descriptors:** Together, " + M_DG_BIL + ", " + M_Q2B + ", and " + M_DG_TRAP + " diagnose *whether* a lead will cross, *which exact atom* blocks entry, and *whether* it will stick inside the membrane.",
            "**Target ≥ 1.5 kcal/mol predicted barrier reduction per edit:** Single-atom edits achieving Δ" + M_DG_BIL + " ≤ −1.5 kcal/mol consistently translate into ≥ 3–10× experimental flux gains.",
        ],
    )

    doc.add_h3("Empirical-Bayes Series Calibration: Eliminating Scaffold Bias With 2–5 Early Analogs")
    doc.add_p(
        "Variance decomposition across our 75 congeneric macrocycle series reveals that **core scaffold choice "
        "drives ~53% of global permeability variance while peripheral side chains drive ~33%**. Crucially, "
        "across the 19 highest-bias unseen series (|Bias| > 0.45 log), **58.5% of total RMSE is a constant "
        "vertical scaffold shift rather than analog ranking error**! As demonstrated in Figure 18 on unseen "
        "spiro-macrocycle series `MC-2182` (n = 15), our physics-residual 3D model ranks side chains right out "
        "of the box at **" + M_RHO + " = +0.901 (centered RMSE = 0.208)**, yet sits parallel +0.65 log units "
        "above the parity line. Measuring just **3 early anchors** (`MC-1702`, `MC-2899`, `MC-3133`) and "
        "applying our shrunk Empirical-Bayes offset (`w₃ = 0.523`, shift −0.46) slashes held-out RMSE from "
        "**0.68 → 0.22 log units**—tighter than the ±0.30 experimental PAMPA replicate noise floor!"
    )

    doc.add_figure(
        18,
        "media/medchem_playbook/figM5_rdkit_series_calibration_walkthrough.png",
        "Empirical-Bayes Lead-Optimization Calibration Walkthrough on Unseen Series MC-2182",
        "Left panel displays four MCS-aligned analogs from congeneric series MC-2182 spanning 1.2 log units as exposed HBD tails are replaced by shielded groups; right panel compares uncalibrated zero-shot predictions (red squares) against 3-anchor Empirical-Bayes calibrated predictions (teal circles) relative to the 1:1 parity line.",
        "Real lead-optimization calibration walkthrough on unseen congeneric macrocycle series `MC-2182` (n = 15). Zero-shot `PhysRes_3D_GeoGNN_v2` captures analog ranking at " + M_RHO + " = +0.901 (cRMSE = 0.208) with a +0.65 log scaffold offset. Anchoring on three measured compounds (gold stars) with shrunk weight `w₃ = 0.523` reduces held-out RMSE from 0.68 to **0.22 log units**.",
        [
            "**Never apply a naive unshrunk 1-point offset (`w = 1.0`):** Because PAMPA carries ±0.30 log replicate noise (and single-analog prediction variance is σ ≈ 0.54), subtracting 100% of the first compound's residual *worsens* RMSE from 0.609 to **0.754**!",
            "**Use validated Empirical-Bayes shrinkage weights (`w₂ = 0.42`, `w₃ = 0.52`, `w₅ = 0.65`):** Shrunk anchoring works identically in Excel for both unseen PAMPA cores and PAMPA → Caco-2/MDCK assay-scale alignment (Table 10).",
        ],
    )

    doc.add_table(
        headers=[
            "Measured Series Anchors (*m*)",
            "Validated EB Weight (*w*ₘ)",
            "Excel Calibration Formula for Unmeasured Analogs",
            "All 75 Series RMSE (`3D_Combo` / `PhysRes`)",
            "High-Bias 19 Series RMSE (`PhysRes`)",
            "Naive Unshrunk Shift (*w* = 1) — Avoid!",
        ],
        rows=[
            ["***m* = 0** (Brand-new core)", "`0.00`", "Use raw prediction `ŷ₀`", "**0.600** / 0.609", "0.757", "0.609"],
            ["***m* = 1** (First analog)", "`0.27`", "`ŷ₀ + 0.27 × (y₁ − ŷ₀,₁)`", "**0.589** / 0.596", "0.671", "**0.754 (Noise Spike!)**"],
            ["***m* = 2** (Two analogs)", "`0.42`", "`ŷ₀ + 0.42 × mean(y − ŷ₀)`", "**0.582** / 0.589", "0.619", "0.666"],
            ["***m* = 3** (Recommended)", "`0.52`", "`ŷ₀ + 0.52 × mean(y − ŷ₀)`", "**0.574** / 0.580", "0.596", "0.624"],
            ["***m* = 5** (Full calibration)", "`0.65`", "`ŷ₀ + 0.65 × mean(y − ŷ₀)`", "**0.566** / 0.571", "**0.556 (−0.201!)**", "0.592"],
        ],
        caption="Table 10. Empirical-Bayes Series Calibration Shrinkage Schedule Validated Across 75 Unseen Congeneric Macrocycle Series.",
        align=["left", "center", "left", "center", "center", "center"],
        compact=True,
    )

    doc.add_box(
        "Practical Deployment Box: Mapping Physical Observables to Production API",
        [
            "In computational workflows using the workspace package `openmm_dock.permeability`, every physical symbol discussed in this Perspective maps cleanly to a deterministic output column from `MacrocyclePermeabilityPredictor(tier=\"tier2_3d_flagship\")`:",
            "• Bilayer desolvation barrier " + M_DG_BIL + " → `imm1gb_pmf_barrier_kcal` (and unified `imm1gb_hct100_barrier_kcal` for EPSA/chameleonicity);  • Lipid-core trapping depth " + M_DG_TRAP + " → `imm1gb_amph_trap_kcal`;  • Weakest-link exposed donor " + M_Q2B + " → `hbd_max_q2_invB` (with per-atom breakdown for N-Me targeting);  • Asymmetric Born cliff score → `hct_asym1_kT40`;  • Flagship calibrated predictions → `3D_Combo_Cal_RMSE`, `PhysRes_3D_GeoGNN_v2`, and `3D_Combo_Rank`.",
            "**Honest Domain of Applicability:** Highest predictive fidelity holds for neutral or monocationic macrocycles (`MW 350–1,200 Da`, `HBD ≤ 3` or IMHB-shielded, " + M_LOGP + " `1.5–4.75`). Explicitly flag and measure early anchors when: (1) " + M_Q74 + " ≥ +2/+3 polycations (+0.35 log systematic over-prediction), (2) " + M_LOGP + " > 5.0 lipophilic trapping regime, (3) HBD ≥ 4 / HA ≥ 45 unshielded polar wall, or (4) MW > 1,250 Da heavily N-methylated cyclic lariats where 8 vacuum ETKDG conformers under-sample folding.",
        ],
        variant="blue",
    )

    doc.add_code_block(
        "Minimal Reproducible Python Invocation (Production DMTA Triage)",
        """from openmm_dock.permeability import MacrocyclePermeabilityPredictor

predictor = MacrocyclePermeabilityPredictor(tier="tier2_3d_flagship")
results = predictor.predict(smiles_list)
# Inspect physical diagnostics:
#   results[["imm1gb_pmf_barrier_kcal", "hbd_max_q2_invB", "imm1gb_amph_trap_kcal", "pred_log_peff"]]
# Apply Empirical-Bayes anchor shift once 2-5 measured series analogs return:
#   calibrated = results["pred_log_peff"] + w_m * (measured_anchors - pred_anchors).mean()""",
    )

    # =========================================================================
    # SECTION 11
    # =========================================================================
    doc.add_h2(
        "sec11",
        "11. Outlook, Open Frontiers, Bench-Chemist Checklist & References",
        "11. Outlook, Checklist & References",
    )

    doc.add_p(
        "Over two decades of bRo5 research, macrocycle permeability has evolved from serendipitous natural-product "
        "mimicry into a quantitative, physics-guided engineering discipline. Looking ahead, four high-impact "
        "frontiers will close the remaining accuracy gaps exposed by our 12,114-macrocycle audit:"
    )

    doc.add_ol([
        "**Membrane-Aware Conformational Ensembles for Giant Macrocycles (MW > 1,250 Da):** Our CycPeptMPDB audit revealed that vacuum ETKDG conformer generation under-samples collapsed folds in ≥12-mer lariats (`2018_CHUGAI`, `2023_Ohta`). Coupling rapid low-dielectric implicit-membrane metadynamics or torsional diffusion models directly to `IMM1-GB + HCT(1.00/1.00)` will eliminate continuum saturation above 1,250 Da.",
        "**Micro-pKₐ and Interfacial Tautomerism:** Basic polycations (" + M_Q74 + " ≥ +2) and zwitterions remain the steepest systematic error mode (+0.35 log bias) because bulk aqueous pKₐ shifts by 1–3 units inside the zwitterionic headgroup region. Integrating quantum-mechanical interfacial micro-pKₐ prediction directly into the PMF slab will unify neutral and polybasic SAR.",
        "**Structure-Based P-gp / BCRP Kinetic Modeling:** Because P-gp efflux depends on 3D stereochemistry and dipole presentation (`MC-3562` vs. `MC-3564`, 18× ER cliff at identical 2D graph), combining passive bilayer flux (" + M_DG_BIL + ") with 3D transporter-recognition models will enable simultaneous passive-plus-efflux optimization.",
        "**Chameleonicity-Guided Generative Design:** Closing the DMTA loop by optimizing directly against the 3D MPO compass—minimizing " + M_DG_BIL + " and " + M_DG_TRAP + " while maximizing dynamic " + M_D3DPSA + " switching between aqueous and membrane states—will unlock orally bioavailable macrocycles against intracellular PPI targets previously deemed undruggable.",
    ])

    doc.add_h3("Monday-Morning Bench-Chemist Pre-Synthesis Checklist")
    doc.add_ol([
        "**Screen virtual scaffolds with zero-fit bilayer physics before synthesis:** Advance cores with " + M_DG_BIL + " < 11 kcal/mol and " + M_DG_TRAP + " < 1.5 kcal/mol; use `IMM1-GB + HCT(1.00/1.00)` as a rapid virtual EPSA surrogate (r = +0.812 vs. experimental EPSA).",
        "**Audit the Lipophilicity Gate (" + M_LOGP + "):** Target **2.5–4.2** for oral MPO balance (green passive zone 1.5–4.75). If " + M_LOGP + " > 5.0 or " + M_DG_TRAP + " > 2.5, **stop cutting polarity**—re-introduce a shielded pyridine, pyrimidine, or ether to escape hydrocarbon-core trapping.",
        "**Attack the single worst exposed H-bond donor first:** Prioritize exocyclic phenols, primary amides (`CONH₂`), sulfonamide N–Hs, and aliphatic O–Hs (highest " + M_Q2B + ") over shielded endocyclic amides. Verify IMHB participation before N-methylating or O-methylating.",
        "**Run a virtual D/L stereocenter and selective N-Me scan before pruning target-binding polar groups:** Expect ≥ 2× flux shifts in 44% of stereochemical inversions; prioritize edits predicted by `HCT_asym1` and `PhysRes_3D_GeoGNN_v2` to drop " + M_DG_BIL + " ≥ 1.5 kcal/mol.",
        "**Audit basicity (" + M_PKA + ") and charge (" + M_Q74 + "):** Keep leads neutral or monocationic with attenuated basicity (morpholine, β-fluoroamine, benzylamine; pKₐ 6.5–8.0). Eliminate dications/polycations early unless balanced by intramolecular salt-bridge shielding.",
        "**Calibrate every new scaffold and cellular assay with 2–5 shrunk Empirical-Bayes anchors (`w₂ = 0.42`, `w₃ = 0.52`, `w₅ = 0.65`):** Never apply an unshrunk 1-point shift (`w = 1.0`).",
        "**Decouple passive diffusion from P-gp efflux in Caco-2/MDCK:** Always inspect `A → B` and `ER = B→A / A→B` separately; when ER > 2 despite low passive barrier, trim `N + O ≤ 7`, `HBA ≤ 6`, and `TPSA ≤ 90 Å²`, or scan stereoisomers.",
    ])

    doc.add_h3("References")
    doc.add_references([
        "Lipinski, C. A.; Lombardo, F.; Dominy, B. W.; Feeney, P. J. *Adv. Drug Delivery Rev.* **1997**, *23*, 3–25.",
        "Veber, D. F.; Johnson, S. R.; Cheng, H.-Y.; Smith, B. R.; Ward, K. W.; Kopple, K. D. *J. Med. Chem.* **2002**, *45*, 2615–2623.",
        "Driggers, E. M.; Hale, S. P.; Lee, J.; Terrett, N. K. *Nat. Rev. Drug Discovery* **2008**, *7*, 608–624.",
        "Marsault, E.; Peterson, M. L. *J. Med. Chem.* **2011**, *54*, 1961–2004.",
        "Giordanetto, F.; Kihlberg, J. *J. Med. Chem.* **2014**, *57*, 278–295.",
        "Villar, E. A.; Beglov, D.; Chennamadhavuni, S.; Porco, J. A., Jr.; Kozakov, D.; Vajda, S.; Whitty, A. *Nat. Chem. Biol.* **2014**, *10*, 723–731.",
        "Whitty, A.; Zhong, M.; Viarengo, L.; Beglov, D.; Hall, D. R.; Vajda, S. *Drug Discovery Today* **2016**, *21*, 712–717.",
        "Doak, B. C.; Zheng, J.; Dobritzsch, D.; Kihlberg, J. *J. Med. Chem.* **2016**, *59*, 2312–2327.",
        "Rezai, T.; Yu, B.; Millhauser, G. L.; Jacobson, M. P.; Lokey, R. S. *J. Am. Chem. Soc.* **2006**, *128*, 2510–2511.",
        "Over, B.; Matsson, P.; Tyrchan, C.; Artursson, P.; Doak, B. C.; Foley, M. A.; Hilgendorf, C.; Johnston, S. E.; Lee, M. D.; Lewis, R. J.; McCarren, P.; Muncipinto, G.; Norinder, U.; Perry, M. W. D.; Duvall, J. R.; Kihlberg, J. *Nat. Chem. Biol.* **2016**, *12*, 1065–1074.",
        "Rossi Sebastiano, M.; Doak, B. C.; Backlund, M.; Poongavanam, V.; Over, B.; Ermondi, G.; Caron, G.; Matsson, P.; Kihlberg, J. *J. Med. Chem.* **2018**, *61*, 4189–4202.",
        "Ohta, A.; Tanada, M.; Shinohara, S.; Morita, Y.; Nakano, K.; Yamagishi, Y.; Takano, R.; Kariyuki, S.; Iida, T.; Matsuo, A.; Ozeki, K.; Emura, T.; Sakurai, Y.; Takano, K.; Higashida, A.; Kojima, M.; Muraoka, T.; Takeyama, R.; Kato, T.; Kimura, K.; Ogawa, K.; Ohara, K.; Tanaka, S.; Kikuchi, Y.; Hisada, N.; Hayashi, R.; Nishimura, Y.; Nomura, K.; Tachibana, T.; Irie, M.; Kawada, H.; Torizawa, T.; Murao, N.; Kotake, T.; Tanaka, M.; Ishikawa, S.; Miyake, T.; Tamiya, M.; Arai, M.; Chiyoda, A.; Akai, S.; Sase, H.; Kuramoto, S.; Ito, T.; Shiraishi, T.; Kojima, T.; Iikura, H. *J. Am. Chem. Soc.* **2023**, *145*, 24035–24051.",
        "Lazaridis, T. *Proteins: Struct., Funct., Bioinf.* **2003**, *52*, 176–192.",
        "Leung, S. S. F.; Mijalkovic, J.; Borrelli, K.; Jacobson, M. P. *J. Chem. Inf. Model.* **2012**, *52*, 1621–1636.",
        "Leung, S. S. F.; Sindhikara, D.; Jacobson, M. P. *J. Chem. Inf. Model.* **2016**, *56*, 924–929.",
        "Naylor, M. R.; Ly, A. M.; Handford, M. J.; Ramos, D. P.; Pye, C. R.; Furukawa, A.; Klein, V. G.; Noland, R. P.; Edmondson, Q.; Turmon, A. C.; Hewitt, W. M.; Schwochert, J.; Townsend, C. E.; Kelly, C. N.; Blanco, M.-J.; Lokey, R. S. *J. Med. Chem.* **2018**, *61*, 11169–11182.",
        "Matsson, P.; Doak, B. C.; Over, B.; Kihlberg, J. *Adv. Drug Delivery Rev.* **2016**, *101*, 42–61.",
        "Rzepiela, A. A.; Viarengo-Baker, L. A.; Tatarskii, V.; Kombarov, R.; Whitty, A. *J. Med. Chem.* **2022**, *65*, 10300–10317.",
        "Li, J.; Yanagisawa, K.; Sugita, M.; Fujie, T.; Ohue, M.; Akiyama, Y. *J. Chem. Inf. Model.* **2023**, *63*, 2240–2250.",
        "Li, J.; Yanagisawa, K.; Akiyama, Y. *J. Chem. Inf. Model.* **2024**, *64*, 4305–4316.",
        "Mobley, D. L.; Guthrie, J. P. *J. Comput.-Aided Mol. Des.* **2014**, *28*, 711–720.",
        "Hawkins, G. D.; Cramer, C. J.; Truhlar, D. G. *Chem. Phys. Lett.* **1995**, *246*, 122–129.",
        "Onufriev, A.; Bashford, D.; Case, D. A. *Proteins: Struct., Funct., Bioinf.* **2004**, *55*, 383–394.",
        "Goetz, G. H.; Philippe, L.; Shapiro, M. J. *ACS Med. Chem. Lett.* **2014**, *5*, 1167–1172.",
        "Goetz, G. H.; Farrell, W.; Shalaeva, M.; Sciabola, S.; Anderson, D.; Yan, J.; Philippe, L.; Shapiro, M. J. *J. Med. Chem.* **2014**, *57*, 2920–2929.",
        "White, T. R.; Renzelman, C. M.; Rand, A. C.; Rezai, T.; McEwen, C. M.; Gelev, V. M.; Turner, R. A.; Linington, R. G.; Leung, S. S. F.; Kalgutkar, A. S.; Bauman, J. N.; Zhang, Y.; Liras, S.; Price, D. A.; Mathiowetz, A. M.; Jacobson, M. P.; Lokey, R. S. *Nat. Chem. Biol.* **2011**, *7*, 810–817.",
        "Furukawa, A.; Townsend, C. E.; Schwochert, J.; Pye, C. R.; Bednarek, M. A.; Lokey, R. S. *J. Med. Chem.* **2016**, *59*, 9503–9512.",
        "Wager, T. T.; Hou, X.; Verhoest, P. R.; Villalobos, A. *ACS Chem. Neurosci.* **2016**, *7*, 767–775.",
        "Morgenthaler, M.; Schweizer, E.; Hoffmann-Röder, A.; Benini, F.; Martin, R. E.; Jaeschke, G.; Wagner, B.; Fischer, H.; Bendels, S.; Zimmerli, D.; Schneider, J.; Diederich, F.; Kansy, M.; Müller, K. *ChemMedChem* **2007**, *2*, 1100–1115.",
        "Charifson, P. S.; Walters, W. P. *J. Med. Chem.* **2014**, *57*, 9701–9717.",
        "Artursson, P.; Palm, K.; Luthman, K. *Adv. Drug Delivery Rev.* **2001**, *46*, 27–43.",
        "Di, L.; Whitney-Pickett, C.; Umland, J. P.; Zhang, H.; Zhang, X.; Gebhard, D. F.; Lai, Y.; Federico, J. J., III; Davidson, R. E.; Smith, R.; Reyner, E. L.; Lee, C.; Feng, B.; Rotter, C.; Varma, M. V.; Kempshall, S.; Fenner, K.; El-Kattan, A. F.; Liston, T. E.; Troutman, M. D. *J. Pharm. Sci.* **2011**, *100*, 4974–4985.",
        "Hitchcock, S. A. *J. Med. Chem.* **2012**, *55*, 4877–4895.",
        "Didziapetris, R.; Japertas, P.; Avdeef, A.; Petrauskas, A. *J. Drug Targeting* **2003**, *11*, 391–406.",
        "Desai, P. V.; Raub, T. J.; Blanco, M.-J. *Bioorg. Med. Chem. Lett.* **2012**, *22*, 6540–6548.",
        "Sugano, K.; Kansy, M.; Artursson, P.; Avdeef, A.; Bendels, S.; Di, L.; Ecker, G. F.; Faller, B.; Fischer, H.; Gerebtzoff, G.; Lennernaes, H.; Senner, F. *Nat. Rev. Drug Discovery* **2010**, *9*, 597–614.",
        "Bhardwaj, G.; O'Connor, J.; Rettie, S.; Huang, Y.-H.; Ramelot, T. A.; Mulligan, V. K.; Alpkilic, G. G.; Palmer, J.; Bera, A. K.; Bick, M. J.; Di Piazza, M.; Li, X.; Hosseinzadeh, P.; Craven, T. W.; Tejero, R.; Lauko, A.; Choi, R.; Glynn, C.; Dong, L.; Griffin, R.; van Voorhis, W. C.; Rodriguez, J.; Stewart, L.; Montelione, G. T.; Craik, D.; Baker, D. *Cell* **2022**, *185*, 3520–3532.",
        "Townsend, C. E.; Furukawa, A.; Schwochert, J.; Pye, C. R.; Edmondson, Q.; Lokey, R. S. *Bioorg. Med. Chem.* **2020**, *28*, 115250.",
        "Kelly, C. N.; Townsend, C. E.; Jain, A. N.; Naylor, M. R.; Pye, C. R.; Schwochert, J.; Lokey, R. S. *J. Am. Chem. Soc.* **2021**, *143*, 705–714.",
        "Wang, C. K.; Northfield, S. E.; Colless, B.; Chaousis, S.; Hamernig, I.; Lohman, R.-J.; Nielsen, D. S.; Schroeder, C. I.; Liras, S.; Price, D. A.; Fairlie, D. P.; Craik, D. J. *Proc. Natl. Acad. Sci. U.S.A.* **2014**, *111*, 17504–17509.",
        "Wang, C. K.; Swedberg, J. E.; Harvey, P. J.; Kaas, Q.; Craik, D. J. *J. Phys. Chem. B* **2018**, *122*, 2261–2276.",
        "Poongavanam, V.; Doak, B. C.; Kihlberg, J. *Curr. Opin. Chem. Biol.* **2018**, *44*, 23–29.",
        "Poongavanam, V.; Wieske, L. H. E.; Peintner, S.; Erdélyi, M.; Kihlberg, J. *Nat. Rev. Chem.* **2024**, *8*, 45–60.",
        "Caron, G.; Kihlberg, J.; Goetz, G.; Ratkova, E.; Poongavanam, V.; Ermondi, G. *ACS Med. Chem. Lett.* **2021**, *12*, 13–23.",
        "Danelius, E.; Poongavanam, V.; Peintner, S.; Wieske, L. H. E.; Erdélyi, M.; Kihlberg, J. *Chem. – Eur. J.* **2020**, *26*, 5231–5244.",
        "Ahlbach, C. L.; Lexa, K. W.; Bockus, A. T.; Chen, V.; Crews, P.; Jacobson, M. P.; Lokey, R. S. *Future Med. Chem.* **2015**, *7*, 2121–2130.",
        "Bockus, A. T.; Lexa, K. W.; Pye, C. R.; Kalgutkar, A. S.; Gardner, J. W.; Hund, K. C. R.; Hewitt, W. M.; Schwochert, J. A.; Glassey, E.; Price, D. A.; Mathiowetz, A. M.; Liras, S.; Jacobson, M. P.; Lokey, R. S. *J. Med. Chem.* **2015**, *58*, 4581–4589.",
        "Hewitt, W. M.; Leung, S. S. F.; Pye, C. R.; Ponkey, A. R.; Bednarek, M.; Jacobson, M. P.; Lokey, R. S. *J. Am. Chem. Soc.* **2015**, *137*, 715–721.",
        "Pye, C. R.; Hewitt, W. M.; Schwochert, J.; Haddad, T. D.; Townsend, C. E.; Etienne, L.; Lao, Y.; Limberakis, C.; Furukawa, A.; Mathiowetz, A. M.; Price, D. A.; Liras, S.; Lokey, R. S. *J. Med. Chem.* **2017**, *60*, 1665–1672.",
        "Anstine, D. M.; Zubatyuk, R.; Isayev, O. *Chem. Sci.* **2025**, *16*, 10228–10244.",
    ])


def main() -> None:
    doc = DocBuilder()
    _build_abstract_and_sec1_to_3(doc)
    _build_sec4_to_7(doc)
    _build_sec8_and_9(doc)
    _build_sec10_and_11(doc)

    html_str = doc.render_html()
    md_str = doc.render_md()

    # Self-audit before writing: zero internal jargon, zero raw LaTeX '$' in HTML, all image paths exist
    for forbidden in ("Claude GNN", "Strategy B"):
        assert forbidden not in html_str, f"Forbidden jargon in HTML: {forbidden}"
        assert forbidden not in md_str, f"Forbidden jargon in MD: {forbidden}"

    # Verify zero unrendered '$' math or stray '**' in HTML
    dollar_hits = re.findall(r"\$[^$]+\$", html_str)
    assert not dollar_hits, f"Raw LaTeX '$' found in HTML: {dollar_hits[:5]}"
    assert "**" not in html_str, "Unrendered '**' markdown found in HTML"

    # Verify zero stray '<<' or '@@@' tokens
    assert "<<" not in html_str and "@@@" not in html_str, "Unparsed math token in HTML"
    assert "<<" not in md_str and "@@@" not in md_str, "Unparsed math token in MD"

    # Verify every referenced image exists on disk
    img_paths = re.findall(r'<img src="([^"]+)"', html_str)
    assert len(img_paths) >= 17, f"Expected >=17 images, found {len(img_paths)}"
    missing = [p for p in img_paths if not (ROOT / "docs" / p).exists()]
    assert not missing, f"Missing image files: {missing}"

    HTML_OUT.write_text(html_str, encoding="utf-8")
    MD_OUT.write_text(md_str, encoding="utf-8")

    print(f"Wrote {HTML_OUT} ({len(html_str):,} bytes, {len(img_paths)} verified figures)")
    print(f"Wrote {MD_OUT} ({len(md_str):,} bytes)")


if __name__ == "__main__":
    main()
