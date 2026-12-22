"""Shoot report: one HTML page that opens in any browser, offline.

Counts, why photos were rejected, the ⭐ very important moments, people and
camera settings, and the shoot's full history. Written to
<shoot>/.pickperfect/report.html.
"""

from __future__ import annotations

import datetime as _dt
import html
from pathlib import Path

from .decide import DUPLICATE, KEEP, REJECT, REVIEW, people_summary, why_summary


def _rows(pairs) -> str:
    return "".join(f"<tr><td>{html.escape(str(a))}</td><td class=n>{b}</td></tr>" for a, b in pairs)


def write_shoot_report(result, final: dict[str, str] | None = None, kind: str = "wedding") -> Path:
    from .history import describe, photo_dates, read_history
    from .scan import WORK_DIR

    final = final or {}
    eff = {p: final.get(p, v.verdict) for p, v in result.verdicts.items()}
    c = {k: sum(1 for v in eff.values() if v == k) for k in (KEEP, REVIEW, DUPLICATE, REJECT)}
    total = len(result.verdicts) + len(result.errors)
    first, last = photo_dates(result.measurements)
    stars: dict[str, list[str]] = {}
    for p, v in result.verdicts.items():
        if v.star:
            stars.setdefault(v.star, []).append(Path(p).name)
    cams: dict[str, int] = {}
    people = smiles = 0
    for m in result.measurements.values():
        cams[m.get("camera") or "Unknown camera"] = cams.get(m.get("camera") or "Unknown camera", 0) + 1
        n, s, _ = people_summary(m)
        people, smiles = people + n, smiles + s
    why = why_summary(result.verdicts, final)
    why_review = why_summary(result.verdicts, final, REVIEW)
    hist = [e for e in read_history(result.folder)]

    def pct(n):
        return f"{n:,} <span class=m>({n / max(total, 1):.0%})</span>"

    star_html = "".join(f"<li><b>{html.escape(k)}</b>: {len(v):,} photos <span class=m>"
                        f"({html.escape(', '.join(sorted(v)[:6]))}{'…' if len(v) > 6 else ''})</span></li>"
                        for k, v in sorted(stars.items(), key=lambda kv: -len(kv[1])))
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Shoot report: {html.escape(result.folder.name)}</title>
<style>body{{font:15px/1.5 "Segoe UI",system-ui,sans-serif;max-width:900px;margin:30px auto;padding:0 20px;color:#1c1c1a}}
h1{{margin-bottom:0}}h2{{margin-top:30px;border-bottom:3px solid #f5b400;padding-bottom:4px}}.m{{color:#6b6b64}}
.cards{{display:flex;gap:12px;flex-wrap:wrap}}.card{{flex:1;min-width:150px;border:1px solid #ddd;border-radius:10px;padding:12px 16px}}
.card b{{font-size:26px;display:block}}table{{border-collapse:collapse;width:100%}}td{{padding:4px 8px;border-bottom:1px solid #eee}}
td.n{{text-align:right;width:120px}}.k{{color:#1e9e5a}}.r{{color:#e8711f}}.x{{color:#d93a37}}</style></head><body>
<h1>{html.escape(result.folder.name)}</h1>
<p class=m>Shoot type: {html.escape(kind)} · photos taken {first or '?'}{f' to {last}' if last and last != first else ''} ·
report made {_dt.datetime.now().strftime('%d %b %Y %H:%M')} · PickPerfect</p>
<div class=cards><div class=card><b>{total:,}</b>photos</div><div class="card k"><b>{c[KEEP]:,}</b>Keep</div>
<div class="card r"><b>{c[REVIEW]:,}</b>Review</div><div class=card><b>{c[DUPLICATE]:,}</b>Duplicate review</div><div class="card x"><b>{c[REJECT]:,}</b>Reject</div>
<div class=card><b>{sum(len(v) for v in stars.values()):,}</b>⭐ very important</div></div>
{f'<p class=x>{len(result.errors):,} files could not be read: see report.csv.</p>' if result.errors else ''}
<h2>Why photos were rejected</h2><table>{_rows((k, pct(n)) for k, n in why) or '<tr><td>None</td></tr>'}</table>
<h2>Why photos need a second look (Review)</h2><table>{_rows((k, pct(n)) for k, n in why_review) or '<tr><td>None</td></tr>'}</table>
<h2>⭐ Very important moments</h2><p class=m>Never rejected automatically. The best 2–3 frames of each are kept.</p>
<ul>{star_html or '<li>None found</li>'}</ul>
<h2>Cameras</h2><table>{_rows(sorted(cams.items(), key=lambda kv: -kv[1]))}</table>
<p class=m>{people:,} faces found in all photos, {smiles:,} of them smiling.</p>
<h2>History of this shoot</h2><table>{''.join(f"<tr><td style='width:170px'>{html.escape(e.get('when', '').replace('T', ' '))}</td><td>{html.escape(describe(e))}</td></tr>" for e in hist) or '<tr><td>Nothing yet</td></tr>'}</table>
</body></html>"""
    out = result.folder / WORK_DIR / "report.html"
    out.write_text(page, encoding="utf-8")
    return out
