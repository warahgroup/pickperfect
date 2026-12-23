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


def emotion_timeline(measurements: dict[str, dict], bins: int = 24) -> list[tuple[str, int, float]]:
    """(time label, photos, share of faces smiling) over the day: when the emotion peaked."""
    import datetime as dt

    pts = []
    for m in measurements.values():
        t = m.get("capture_time")
        if not t:
            continue
        try:
            when = dt.datetime.fromisoformat(t)
        except ValueError:
            continue
        n, smiling, read = people_summary(m)
        pts.append((when, smiling, read))
    if len(pts) < 10:
        return []
    pts.sort()
    t0, t1 = pts[0][0], pts[-1][0]
    span = max((t1 - t0).total_seconds(), 1.0)
    rows = [[0, 0, 0] for _ in range(bins)]
    for when, smiling, read in pts:
        i = min(bins - 1, int((when - t0).total_seconds() / span * bins))
        rows[i][0] += 1
        rows[i][1] += smiling
        rows[i][2] += read
    out = []
    for i, (n, sm, rd) in enumerate(rows):
        label = (t0 + dt.timedelta(seconds=span * i / bins)).strftime("%d %b %H:%M")
        out.append((label, n, (sm / rd) if rd else 0.0))
    return out


def shooting_feedback(result, final: dict[str, str] | None = None) -> list[str]:
    """Plain advice from this shoot's own mistakes: shutter speed, focus, ISO, blinks."""
    final = final or {}
    tips = []
    shake = [p for p, v in result.verdicts.items() if v.reasons and v.reasons[0].startswith("Camera shake")]
    slow = []
    for p in shake:
        sh = (result.measurements.get(p) or {}).get("shot") or {}
        t, f = sh.get("shutter_s"), sh.get("focal_mm")
        if t and t > (1.0 / max(2 * (f or 50), 125)):
            slow.append(t)
    if len(shake) >= 5:
        tip = f"{len(shake):,} photos had camera shake"
        if slow:
            tip += (f"; {len(slow) / len(shake):.0%} of them were shot slower than 1/{int(1 / max(slow) if max(slow) < 1 else 1)} s or "
                    "below twice the focal length. Try 1/250 s or faster for people, or turn on stabilisation")
        tips.append(tip + ".")
    miss = [p for p, v in result.verdicts.items() if v.reasons and v.reasons[0].startswith(("Missed focus", "Soft eyes"))]
    if len(miss) >= 5:
        wide = 0
        for p in miss:
            a = ((result.measurements.get(p) or {}).get("shot") or {}).get("aperture")
            if a and a <= 2.0:
                wide += 1
        tip = f"{len(miss):,} photos missed focus"
        if wide >= 0.5 * len(miss):
            tip += f"; {wide:,} were at f/2 or wider, where focus is razor thin. Try f/2.8 for couples and f/4+ for groups"
        tips.append(tip + ".")
    blinks = sum(1 for v in result.verdicts.values() if v.reasons and v.reasons[0].startswith(("Blink", "Half-blink")))
    if blinks >= 10:
        tips.append(f"{blinks:,} photos had someone blinking. For group photos take 3-frame bursts; "
                    "the app keeps the frame where everyone's eyes are open.")
    noisy = sum(1 for v in result.verdicts.values() if any(r.startswith("Heavy noise") for r in v.reasons))
    if noisy >= 10:
        tips.append(f"{noisy:,} photos were very grainy. Add light (flash or video light) instead of raising ISO further.")
    dark = sum(1 for v in result.verdicts.values() if any("Underexposed" in r or "a little dark" in r for r in v.reasons))
    if dark >= 10:
        tips.append(f"{dark:,} photos had dark faces. Expose for the faces (spot metering or +0.7 EV) under stage lights.")
    return tips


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
    timeline = emotion_timeline(result.measurements)
    tips = shooting_feedback(result, final)
    warn = list(getattr(result, "warnings", None) or [])
    bars = ""
    if timeline:
        w = 860 / len(timeline)
        peak = max(n for _, n, _ in timeline) or 1
        for i, (lab, n, sm) in enumerate(timeline):
            h = 120 * n / peak
            col = f"hsl({int(40 + 80 * sm)},85%,{int(65 - 20 * sm)}%)"
            bars += (f'<rect x="{i * w:.1f}" y="{130 - h:.1f}" width="{w - 2:.1f}" height="{h:.1f}" fill="{col}">'
                     f'<title>{lab}: {n} photos, {sm:.0%} of faces smiling</title></rect>')
        bars = (f'<svg viewBox="0 0 860 150" width="100%">{bars}<text x="0" y="146" font-size="11" fill="#6b6b64">'
                f'{timeline[0][0]}</text><text x="860" y="146" font-size="11" fill="#6b6b64" text-anchor="end">'
                f'{timeline[-1][0]}</text></svg>')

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
<h2>Coverage</h2><ul>{''.join(f"<li class=x>{html.escape(x)}</li>" for x in warn) or '<li>Every main person has kept photos.</li>'}</ul>
<h2>Emotion timeline</h2><p class=m>Bar height: how many photos were taken; colour: how many faces were smiling (green = most).</p>
{bars or '<p class=m>Not enough photos with a time to draw it.</p>'}
<h2>Shooting feedback</h2><ul>{''.join(f"<li>{html.escape(t)}</li>" for t in tips) or '<li>No repeated mistakes in this shoot.</li>'}</ul>
<h2>Cameras</h2><table>{_rows(sorted(cams.items(), key=lambda kv: -kv[1]))}</table>
<p class=m>{people:,} faces found in all photos, {smiles:,} of them smiling.</p>
<h2>History of this shoot</h2><table>{''.join(f"<tr><td style='width:170px'>{html.escape(e.get('when', '').replace('T', ' '))}</td><td>{html.escape(describe(e))}</td></tr>" for e in hist) or '<tr><td>Nothing yet</td></tr>'}</table>
</body></html>"""
    out = result.folder / WORK_DIR / "report.html"
    out.write_text(page, encoding="utf-8")
    return out
