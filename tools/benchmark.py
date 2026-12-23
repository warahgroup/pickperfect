"""Measure PickPerfect against a folder of photos with known answers.

answers.csv: photo, clear or not (CLEAR / UNCLEAR), why
    python tools/benchmark.py <photos folder> <answers.csv>

"Match" counts CLEAR -> Keep and UNCLEAR -> Reject or Duplicate review.
"Safe" also accepts Review (the photographer checks it; nothing is lost).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pickperfect.decide import DUPLICATE, KEEP, REJECT, REVIEW  # noqa: E402
from pickperfect.presets import get_preset  # noqa: E402
from pickperfect.scan import scan  # noqa: E402


def main(folder: str, answers: str, kind: str = "wedding") -> float:
    truth = {}
    with open(answers, encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            truth[row["photo"]] = (row["clear or not"].strip().upper(), row["why"])
    res = scan(Path(folder), get_preset(kind), workers=1)
    v = {Path(p).name: x for p, x in res.verdicts.items()}
    match = safe = bad_reject = 0
    rows = []
    for name, (want, why) in sorted(truth.items()):
        got = v[name].verdict if name in v else "error"
        ok = (want == "CLEAR" and got == KEEP) or (want == "UNCLEAR" and got in (REJECT, DUPLICATE))
        ok_safe = ok or got == REVIEW
        match += ok
        safe += ok_safe
        bad_reject += want == "CLEAR" and got in (REJECT, DUPLICATE)
        reason = "; ".join(v[name].reasons[:2]) if name in v else res.errors.get(Path(folder, name).as_posix(), "")
        rows.append((name, want, why, got, "ok" if ok else ("review" if ok_safe else "WRONG"), reason))
    for r in rows:
        print(" | ".join(r))
    n = len(truth)
    print(f"\nMatch {match}/{n} = {match / n:.0%}   Safe (Review counted as OK) {safe}/{n} = {safe / n:.0%}   "
          f"Good photos wrongly rejected: {bad_reject}")
    return match / n


if __name__ == "__main__":
    main(*sys.argv[1:])
