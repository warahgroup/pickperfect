"""Download every model PickPerfect needs into ./models and check its SHA-256.

    python tools/fetch_models.py
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pickperfect.models import MODELS, models_dir, sha256_of  # noqa: E402


def main() -> int:
    dest = models_dir()
    dest.mkdir(parents=True, exist_ok=True)
    bad = 0
    for name, m in MODELS.items():
        target = dest / name
        if target.is_file() and sha256_of(target) == m.sha256:
            print(f"ok       {name}")
            continue
        print(f"download {name}")
        tmp = target.with_suffix(target.suffix + ".part")
        urllib.request.urlretrieve(m.url, tmp)
        if sha256_of(tmp) != m.sha256:
            tmp.unlink()
            print(f"ERROR    {name}: checksum mismatch", file=sys.stderr)
            bad += 1
            continue
        tmp.replace(target)
        print(f"ok       {name}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
