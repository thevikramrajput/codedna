"""
CodeDNA — Headless smoke test
=============================
Runs the full analysis pipeline against a public repo without the UI.

Usage:
    python scripts/smoke_test.py https://github.com/pallets/flask
"""

import logging
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config
from core.pipeline import analyze_repo

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


def main(url: str) -> int:
    seen = []
    started = time.time()

    def progress(name: str) -> None:
        seen.append(name)
        print(f"  [{time.time() - started:5.1f}s] {name}")

    result = analyze_repo(url, progress=progress)
    health = result["health"].to_dict()

    print(f"repo            : {result['name']}")
    print(f"steps           : {' -> '.join(seen)}")
    print(f"code units      : {len(result['units'])}")
    print(f"lines of code   : {result['loc']:,}")
    print(f"languages       : {result['lc']}")
    print(f"unit types      : {result['tc']}")
    print(f"avg complexity  : {result['cx']}")
    print(f"health score    : {health['overall_score']}/100 (grade {health['grade']})")
    print(f"violations      : {health['total_violations']} "
          f"(critical {health['critical_violations']}, high {health['high_violations']})")
    print(f"indexed vectors : {result['ir']}")
    print(f"genome points   : {len((result.get('evo') or {}).get('points', []))}")

    hits = result["searcher"].hybrid_search("how is input validated", result["units"], top_k=3)
    print("semantic search : " + ", ".join(f"{h.unit.name} ({h.score:.2f})" for h in hits))

    for violation in health_violations(result)[:5]:
        print(f"  - [{violation.severity}] {violation.pattern_name}: "
              f"{violation.code_unit_name} ({violation.violation_type})")

    print(f"elapsed         : {time.time() - started:.1f}s")
    assert health["overall_score"] > 0, "health score should be computed"
    assert result["ir"]["dense"] == len(result["units"]), "every unit should be indexed"
    assert hits, "semantic search should return hits"
    print("SMOKE TEST OK")
    return 0


def health_violations(result):
    return result["health"].violations


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "https://github.com/pallets/click"))
