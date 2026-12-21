"""The golden question set shared by every eval suite."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GoldenCase:
    question: str
    reference: str
    sources: tuple[str, ...]  # files that contain the answer; empty means "not in the docs"


def load_golden(path: str | Path) -> list[GoldenCase]:
    cases = []
    for line_no, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        try:
            cases.append(GoldenCase(row["question"], row["reference"], tuple(row.get("sources", []))))
        except KeyError as exc:
            raise ValueError(f"{path}:{line_no}: missing {exc}") from None
    return cases
