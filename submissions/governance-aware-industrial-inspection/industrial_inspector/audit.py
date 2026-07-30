"""Hash-chained JSONL governance audit records."""

from __future__ import annotations

import hashlib
import argparse
import json
from pathlib import Path
from typing import Any


class AuditLog:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.records: list[dict[str, Any]] = []

    @staticmethod
    def _digest(record: dict[str, Any]) -> str:
        payload = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(payload).hexdigest()

    def append(self, record: dict[str, Any]) -> dict[str, Any]:
        chained = dict(record)
        chained["sequence"] = len(self.records)
        chained["previous_hash"] = self.records[-1]["record_hash"] if self.records else "GENESIS"
        chained["record_hash"] = self._digest(chained)
        self.records.append(chained)
        return chained

    def verify(self) -> bool:
        previous = "GENESIS"
        for sequence, record in enumerate(self.records):
            candidate = dict(record)
            digest = candidate.pop("record_hash", "")
            if candidate.get("sequence") != sequence or candidate.get("previous_hash") != previous:
                return False
            if self._digest(candidate) != digest:
                return False
            previous = digest
        return True

    def write(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = "".join(json.dumps(record, sort_keys=True) + "\n" for record in self.records)
        self.path.write_text(text, encoding="utf-8")

    @classmethod
    def verify_file(cls, path: Path) -> tuple[bool, int]:
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        audit = cls()
        audit.records = records
        return audit.verify(), len(records)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a hash-chained governance JSONL audit log.")
    parser.add_argument("command", choices=("validate",))
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    valid, count = AuditLog.verify_file(args.path)
    print(f"audit_file={args.path}")
    print(f"events={count}")
    print(f"integrity={'VALID' if valid else 'INVALID'}")
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
