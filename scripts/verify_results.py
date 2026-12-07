"""Verify the archived model choices and prediction files using the Python standard library."""
import gzip
import hashlib
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read_json(path):
    return json.loads(path.read_text())


def trials(directory):
    rows = [json.loads(line) for line in (directory / "trials.jsonl").read_text().splitlines()]
    assert [r["trial"] for r in rows] == list(range(1, len(rows) + 1))
    return rows


def digest(stream):
    sha = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        sha.update(block)
    return sha.hexdigest()


def spring_winners():
    rows = trials(RESULTS)
    report = read_json(RESULTS / "selected-recipes.json")
    for entry in report:
        assert rows[entry["trial"] - 1] == entry
    baseline = rows[0]
    best = min(rows, key=lambda r: (r["public"], r["trial"]))
    robust = min(rows, key=lambda r: (max(r[f] / baseline[f] for f in ("early", "middle", "public")), r["trial"]))
    assert best["key"] == read_json(RESULTS / "submission_check.json")["key"]
    assert robust["key"] == read_json(RESULTS / "consistency_selection.json")["key"]
    print(f"Spring: {len(rows):,} trials. Best public #{best['trial']} ({best['public']:.5f}); "
          f"best worst-relative fold #{robust['trial']} ({robust['public']:.5f} public).")


def main():
    spring_winners()
    for filename, proof in [("submission", "submission_check"),
                            ("submission_consistent", "consistency_submission_check")]:
        with gzip.open(RESULTS / (filename + ".csv.gz"), "rb") as f:
            assert digest(f) == read_json(RESULTS / (proof + ".json"))["sha256"]
    print("Both forecast files match their frozen SHA-256 checksums.")


if __name__ == "__main__":
    main()
