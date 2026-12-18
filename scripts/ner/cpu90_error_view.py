"""Build the standalone error explorer. All text is from masked synthetic panels."""
import json
from pathlib import Path
from cpu90_external_overlap import rows, BASE

ROOT = BASE / "ml_scraber/cpu90-23"


def enriched(panel):
    index = {}
    for item in rows(ROOT/f"{panel}-types.jsonl"):
        key = (item["id"], *item["gold"])
        if key in index:
            raise ValueError("Repeated substitution")
        # Full candidate lists are in the downloadable JSONL.
        item["alternatives"] = len(item.pop("remaining_wrong"))
        item["pair"] = item["gold"][2]+" → "+item["predicted"]["span"][2]
        item["outcome"] = (item["ablation"] or {}).get("outcome", "not_emitted")
        index[key] = item
    docs = list(rows(ROOT/f"{panel}-issues.jsonl"))
    for d in docs:
        for issue in d["issues"]:
            if issue["kind"] == "FP" and issue["reason"] == "wrong_type":
                key = (d["id"], *issue["other"])
                issue["detail"] = index.pop(key)
            elif issue["reason"] == "other_type_only" and "other" not in issue:
                key = (d["id"], *issue["span"], issue["type"])
                issue["detail"] = index.pop(key)
    if index:
        raise ValueError("Unattached explanations")
    return docs


def build():
    datasets = {}
    for panel in ("dev", "reviewed"):
        report = json.loads((ROOT/f"{panel}-errors.json").read_text(encoding="utf-8"))
        datasets[panel] = {"q": report["q"], "total": report["documents"], "docs": enriched(panel)}
    template = Path(__file__).with_name("cpu90_errors.html").read_text(encoding="utf-8")
    payload = json.dumps(datasets, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("/*DATA*/null", payload)


if __name__ == "__main__":
    (ROOT/"errors.html").write_text(build(), encoding="utf-8")
