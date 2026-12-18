"""Reconcile 11b misses with traceable candidates and cluster masked development documents."""
import argparse
from collections import Counter, defaultdict
from functools import partial
import json
from pathlib import Path
import re
from statistics import mean

from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

from cpu90_external_overlap import rows, digest, BASE
from cpu90_sol_score import iou

DATA = BASE/"ml_scraber"
HERE = DATA/"cpu90-23"


def matching(gold, pred):
    links = [(g, p) for g in gold for p in pred if g[2] == p[2] and iou(g, p) >= .5]
    if len(links) != len({g for g, p in links}) or len(links) != len({p for g, p in links}):
        raise ValueError("Nonunique matches require full assignment")
    return dict(links)


def compatible(g, p):
    return g[2] == p[2] and iou(g, p) >= .5


def diagnose(g, pred, raw, stages):
    # Exclusive routing categories. Missing in the recorded pool is not a causal claim.
    match = partial(compatible, g)
    previous = False
    last_loss = None
    for name, result in stages.items():
        current = any(map(match, result))
        if previous and not current:
            last_loss = name
        previous = current
    sources = [k for k, spans in raw.items() if any(map(match, spans))]
    if last_loss:
        return "stage_removed", last_loss, sources
    if sources:
        if any(iou(g, p) > 0 for p in pred):
            return "candidate_with_conflict", "", sources
        if set(sources) & {"eligible_lex", "eligible_e8"}:
            return "ml_not_selected", "", sources
        return "other_not_selected", "", sources
    candidates = [s for c in (raw, stages) for batch in c.values() for s in batch if iou(s, g) > 0]
    if any(p[2] == g[2] for p in candidates):
        return "poor_boundaries", "", []
    if candidates:
        return "other_type_only", "", []
    return "no_overlap", "", []


def origin(p, stages):
    name = None
    for step, values in stages.items():
        if p not in values:
            name = None
        elif name is None:
            name = step
    if name is None:
        raise ValueError("Final prediction absent in last stage")
    return name


def optimistic(best):
    # Relax all conflicts, allow reuse, and keep only the best k matches per class.
    best = sorted(best, reverse=True)
    total = score = 0.
    for i, x in enumerate(best, 1):
        if x < .5:
            break
        total += x
        score = max(score, 2*total/(len(best)+i))
    return score


def masked(doc):
    text = doc["text"]
    for s in reversed(doc["entities"]):
        text = text[:s["start"]] + " … " + text[s["end"]:]
    return re.sub(r"\d+", " # ", text.casefold())


def cluster(documents):
    # Cluster once per erroneous document, without supplying labels, IDs or family names.
    sample = [d for d in documents if d["issues"]]
    tfidf = TfidfVectorizer(token_pattern=r"(?u)\b[^\W\d_]{3,}\b", ngram_range=(1, 2), min_df=4,
                            sublinear_tf=True, max_df=.9, norm="l2")
    X = tfidf.fit_transform([d["context"] for d in sample])
    names = tfidf.get_feature_names_out()
    scores = {}
    chosen = None
    with threadpool_limits(1):
        for k in (12, 24, 36, 48, 60, 72, 96, 120, 144, 180):
            model = KMeans(n_clusters=k, n_init=5, random_state=42, max_iter=100).fit(X)
            scores[k] = round(float(silhouette_score(X, model.labels_, metric="cosine")), 6)
            if chosen is None or scores[k] > scores[chosen.n_clusters]:
                chosen = model
    groups = defaultdict(list)
    for d, key in zip(sample, chosen.labels_, strict=True):
        groups[int(key)].append(d)
    clusters = {}
    for number, (i, docs) in enumerate(sorted(groups.items(), key=lambda p: (-len(p[1]), p[0])), 1):
        cid = f"C{number:02d}"
        for d in docs:
            d["cluster"] = cid
        words = [str(names[j]) for j in chosen.cluster_centers_[i].argsort()[::-1][:8]]
        issues = [e for d in docs for e in d["issues"]]
        clusters[cid] = dict(documents=len(docs), keywords=words, ids=[d["id"] for d in docs[:3]],
                             families=Counter(d["family"] for d in docs), errors=Counter(e["kind"] for e in issues),
                             causes=Counter(e["reason"] for e in issues),
                             types=Counter(e["type"] for e in issues))
    return dict(n_documents=len(sample), k=chosen.n_clusters, silhouette_cosine=scores,
                zero_vectors=int((X.getnnz(axis=1) == 0).sum()), clusters=clusters)


def audit(panel, trace, output):
    path = HERE/"dev.jsonl" if panel == "dev" else DATA/"cpu90-20/reviewed.jsonl"
    ref = json.loads((path.parent / f"{panel}-11b.json").read_text())
    reference = ref["results"]["all"] if panel == "dev" else ref["score"]["text"]
    docs = []
    summary = defaultdict(Counter)
    classes, families, languages = (defaultdict(Counter) for _ in range(3))
    best, retained = defaultdict(list), defaultdict(list)
    stage_effects = defaultdict(Counter)
    for row, t in zip(rows(path), rows(trace), strict=True):
        if row["id"] != t["id"]:
            raise ValueError("Mismatched IDs")
        gold = [(e["start"], e["end"], e["type"]) for e in row["entities"]]
        pred = list(map(tuple, t["final"]))
        raw, stages = [{k: list(map(tuple, v)) for k, v in t[s].items()} for s in ("sources", "stages")]
        if not stages or pred != list(stages.values())[-1]:
            raise ValueError("Bad final stage")
        links = matching(gold, pred)
        old = {}
        for name, v in stages.items():
            current = matching(gold, v)
            stage_effects[name].update(matched=len(current), fp=len(v)-len(current),
                                       gained=len(current.keys()-old.keys()), lost=len(old.keys()-current.keys()))
            old = current
        pool = {s for batch in (*raw.values(), *stages.values()) for s in batch}
        doc = dict(id=row["id"], language=row.get("language", "unspecified"), family=row["family"],
                   context=masked(row), issues=[])
        docs.append(doc)
        family = families[row["family"]]
        lang = languages[doc["language"]]
        for table in (family, lang):
            table.update(documents=1, negative=int(not gold), negative_fp=int(not gold and bool(pred)))
        for g in gold:
            label = g[2]
            for table in (classes[label], family, lang):
                table.update(gold=1, matched=int(g in links))
            best[label].append(max((iou(g, p) for p in pool if p[2] == label), default=0.))
            retained[label].append(iou(g, links[g]) if g in links else 0.)
            if g in links:
                if g == links[g]:
                    continue
                issue = dict(kind="PARTIAL", reason="boundary_iou_ge_05", type=label,
                             span=g[:2], other=links[g], iou=round(iou(g, links[g]), 6))
            else:
                reason, loss, sources = diagnose(g, pred, raw, stages)
                issue = dict(kind="FN", reason=reason, type=label, span=g[:2], sources=sources)
                if loss:
                    issue["lost_at"] = loss
                    summary["last_loss"][loss] += 1
                summary["compatible_sources"].update(sources)
                classes[label][reason] += 1
                summary["fn_reasons"][reason] += 1
                overlaps = [p for p in pred if iou(g, p) > 0]
                if overlaps:
                    issue["other"] = max(overlaps, key=lambda p: iou(g, p))
                    summary["fn_overlap"][label+" → "+issue["other"][2]] += 1
            doc["issues"].append(issue)
        for p in pred:
            if p in links.values():
                continue
            start = origin(p, stages)
            close = max(gold, key=lambda g: iou(p, g), default=None)
            if not gold:
                reason = "negative"
            elif not iou(p, close):
                reason = "extra"
            elif close[2] == p[2]:
                reason = "bad_boundary"
            else:
                reason = "wrong_type"
            summary["fp_reasons"][reason] += 1
            summary["fp_stages"][start] += 1
            issue = dict(kind="FP", reason=reason, type=p[2], span=p[:2], added_at=start)
            if close and iou(p, close):
                issue["other"] = close
            doc["issues"].append(issue)
        for issue in doc["issues"]:
            for table in (classes[issue["type"]], family, lang, summary["counts"]):
                table[issue["kind"]] += 1
    counts, verify = summary["counts"], reference["micro"]
    if (sum(map(len, best.values())), counts["FN"], counts["FP"]) != (
            verify["gold"], verify["gold"]-verify["matched"], verify["predicted"]-verify["matched"]):
        raise ValueError("Does not reconcile with the release")
    for label, metrics in reference["per_class"].items():
        c = classes[label]
        if (c["matched"], c["FP"], c["FN"]) != (metrics["matched"], metrics["predicted"]-metrics["matched"],
                                               metrics["gold"]-metrics["matched"]):
            raise ValueError("Wrong per-class count")
        c["q"] = metrics["q"]
        c["pool_upper"] = optimistic(best[label]) if best[label] else 0.
    result = dict(panel=panel, gold_sha256=digest(path), trace_sha256=digest(trace),
                  documents=len(docs), affected=sum(bool(r["issues"]) for r in docs),
                  summary=summary, by_class=classes, by_family=families, by_language=languages,
                  stages=stage_effects, q=reference.get("Q", reference.get("Q_active")),
                  upper_fixed_classes=dict(perfect_selection=mean(c["pool_upper"] for c in classes.values()),
                      filter_only=mean(optimistic(retained[k]) if retained[k] else 0. for k in classes)))
    if panel == "dev":
        result["lexical"] = cluster(docs)
    with (output/f"{panel}-issues.jsonl").open("x", encoding="utf-8") as f:
        for d in docs:
            if d["issues"]:
                print(json.dumps(d, ensure_ascii=False, separators=(",", ":")), file=f)
    with (output/f"{panel}-errors.json").open("x", encoding="utf-8") as f:
        print(json.dumps(result, ensure_ascii=False, indent=2), file=f)
    print(panel, result["affected"], dict(counts), result["upper_fixed_classes"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name in ("reviewed", "dev"):
        audit(name, args.work/(name+"-trace23.jsonl"), args.out)
