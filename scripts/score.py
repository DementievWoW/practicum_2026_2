"""Локальный оценщик по docs/solution_estimation.md (без бутстрепа).

    python -I scripts/score.py --classes extracted/docs/classes.md \
        --text-input extracted/example_dataset/public/input/text_input.jsonl \
        --text-gt extracted/example_dataset/public/labels/text_labels.jsonl \
        --img-gt extracted/example_dataset/public/labels/imgs_labels.jsonl \
        --pred-dir work/baseline_out [--per-class] [--check-coordinates]

Сопоставление внутри (документ/страница, класс): сначала максимум пар с IoU >= 0.5,
при равенстве - максимум суммы IoU. Реализовано венгерским алгоритмом с весом BIG + IoU.
"""
import argparse
import collections
import json
import re
from pathlib import Path

IOU_THR = 0.5
BIG = 1e6  # больше любой суммы IoU в группе -> приоритет числа пар


def load_classes(path):
    md = Path(path).read_text(encoding="utf-8")
    return {m.group(1): m.group(2) for m in re.finditer(r"\(`([^`]+)`\)\s*\|[^|]*\|[^|]*\|\s*([^|]+?)\s*\|", md)}


def hungarian_max(w):
    """Максимальное по весу назначение для матрицы n x m (n <= m). Возвращает [(i, j)]."""
    n, m = len(w), len(w[0])
    INF = float("inf")
    u, v, p, way = [0.0] * (n + 1), [0.0] * (m + 1), [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = [INF] * (m + 1), [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = -w[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    return [(p[j] - 1, j - 1) for j in range(1, m + 1) if p[j]]


def match_pairs(preds, gts, iou_fn, threshold=IOU_THR):
    """Return one-to-one (prediction, reference, IoU) pairs with positive intersection."""
    if not preds or not gts:
        return []
    ious = [[iou_fn(p, g) for g in gts] for p in preds]
    transpose = len(preds) > len(gts)
    mat = [list(r) for r in zip(*ious)] if transpose else ious
    w = [[BIG + x if x > 0 and x >= threshold else 0.0 for x in row] for row in mat]
    pairs = []
    for i, j in hungarian_max(w):
        if w[i][j]:
            p, g = (j, i) if transpose else (i, j)
            pairs.append((p, g, mat[i][j]))
    return pairs


def match(preds, gts, iou_fn):
    """Count and total IoU of the pairs accepted by the contest metric."""
    pairs = match_pairs(preds, gts, iou_fn)
    return len(pairs), sum((q for _, _, q in pairs), 0.0)


def intersection_bounds(a, b):
    """Half-open intervals or pixel rectangles. Touching edges have zero overlap."""
    if b is None:
        return None
    if len(a) == len(b) == 2:
        left, right = max(a[0], b[0]), min(a[1], b[1])
        return (left, right) if left < right else None
    if len(a) != 4 or len(b) != 4:
        raise ValueError("Both inputs must be spans or both must be rectangles")
    x, y = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    return (x, y, right, bottom) if x < right and y < bottom else None


def size(a):
    if a is None:
        return 0
    if len(a) == 2:
        return a[1] - a[0]
    return (a[2] - a[0]) * (a[3] - a[1])


def iou_span(a, b):
    inter = size(intersection_bounds(a, b))
    return inter / (size(a) + size(b) - inter)


def iou_box(a, b):
    inter = size(intersection_bounds(a, b))
    union = size(a) + size(b) - inter
    return inter / union if union > 0 else 0.0


def read_preds(path, key_fn):
    """Первая валидная запись на ключ; битые строки и записи без полей игнорируются."""
    out = {}
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").split("\n"):
        try:
            d = json.loads(line)
            k = key_fn(d)
            if not isinstance(d.get("entities"), list):
                continue
        except Exception:
            continue
        out.setdefault(k, d["entities"])
    return out


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def overlap_percentages(reference, predicted):
    """Compare one region with its matched prediction. A missing pair contributes zero."""
    bounds = intersection_bounds(reference, predicted)
    inter = size(bounds)
    expected = size(reference)
    actual = size(predicted)
    union = expected + actual - inter
    return {
        "intersects": inter > 0,
        "exact": predicted is not None and tuple(reference) == tuple(predicted),
        "intersection": inter,
        "intersection_bounds": bounds,
        "iou_pct": 100 * inter / union if union else 0.0,
        "reference_covered_pct": 100 * inter / expected if expected else 0.0,
        "prediction_inside_pct": 100 * inter / actual if actual else None,
    }


def inspect_pairs(key, kind, refs, preds, accepted, by_class, iou_fn):
    """Keep accepted pairs fixed. Match the leftovers solely to diagnose partial hits."""
    chosen = {g: p for p, g, _ in accepted}
    used = set(chosen.values())
    unused = [i for i in range(len(preds)) if i not in used]
    missing = [i for i in range(len(refs)) if i not in chosen]
    partial = match_pairs([preds[i] for i in unused], [refs[i] for i in missing],
                          iou_fn, threshold=0)
    weak = {missing[g]: unused[p] for p, g, _ in partial}
    identity = {"id": key} if isinstance(key, str) else {"id": key[0], "page": key[1]}
    for i, ref in enumerate(refs):
        j = chosen.get(i, weak.get(i))
        pred = preds[j] if j is not None else None
        # Pure geometry is useful when a shifted mark touches a different entity.
        hits = [{"type": other, "bounds": box, **overlap_percentages(ref, box)}
                for other, values in by_class.items() for box in values if intersection_bounds(ref, box)]
        yield {
            **identity, "type": kind, "reference": ref, "prediction": pred,
            **overlap_percentages(ref, pred), "accepted": i in chosen,
            "intersects_any": bool(hits), "overlapping_predictions": hits,
        }


def coordinate_summary(rows):
    n = len(rows)
    result = {"references": n}
    for key in ("exact", "accepted", "intersects", "intersects_any"):
        result[key] = sum(row[key] for row in rows)
        result[key + "_pct"] = 100 * result[key] / n if n else None
    for key in ("iou_pct", "reference_covered_pct"):
        result["mean_" + key] = sum(row[key] for row in rows) / n if n else None
    result["at_least_iou_pct"] = {str(t): sum(row["iou_pct"] >= t for row in rows)
                                  for t in (50, 75, 90, 95, 100)}
    return result


def coordinate_report(rows):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row["type"]].append(row)
    return {"summary": coordinate_summary(rows),
            "by_type": {k: coordinate_summary(v) for k, v in sorted(groups.items())},
            "fields": rows}


def print_coordinates(name, summary):
    n = summary["references"]
    if not n:
        print(f"{name} · нет эталонных полей")
        return
    print(f"{name} · эталонов {n}, точные границы {summary['exact']} "
          f"({summary['exact_pct']:.2f}%), пересечение того же класса {summary['intersects']} "
          f"({summary['intersects_pct']:.2f}%), любого класса {summary['intersects_any']} "
          f"({summary['intersects_any_pct']:.2f}%), зачтено {summary['accepted']} "
          f"({summary['accepted_pct']:.2f}%), средний IoU {summary['mean_iou_pct']:.2f}%, "
          f"среднее покрытие эталона {summary['mean_reference_covered_pct']:.2f}%")


def evaluate(gt, preds, classes, coord_fn, iou_fn, checks=None):
    """gt: {key: [(cls, coord)]}; preds: {key: [raw entity]}; coord_fn(raw, key) -> coord | None."""
    tp, fp, fn, siou = (collections.Counter() for _ in range(4))
    for key, gents in gt.items():
        by_cls_g = collections.defaultdict(list)
        for c, coord in gents:
            by_cls_g[c].append(coord)
        by_cls_p = collections.defaultdict(list)
        for e in (preds or {}).get(key, []):
            c = e.get("type") if isinstance(e, dict) else None
            if not isinstance(c, str):
                continue
            ok = (c in classes and e.get("category") == classes[c]
                  and is_num(e.get("confidence")) and 0 <= e["confidence"] <= 1)
            coord = coord_fn(e, key) if ok else None
            if coord is None:
                fp[c] += 1
            else:
                by_cls_p[c].append(coord)
        for c in sorted(set(by_cls_g) | set(by_cls_p)):
            pairs = match_pairs(by_cls_p[c], by_cls_g[c], iou_fn)
            t, s = len(pairs), sum((q for _, _, q in pairs), 0.0)
            if checks is not None:
                checks.extend(inspect_pairs(key, c, by_cls_g[c], by_cls_p[c], pairs, by_cls_p, iou_fn))
            tp[c] += t
            siou[c] += s
            fp[c] += len(by_cls_p[c]) - t
            fn[c] += len(by_cls_g[c]) - t
    per = {}
    for c in sorted(set(tp) | set(fp) | set(fn)):
        if tp[c] + fp[c] + fn[c] == 0:
            continue
        f1 = 2 * tp[c] / (2 * tp[c] + fp[c] + fn[c])
        miou = siou[c] / tp[c] if tp[c] else 0.0
        per[c] = (tp[c], fp[c], fn[c], f1, miou, f1 * miou)
    q = sum(v[5] for v in per.values()) / len(per) if per else 0.0
    return q, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", required=True)
    ap.add_argument("--text-input")
    ap.add_argument("--text-gt")
    ap.add_argument("--img-gt")
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--per-class", action="store_true")
    ap.add_argument("--check-coordinates", action="store_true", help="Print overlap and exact-match percentages")
    ap.add_argument("--coordinate-report", type=Path, help="Write per-field overlap diagnostics as JSON")
    a = ap.parse_args()
    if not (a.text_gt or a.img_gt) or (a.text_gt and not a.text_input):
        ap.error("Provide --text-gt with --text-input, --img-gt, or both")
    classes = load_classes(a.classes)
    pred_dir = Path(a.pred_dir)
    audit = a.check_coordinates or a.coordinate_report is not None
    text_checks, image_checks = ([], []) if audit else (None, None)
    if a.coordinate_report and a.coordinate_report.resolve().is_relative_to(pred_dir.resolve()):
        ap.error("Save the diagnostic report outside the prediction directory")

    def records(path):
        if path:
            with Path(path).open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)

    texts = {}
    for d in records(a.text_input if a.text_gt else None):
        texts[d["id"]] = len(d["text"])
    gt_t = {}
    for d in records(a.text_gt):
        if d["id"] not in texts or d["id"] in gt_t:
            ap.error("Unknown or duplicate text reference ID")
        gt_t[d["id"]] = [(e["type"], (e["start"], e["end"])) for e in d["entities"]]

    def span(e, key):
        s, t = e.get("start"), e.get("end")
        if type(s) is int and type(t) is int and 0 <= s < t <= texts[key]:
            return (s, t)
        return None

    pt = read_preds(pred_dir / "text_pred.jsonl", lambda d: d["id"]) if a.text_gt else None
    q_text, per_t = evaluate(gt_t, pt, classes, span, iou_span, text_checks)

    gt_i, sizes = {}, {}
    for d in records(a.img_gt):
        k = (d["id"], d["page"])
        if k in gt_i:
            ap.error("Duplicate image page reference")
        sizes[k] = (d["width"], d["height"])
        gt_i[k] = [(e["type"], tuple(e["bbox"])) for e in d["entities"]]

    def box(e, key):
        b = e.get("bbox")
        if not (isinstance(b, list) and len(b) == 4 and all(is_num(x) for x in b)):
            return None
        x1, y1, x2, y2 = b
        if not (x1 < x2 and y1 < y2):
            return None
        w, h = sizes[key]
        return (min(max(x1, 0), w), min(max(y1, 0), h), min(max(x2, 0), w), min(max(y2, 0), h))

    pi = read_preds(pred_dir / "img_pred.jsonl", lambda d: (d["id"], d["page"])) if a.img_gt else None
    q_img, per_i = evaluate(gt_i, pi, classes, box, iou_box, image_checks)

    parts = []
    if a.text_gt:
        parts.append(f"Q_text={q_text:.4f} (K={len(per_t)})")
    if a.img_gt:
        parts.append(f"Q_img={q_img:.4f} (K={len(per_i)})")
    if a.text_gt and a.img_gt:
        parts.append(f"Score={0.7 * q_text + 0.3 * q_img:.4f}")
    print("  ".join(parts))
    if audit:
        reports = {}
        for key, name, gt, checks in (("text", "Текст", a.text_gt, text_checks),
                                      ("image", "Изображения", a.img_gt, image_checks)):
            if gt:
                reports[key] = coordinate_report(checks)
                print_coordinates(name, reports[key]["summary"])
        if a.coordinate_report:
            with a.coordinate_report.open("x", encoding="utf-8") as stream:
                json.dump(reports, stream, ensure_ascii=False, allow_nan=False, indent=2)
                stream.write("\n")
    if a.per_class:
        for name, per in (("TEXT", per_t), ("IMG", per_i)):
            print(f"\n{name}: class TP FP FN F1 mIoU Q")
            for c, (t, f, n, f1, mi, q) in sorted(per.items(), key=lambda kv: kv[1][5]):
                print(f"  {c:28s} {t:3d} {f:3d} {n:3d} {f1:.3f} {mi:.3f} {q:.3f}")


if __name__ == "__main__":
    main()
