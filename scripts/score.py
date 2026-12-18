"""Локальный оценщик по docs/solution_estimation.md (без бутстрепа).

    python -I scripts/score.py --classes extracted/docs/classes.md \
        --text-input extracted/example_dataset/public/input/text_input.jsonl \
        --text-gt extracted/example_dataset/public/labels/text_labels.jsonl \
        --img-gt extracted/example_dataset/public/labels/imgs_labels.jsonl \
        --pred-dir work/baseline_out [--per-class]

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


def match(preds, gts, iou_fn):
    """-> (tp, sum_iou). preds/gts - списки координат одного класса в одном документе."""
    if not preds or not gts:
        return 0, 0.0
    ious = [[iou_fn(p, g) for g in gts] for p in preds]
    transpose = len(preds) > len(gts)
    mat = [list(r) for r in zip(*ious)] if transpose else ious
    w = [[BIG + x if x >= IOU_THR else 0.0 for x in row] for row in mat]
    tp, s = 0, 0.0
    for i, j in hungarian_max(w):
        if mat[i][j] >= IOU_THR:
            tp, s = tp + 1, s + mat[i][j]
    return tp, s


def iou_span(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    return inter / (max(a[1], b[1]) - min(a[0], b[0]))


def iou_box(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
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


def evaluate(gt, preds, classes, coord_fn, iou_fn):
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
        for c in set(by_cls_g) | set(by_cls_p):
            t, s = match(by_cls_p[c], by_cls_g[c], iou_fn)
            tp[c] += t
            siou[c] += s
            fp[c] += len(by_cls_p[c]) - t
            fn[c] += len(by_cls_g[c]) - t
    per = {}
    for c in set(tp) | set(fp) | set(fn):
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
    ap.add_argument("--text-input", required=True)
    ap.add_argument("--text-gt", required=True)
    ap.add_argument("--img-gt", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--per-class", action="store_true")
    a = ap.parse_args()
    classes = load_classes(a.classes)
    pred_dir = Path(a.pred_dir)

    texts = {}
    for line in Path(a.text_input).read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        texts[d["id"]] = d["text"]
    gt_t = {}
    for line in Path(a.text_gt).read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        gt_t[d["id"]] = [(e["type"], (e["start"], e["end"])) for e in d["entities"]]

    def span(e, key):
        s, t = e.get("start"), e.get("end")
        if isinstance(s, int) and isinstance(t, int) and not isinstance(s, bool) and 0 <= s < t <= len(texts[key]):
            return (s, t)
        return None

    pt = read_preds(pred_dir / "text_pred.jsonl", lambda d: d["id"])
    q_text, per_t = evaluate(gt_t, pt, classes, span, iou_span) if pt is not None else (0.0, {})

    gt_i, sizes = {}, {}
    for line in Path(a.img_gt).read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        k = (d["id"], d["page"])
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

    pi = read_preds(pred_dir / "img_pred.jsonl", lambda d: (d["id"], d["page"]))
    q_img, per_i = evaluate(gt_i, pi, classes, box, iou_box) if pi is not None else (0.0, {})

    print(f"Q_text={q_text:.4f} (K={len(per_t)})  Q_img={q_img:.4f} (K={len(per_i)})  "
          f"Score={0.7 * q_text + 0.3 * q_img:.4f}")
    if a.per_class:
        for name, per in (("TEXT", per_t), ("IMG", per_i)):
            print(f"\n{name}: class TP FP FN F1 mIoU Q")
            for c, (t, f, n, f1, mi, q) in sorted(per.items(), key=lambda kv: kv[1][5]):
                print(f"  {c:28s} {t:3d} {f:3d} {n:3d} {f1:.3f} {mi:.3f} {q:.3f}")


if __name__ == "__main__":
    main()
