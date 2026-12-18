"""RapidOCR (PP-OCRv5 det + кириллический rec, ONNX Runtime, CPU) -> TSV в формате Tesseract.

Пишем строки (level 4) и слова (level 5), чтобы оценивать тем же scripts/eval_ocr_tsv.py.

    work/ocr_venv/bin/python -I scripts/run_rapidocr.py <image.png> <out.tsv> [eslav|cyrillic]
"""
import sys
import time

from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

img, out = sys.argv[1], sys.argv[2]
lang = {"eslav": LangRec.ESLAV, "cyrillic": LangRec.CYRILLIC}[sys.argv[3] if len(sys.argv) > 3 else "eslav"]

t0 = time.perf_counter()
engine = RapidOCR(params={
    "Global.log_level": "error",
    "Det.ocr_version": OCRVersion.PPOCRV5, "Det.model_type": ModelType.MOBILE,
    "Rec.ocr_version": OCRVersion.PPOCRV5, "Rec.model_type": ModelType.MOBILE, "Rec.lang_type": lang,
})
t1 = time.perf_counter()
res = engine(img, return_word_box=True)
t2 = time.perf_counter()


def rect(pts):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


cols = ["level", "page_num", "block_num", "par_num", "line_num", "word_num",
        "left", "top", "width", "height", "conf", "text"]
rows = ["\t".join(cols)]
n_words = 0
for li, (box, txt, score) in enumerate(zip(res.boxes, res.txts, res.scores), start=1):
    x1, y1, x2, y2 = rect(box)
    rows.append("\t".join(map(str, [4, 1, li, 1, 1, 0, x1, y1, x2 - x1, y2 - y1, -1, ""])))
    words = res.word_results[li - 1] if res.word_results else ()
    for wi, w in enumerate(words, start=1):
        wtxt, wscore, wbox = w
        if not str(wtxt).strip():
            continue
        a, b, c, d = rect(wbox)
        rows.append("\t".join(map(str, [5, 1, li, 1, 1, wi, a, b, c - a, d - b, round(float(wscore) * 100, 1),
                                        str(wtxt).replace("\t", " ")])))
        n_words += 1
with open(out, "w", encoding="utf-8") as f:
    f.write("\n".join(rows) + "\n")
print(f"строк {len(res.txts)}, слов {n_words}; загрузка моделей {t1 - t0:.2f} с, распознавание {t2 - t1:.2f} с")
