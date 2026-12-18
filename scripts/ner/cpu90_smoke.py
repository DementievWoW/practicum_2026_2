"""Build or check synthetic multimodal fixtures for the offline contest CLI."""
import argparse
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
TEXTS = {
    "empty": "",
    "blank": "  \r\n\t",
    "negative": "Окно закрывается после нажатия кнопки.",
    "punctuation": "." * 25000,
    "emoji": "👋\r\nАдрес для связи: demo@example.invalid.",
    "dialogue": "— Заполните графу «Номер паспорта».\r\n— 000123.",
    "repeated": "Номер паспорта: 123456. Номер ВУ: 123456.",
    "log": '{"passport_number": "123456", "city": "Port-au-Prince"}',
    "bank": "БИК: 044525225",
    "long": "\r\nEmail: end@example.invalid".rjust(25000, "я"),
}
W, H = 1080, 300


def make(root):
    folder = root / "images"
    folder.mkdir(parents=True, exist_ok=False)
    with (root / "text_input.jsonl").open("x", encoding="utf-8") as out:
        for key, text in TEXTS.items():
            out.write(json.dumps({"id": key, "text": text}, ensure_ascii=False) + "\n")
    font = ImageFont.truetype("DejaVuSansMono.ttf", 36)
    sample = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(sample)
    draw.text((40, 50), "Номер паспорта: 012345", font=font, fill="black")
    draw.text((40, 150), "IP: 203.0.113.42", font=font, fill="black")
    sample.save(folder / "форма.1.png", dpi=(150, 150))
    sample.save(folder / "scan.JPEG", quality=94, dpi=(150, 150))
    blank = Image.new("RGB", (W, H), "white")
    blank.save(folder / "empty.jpg")
    sample.save(folder / "multi.pdf", save_all=True, append_images=[blank, sample], resolution=150.0)


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def check(root):
    guide = (ROOT / "extracted/docs/classes.md").read_text(encoding="utf-8")
    categories = dict(re.findall(r"^\|[^|]*\(\x60([^\x60]+)\x60\).*?\|\s*([^|]+?)\s*\|$", guide, re.M))
    assert len(categories) == 51
    assert {p.name for p in root.iterdir()} == {"text_pred.jsonl", "img_pred.jsonl"}
    texts = load(root / "text_pred.jsonl")
    pages = load(root / "img_pred.jsonl")
    ids = {("форма.1", 0), ("scan", 0), ("empty", 0), ("multi", 0), ("multi", 1), ("multi", 2)}
    assert len(texts) == len(TEXTS) and {r["id"] for r in texts} == TEXTS.keys()
    assert len(pages) == len(ids) and {(r["id"], r["page"]) for r in pages} == ids
    for row in [*texts, *pages]:
        assert isinstance(row["entities"], list)
        for ent in row["entities"]:
            assert categories[ent["type"]] == ent["category"]
            assert 0 <= ent["confidence"] <= 1
    found = {}
    for row in texts:
        text = TEXTS[row["id"]]
        last = 0
        hits = []
        for ent in row["entities"]:
            a, b = ent["start"], ent["end"]
            assert type(a) is type(b) is int and last <= a < b <= len(text)
            hits.append((ent["type"], text[a:b]))
            last = b
        found[row["id"]] = hits
    for name in ("empty", "blank", "negative", "punctuation"):
        assert not found[name], (name, found[name])
    assert ("EMAIL", "demo@example.invalid") in found["emoji"]
    assert ("EMAIL", "end@example.invalid") in found["long"]
    assert ("ПАСПОРТ_НОМЕР", "000123") in found["dialogue"]
    assert found["repeated"] == [("ПАСПОРТ_НОМЕР", "123456"), ("ВУ_НОМЕР", "123456")]
    assert ("ГОРОД", "Port-au-Prince") in found["log"]
    assert ("БИК", "044525225") in found["bank"]
    for row in pages:
        assert type(row["page"]) is int
        empty = (row["id"], row["page"]) in {("empty", 0), ("multi", 1)}
        assert bool(row["entities"]) != empty, row
        for ent in row["entities"]:
            x, y, right, bottom = ent["bbox"]
            assert 0 <= x < right <= W and 0 <= y < bottom <= H
        if not empty:
            assert any(e["type"] == "ПАСПОРТ_НОМЕР" and 350 < e["bbox"][0] < 430
                       and 45 < e["bbox"][1] < 95 and 495 < e["bbox"][2] < 570
                       for e in row["entities"]), row
    print(f"OK: {len(texts)} texts and {len(pages)} pages, Unicode offsets, types and bounds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["make", "check"])
    parser.add_argument("dir", type=Path)
    args = parser.parse_args()
    (make if args.action == "make" else check)(args.dir)
