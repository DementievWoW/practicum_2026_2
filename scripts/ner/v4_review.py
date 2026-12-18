"""Offline, text-first review of synthetic prediction errors."""

from html import escape

PAGE = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ошибки детектора · Lex51</title><style>
body{margin:auto;max-width:980px;padding:0 16px 48px;background:#faf9f5;color:#202e34;font:17px/1.55 system-ui}
header{position:sticky;top:0;padding:12px 0;background:#faf9f5;border-bottom:2px solid #264854}
h1{font: bold 28px Georgia;margin-bottom:0}article{padding:18px 0;border-bottom:1px solid #b6c3c6}
p{white-space:pre-wrap;overflow-wrap:anywhere;margin:6px 0}small{color:#465964}
select,input{font:inherit;padding:5px;margin:3px;max-width:90%}mark{background:#ffdfda;color:#842217}mark.gold{background:#cef0de;color:#154d36}
</style><h1>Ошибки на синтетических текстах</h1>
<small>Точное сравнение границ и класса. Оценка отбора не равна вероятности. V4 использует также фиксированные веса.</small>
<header><input type="search" placeholder="Поиск по тексту" aria-label="Поиск"><select id="run" aria-label="Вариант"><option value="">Все запуски</option></select>
<select id="kind" aria-label="Ошибка"><option value="">Все ошибки</option><option value="fp">Лишние выделения</option><option value="fn">Пропуски</option></select> <b></b></header>
"""
SCRIPT = """<script>
const run=document.querySelector('#run'),kind=document.querySelector('#kind'),q=document.querySelector('input');
const docs=[...document.querySelectorAll('article')];
function show(){let n=0; for(const doc of docs){let visible=false;
 for(const p of doc.querySelectorAll('[data-run]')){p.hidden=(run.value && p.dataset.run!==run.value)||(kind.value&&!p.dataset.err.includes(kind.value));visible ||= !p.hidden}
 doc.hidden=!visible||!doc.querySelector('p').textContent.toLowerCase().includes(q.value.toLowerCase());if(!doc.hidden)n++}
 document.querySelector('b').textContent=`Документов: ${n}`}
for(const name of [...new Set([...document.querySelectorAll('[data-run]')].map(e=>e.dataset.run))].sort())run.add(new Option(name,name));
for(const e of [run,kind,q])e.oninput=show;show()</script></html>"""


def export(review, dest):
    entries = []
    for doc in review:
        text = doc["text"]
        gold = set(doc["gold"])
        lines, blocks = [], []
        has_fp = False
        for name, response in doc["runs"].items():
            scores = {tuple(span[:3]): span[3] for span in response}
            extra = scores.keys() - gold
            missed = gold - scores.keys()
            if not (extra or missed):
                continue
            has_fp |= bool(extra)
            flags = ("fp " if extra else "") + ("fn" if missed else "")
            lines.append(name)
            blocks.append(
                f'<section data-run="{name}" data-err="{flags}"><small>{name}</small>'
            )
            for title, spans, css in [
                ("Пропущено", missed, "gold"),
                ("Лишнее", extra, "pred"),
            ]:
                if not spans:
                    continue
                cursor = 0
                marked = []
                for a, b, k in sorted(spans):
                    assert cursor <= a < b <= len(text)
                    score = f" · {scores[a, b, k]:.5f}" if css == "pred" else ""
                    lines.append(f"  {title}: «{text[a:b]}»  [{a}:{b}] {k}{score}")
                    marked.append(
                        escape(text[cursor:a])
                        + f'<mark class="{css}">{escape(text[a:b])}</mark><small> ({escape(k)}{score})</small>'
                    )
                    cursor = b
                blocks.append(
                    f"<p>{title}: " + "".join(marked) + escape(text[cursor:]) + "</p>"
                )
            blocks.append("</section>")
        if lines:
            head = f"№ {doc['id']}"
            entries.append(
                (
                    not has_fp,
                    doc["id"],
                    "\n".join([head, text, *lines]),
                    f"<article><small>{head}</small><p>{escape(text)}</p>"
                    + "".join(blocks)
                    + "</article>",
                )
            )
    entries.sort()
    (dest / "errors.txt").write_text(
        "\n\n".join(e[2] for e in entries), encoding="utf-8"
    )
    (dest / "errors.html").write_text(
        PAGE + "".join(e[3] for e in entries) + SCRIPT, encoding="utf-8"
    )
    print(
        "Documents with errors:",
        len(entries),
        "including FP:",
        sum(not e[0] for e in entries),
    )
