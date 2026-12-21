"""Read literal content only. All candidate spans refer to the unmodified source."""

import re

from .structure import aliases, candidates, normalize, valid

assign = re.compile(
    r"""(?<![.\w])([\w-]{1,72})[ \t]*=[ \t]*(?:"([^"\\\r\n]*)"|'([^'\\\r\n]*)')(?=[,\s)]|$)"""
)
sql = re.compile(r"""\bINSERT\s+INTO\s+[\w.]+\s*\(([^()]{1,1800})\)\s*VALUES\s*""", re.I)
column = re.compile(r'\s*(?:"([\w -]+)"|([\w]+))\s*')
literal = re.compile(r"\s*'([^'\\\r\n]{1,180})'\s*")
turn = re.compile(
    r"(?im)^[^:\n\r]{1,48}:[ \t]*([^:?\r\n]{1,100})\?\s*\r?\n[ \t]*(?:абонент|мой ответ|ответ|голос на линии|собеседник|reply|answer|client|клиент):[ \t]*([^\r\n]+)"
)
pipe = re.compile(r"(?m)^\|([^\r\n]+)\|[ \t]*\r?$")


def sql_fields(text):
    for head in sql.finditer(text):
        names = []
        for item in head[1].split(","):
            col = column.fullmatch(item)
            if not col:
                break
            names.append(col[1] or col[2])
        else:
            if len(set(map(normalize, names))) != len(names):
                continue
            i = head.end()
            while i < len(text) and text[i] == "(":
                fields = []
                i += 1
                for j, name in enumerate(names):
                    value = literal.match(text, i)
                    if not value:
                        break
                    i = value.end()
                    if i >= len(text) or text[i] != (")" if j == len(names) - 1 else ","):
                        break
                    fields.append((name, *value.span(1)))
                    i += 1
                else:
                    yield from fields
                    comma = re.compile(r"\s*,\s*").match(text, i)
                    if comma:
                        i = comma.end()
                        continue
                break


def extra(text):
    if "=" in text:
        for m in assign.finditer(text):
            yield m[1], *m.span(2 if m[2] is not None else 3)
    if "insert" in text.lower():
        yield from sql_fields(text)
    if "?" in text:
        for m in turn.finditer(text):
            yield m[1], *m.span(2)
    if "|" in text and "---" in text:
        header = None
        prior = None
        end = 0
        for row in pipe.finditer(text):
            if text[end : row.start()] not in ("\n", "\r\n"):
                header = prior = None
            end = row.end()
            cells = [
                (row.start(1) + m.start(), row.start(1) + m.end())
                for m in re.finditer(r"[^|]+", row[1])
            ]
            vals = [text[a:b].strip() for a, b in cells]
            if len(cells) != row[1].count("|") + 1:
                header = prior = None
                continue
            if (
                prior
                and len(vals) == len(prior)
                and all(re.fullmatch(r":?-{3,}:?", v) for v in vals)
            ):
                header = prior
            elif header and len(header) == len(cells):
                for k, span in zip(header, cells):
                    yield k, *span
            prior = vals


def supplement(text, extended=True):
    _, found = candidates(text)
    if extended:
        for key, a, b in extra(text):
            k = aliases.get(normalize(key))
            if k:
                a += len(text[a:b]) - len(text[a:b].lstrip())
                b = a + len(text[a:b].rstrip())
                if valid(k, text[a:b]):
                    found.add((a, b, k))
    return found


def combine(before, proposals):
    # Check overlaps against original predictions and earlier additions. Prefer full values.
    taken = set(before)
    for a, b, k in sorted(proposals, key=lambda x: (x[0], -x[1], x[2])):
        if not any(a < y and b > x for x, y, _ in taken):
            taken.add((a, b, k))
    return taken
