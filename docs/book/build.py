#!/usr/bin/env python3
"""Assemble The Warp Book: concatenate the part files and inline the
enumeration data, writing ../index.html. Each part is HTML body
content; part0 opens with the <title> and <meta viewport> lines (lifted
into <head> here) followed by the stylesheet, part7 carries the
scripts. bigsigma.json is the enumeration of the first 100 inhabitants
of (data W (mk (A U0) (a A))) that feeds the hero ticker and the
chapter-14 browser; regenerate it with generate.py if outputs change."""

import pathlib

here = pathlib.Path(__file__).parent
parts = [here / f'part{i}.html' for i in range(8)]
html = '\n'.join(p.read_text() for p in parts)
html = html.replace('__BIGSIGMA_JSON__',
                    (here / 'bigsigma.json').read_text().strip())

# lift the leading <title> and <meta> lines of part0 into the head
lines = html.split('\n')
head, body_start = [], 0
for i, ln in enumerate(lines):
    if ln.startswith('<title') or ln.startswith('<meta'):
        head.append(ln)
        body_start = i + 1
    else:
        break
favicon = ('<link rel="icon" href="data:image/svg+xml,'
           '<svg xmlns=%22http://www.w3.org/2000/svg%22 '
           'viewBox=%220 0 100 100%22><text y=%22.9em%22 '
           'font-size=%2290%22>🧶</text></svg>">')
html = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        + '\n'.join(head) + '\n' + favicon + '\n</head>\n<body>\n'
        + '\n'.join(lines[body_start:]) + '\n</body>\n</html>\n')
(here.parent / 'index.html').write_text(html)
print(f'wrote {here.parent / "index.html"} ({len(html)} bytes)')
