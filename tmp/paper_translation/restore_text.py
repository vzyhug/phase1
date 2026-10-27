import json, re
from pathlib import Path
p = Path(__file__).resolve().parent
root = p.parents[1]
m = json.loads((p/'manifest.json').read_text(encoding='utf-8'))
translations = json.loads((p/'translated-final.json').read_text(encoding='utf-8'))
lines = m['lines']
for u in translations:
    idx = u['id']
    if int(idx) in [22,23,24,25,26,28,29,30,31,32,33]:
        lines[int(idx)] = ''
        continue
    text = u['text']
    tokens = m['protected'][idx]
    actual = re.findall(r'ZXQ(\d+)QXZ', text)
    assert sorted(actual) == sorted(tokens), (idx, actual, tokens)
    text = re.sub(r'ZXQ(\d+)QXZ', lambda a: tokens[a[1]], text)
    lines[int(idx)] = text.rstrip() + '\n'
result = ''.join(lines)
result = result.replace('\\usepackage[utf8]{vietnam}', '\\usepackage[utf8]{inputenc}\n\\usepackage[T1]{fontenc}')
result = result.replace('Vũ Duy Hưng', 'Vu Duy Hung')
result = re.sub(r'^subsection\{', r'\\subsection{', result, flags=re.M)
result = re.sub(r'^\s*%.*\n', '', result, flags=re.M)
result = '% English edition of paper.tex. Compile with pdfLaTeX.\n' + result
result = result.replace('13 \\, 316', '13\\,316')
(root/'paper-eng.tex').write_text(result, encoding='utf-8')
print('Created paper-eng.tex; all translated placeholders accounted for.')
