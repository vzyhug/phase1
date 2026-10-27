import json
import re
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'tmp' / 'paper_translation'
WORK.mkdir(exist_ok=True)
NS = 'urn:oasis:names:tc:xliff:document:1.2'
ET.register_namespace('', NS)
def tag(s): return '{' + NS + '}' + s

def prepare():
    lines = (ROOT / 'paper.tex').read_text(encoding='utf-8').splitlines(keepends=True)
    root = ET.Element(tag('xliff'), version='1.2')
    file = ET.SubElement(root, tag('file'), {'source-language':'vi', 'target-language':'en-US', 'datatype':'plaintext', 'original':'paper.tex'})
    body = ET.SubElement(file, tag('body'))
    protected = {}
    # Preserve mathematics, references, paths, identifiers, and LaTeX syntax.
    token = re.compile(r'\$[^$]*\$|\\(?:cite|ref|eqref|label|url|nolinkurl|includegraphics|systempanelinclude|waveformpanelinclude|texttt|begin|end|renewcommand|newcommand|def|usepackage|AtBeginDocument|pdfstringdefDisableCommands)(?:\[[^\]]*\])?\{[^{}]*\}|\\[A-Za-z@]+\*?(?:\[[^\]]*\])?|\\[^A-Za-z@]|[{}&~]|\d+(?:[.,]\d+)*(?:--\d+(?:[.,]\d+)*)?')
    for i, line in enumerate(lines):
        if line.lstrip().startswith('%') or not re.search(r'[^\x00-\x7f]', line):
            continue
        if '\\IEEEauthorblockN' in line:
            continue
        unit = ET.SubElement(body, tag('trans-unit'), id=str(i), **{'xml:space':'preserve'})
        src = ET.SubElement(unit, tag('source'))
        pos = 0
        parts = {}
        last = None
        for j, m in enumerate(token.finditer(line)):
            before = line[pos:m.start()]
            if last is None: src.text = before
            else: last.tail = before
            last = ET.SubElement(src, tag('ph'), id=str(j))
            last.text = m.group()
            parts[str(j)] = m.group()
            pos = m.end()
        if last is None: src.text = line
        else: last.tail = line[pos:]
        protected[str(i)] = parts
    ET.ElementTree(root).write(WORK / 'paper.xliff', encoding='utf-8', xml_declaration=True)
    (WORK / 'manifest.json').write_text(json.dumps({'lines':lines,'protected':protected}, ensure_ascii=False), encoding='utf-8')
    print('Prepared', len(protected), 'translation units')

def restore():
    data = json.loads((WORK / 'manifest.json').read_text(encoding='utf-8'))
    lines = data['lines']
    tree = ET.parse(WORK / 'paper-translated.xliff')
    count = 0
    for unit in tree.iter(tag('trans-unit')):
        idx = unit.attrib['id']
        target = unit.find(tag('target'))
        if target is None: raise ValueError('Missing target ' + idx)
        parts = data['protected'][idx]
        seen = []
        out = target.text or ''
        for child in target:
            key = child.attrib['id']
            out += parts[key] + (child.tail or '')
            seen.append(key)
        if sorted(seen) != sorted(parts): raise ValueError('Placeholder mismatch ' + idx)
        lines[int(idx)] = out.rstrip('\r\n') + '\n'
        count += 1
    if count != len(data['protected']): raise ValueError('Missing translation units')
    result = ''.join(lines)
    result = result.replace('\\usepackage[utf8]{vietnam}', '\\usepackage[utf8]{inputenc}\n\\usepackage[T1]{fontenc}')
    # IEEEtran supplies the English caption and algorithm defaults.
    result = re.sub(r'^\\renewcommand\{\\(?:abstractname|IEEEkeywordsname|figurename|tablename|refname|algorithmicrequire|algorithmicensure|algorithmicfor|algorithmicdo|algorithmicendfor)\}.*\n', '', result, flags=re.M)
    result = re.sub(r'^\\AtBeginDocument\{\\renewcommand\{\\refname\}.*\n', '', result, flags=re.M)
    result = result.replace('Vũ Duy Hưng', 'Vu Duy Hung')
    (ROOT / 'paper-eng.tex').write_text(result, encoding='utf-8')
    print('Restored', count, 'translation units into paper-eng.tex')

if __name__ == '__main__':
    import sys
    restore() if 'restore' in sys.argv else prepare()
