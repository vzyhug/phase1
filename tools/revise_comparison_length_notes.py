"""Keep all comparator rows together and explain the 3584-sample adaptation."""
from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]
path = root/'paper-eng.tex'
before = path.read_text(encoding='utf-8')
(root/'tmp/paper-eng-before-unified-comparison.tex').write_text(before,encoding='utf-8')
s = before
changes = {
    'Comparisons include 13 methods, with three variants evaluated on 3584 samples reported separately.':
    'Comparisons include 13 methods, with three autoencoder variants evaluated on 3584-sample prefixes for encoder--decoder length compatibility.',
    'Comparisons use the same held-out clean--noisy test pairs for all methods; variants restricted to 3584 samples are identified separately.':
    'Comparisons use the same held-out clean--noisy test pairs for all methods; three autoencoder variants use the first 3584 samples of each pair, as explained in Section~\\ref{sec:benchmark3600}.',
    'Results are reported at each method\'s evaluation length. DF--FCN-DAE, CBAM--Attention-Skip, and CBAM--ECA-Skip are evaluated on 3584 points and listed separately from methods evaluated on all 3600 points. Direct comparisons are therefore made within the same evaluation-length group.':
    r'''All methods are presented together in Table~\ref{tab:mainresults}, with the evaluation length shown explicitly. DF--FCN-DAE, CBAM--Attention-Skip, and CBAM--ECA-Skip (marked $^{*}$) use 3584 samples because their encoder--decoder architectures contain five successive factor-of-two downsampling stages. A length divisible by $2^5=32$ permits exact length recovery through the corresponding upsampling stages and, for the skip-connected variants, matching temporal dimensions at skip additions. The 3600-point input is not divisible by 32; with same-padded stride-two encoding, its rounded temporal dimensions do not reverse exactly during decoding. We therefore use the longest compatible prefix, $3584=112\times32$, without modifying these architectures. The final 16 samples (approximately 44.4~ms, or 0.44\% of the segment) are omitted from both the noisy input and the clean reference used for scoring these three methods. The remaining methods use all 3600 samples. The shared tables retain this length distinction; in particular, SSD sums errors over different numbers of samples, so its cross-length values require caution.''',
    'Reported means on the 3600-point QTDB mixed-noise benchmark; variants evaluated on 3584 points are listed separately':
    'Mean denoising metrics on the QTDB mixed-noise benchmark ($L$: evaluation length; $^{*}$: 3584-sample prefix)',
    'DF: DeepFilter. PRD uses the energy of the mean-centered clean reference for each segment, as defined in~\\eqref{eq:prd}.':
    r'DF: DeepFilter. $^{*}$: the first 3584 samples are used for encoder--decoder length compatibility; other methods use 3600 samples. PRD uses the mean-centered clean reference, as defined in~\eqref{eq:prd}.',
    'Bold indicates the best mean within each evaluation-length group. All methods use the same test pairs in each intensity interval; 3584-point and 3600-point rows are not ranked jointly.':
    r'$^{*}$: 3584-sample prefix for encoder--decoder length compatibility; other rows use 3600 samples. Bold indicates the best mean among 3600-point methods. All rows use the same test pairs within each interval.',
    'Three baseline variants process 3584 points and remain a separate comparison group.':
    'Three baseline variants process 3584-sample prefixes for encoder--decoder length compatibility and are marked in the same comparison tables.',
}
for old,new in changes.items():
    if old not in s:
        raise ValueError(f'Missing text: {old[:90]}')
    s = s.replace(old,new)

# Remove subgroup headings and their internal divider, retaining one table per metric.
s = re.sub(r' \\midrule\n \\multicolumn\{[58]\}\{@\{\}l\}\{\\textit\{Evaluated on 3584 points:[^\n]*\n', '', s)
s = re.sub(r' \\multicolumn\{[58]\}\{@\{\}l\}\{\\textit\{Evaluated on (?:all )?3600 points\}\}\\\\\n', '', s)

# Mark only the three shortened methods and remove their separate-group bold winners.
lines = []
for line in s.splitlines(keepends=True):
    if re.match(r'\s*(DF--FCN-DAE|CBAM--Attention-Skip|CBAM--ECA-Skip) &',line):
        line = line.replace(' &', r'$^{*}$ &',1)
        line = re.sub(r'\\mathbf\{([^{}]+)\}',r'\1',line)
    lines.append(line)
s=''.join(lines)
s=s.replace(r'\renewcommand{\arraystretch}{1.08}',r'\renewcommand{\arraystretch}{1.04}')

# Presentation edits must not change any stored metric values.
old_rows = [line for line in before.splitlines() if re.match(r'\s*(?:TFCDiff|DeScoD|DF--|TCDAE|CBAM--|Proposed \(HNF)',line) and '&' in line]
new_rows = [line for line in s.splitlines() if re.match(r'\s*(?:TFCDiff|DeScoD|DF--|TCDAE|CBAM--|Proposed \(HNF)',line) and '&' in line]
numbers = lambda rows: [re.findall(r'\d+(?:\.\d+)?', row.split('&',1)[1]) for row in rows]
assert numbers(old_rows) == numbers(new_rows), 'A numeric table entry changed'
assert s.count(r'CBAM--Attention-Skip$^{*}$ &') == 5
assert 'separate comparison group' not in s
assert 'ranked separately' not in s
assert '3586' not in s
path.write_text(s,encoding='utf-8')
print('Updated five comparison tables; all numeric entries preserved.')
