"""Remove two requested comparator rows and keep claims scoped to listed methods."""
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'paper-eng.tex'
before=p.read_bytes().decode('utf-8')
(ROOT/'tmp/paper-eng-before-remove-two-comparators.tex').write_bytes(p.read_bytes())
lines=before.splitlines(keepends=True)
removed=[line for line in lines if re.match(r'\s*(?:TCDAE|CBAM--Transformer)\s*&',line)]
assert len(removed)==10
s=''.join(line for line in lines if line not in removed)
s=s.replace('Comparisons include 13 methods,','Comparisons include 11 methods,')
old='The proposed method yields the lowest mean PRD, SSD, and MAD among the 3600-point methods in the first three ranges; at the highest intensity, TCDAE and CBAM--Transformer obtain lower errors and higher cosine similarity. These results demonstrate competitive denoising performance while identifying a limitation under stronger corruption.'
new='Among the selected 3600-point reference methods, the proposed method yields the lowest mean PRD, SSD, and MAD and the highest mean cosine similarity in all four ranges. Its errors and between-segment variability nevertheless increase under stronger corruption. These comparisons characterize performance relative to the reference methods included in this study.'
assert old in s
s=s.replace(old,new)
old="Among methods evaluated on all 3600 points, the proposed model achieves MAD 0.313, PRD 27.513\\%, output SNR 12.414 dB, and SNR improvement 13.609 dB; these are leading values within the group for the corresponding metrics. CBAM--Transformer achieves SSD 21.929 and CosSim 0.9572, compared with 22.464 and 0.9528 for the proposed model. Overall, the methods exhibit different strengths depending on the metric, while the proposed model remains competitive across multiple criteria. These results constitute a descriptive comparison on a common benchmark."
new=r'Among the selected methods evaluated on all 3600 points, the proposed model achieves SSD 22.464, MAD 0.313, PRD 27.513\%, cosine similarity 0.9528, output SNR 12.414~dB, and SNR improvement 13.609~dB. These are the most favorable reported means within this evaluation-length group for the corresponding metrics. The comparison is descriptive and is limited to the reference methods listed in Table~\ref{tab:mainresults}; it does not establish superiority over methods outside this comparison.'
assert old in s
s=s.replace(old,new)
old=r'Tables~\ref{tab:intensity_prd}--\ref{tab:intensity_cossim} report PRD, SSD, MAD, and cosine similarity across the four intensity ranges. Among methods evaluated on 3600 points, the proposed model obtains the lowest mean PRD, SSD, and MAD in the first three ranges. At $0.2\le q<0.6$, it also achieves the highest cosine similarity, 0.9842. As corruption increases, its cosine similarity falls below the transformer-based comparators, despite retaining lower error metrics through the third range.'
new=r'Tables~\ref{tab:intensity_prd}--\ref{tab:intensity_cossim} report PRD, SSD, MAD, and cosine similarity across the four intensity ranges. Among the listed methods evaluated on 3600 points, the proposed model obtains the lowest mean PRD, SSD, and MAD and the highest mean cosine similarity in all four ranges. This ranking applies to the selected reference methods and the stated evaluation length.'
assert old in s
s=s.replace(old,new)
old=r'At $1.5\le q\le2.0$, the proposed method yields PRD 39.121\%, SSD 46.403, MAD 0.5016, and cosine similarity 0.9118. CBAM--Transformer achieves 37.764\%, 39.880, 0.4760, and 0.9244, respectively, while TCDAE also outperforms the proposed method on these four measures. The proposed method has greater between-segment variability than these two comparators in this interval, particularly for SSD. This pattern motivates further analysis of difficult segments rather than a claim of uniformly superior robustness under strong noise.'
new=r'At $1.5\le q\le2.0$, the proposed method yields PRD 39.121\%, SSD 46.403, MAD 0.5016, and cosine similarity 0.9118. Compared with the lowest-intensity interval, PRD increases from 16.790\% and cosine similarity decreases from 0.9842. The sample standard deviations of SSD and PRD also increase, from 12.990 to 136.685 and from 6.632 to 19.404, respectively. Thus, favorable means relative to the selected comparators do not imply uniform performance across segments or immunity to strong corruption. Difficult segments remain a target for further analysis.'
assert old in s
s=s.replace(old,new)
old='Intensity-stratified comparisons show leading mean PRD, SSD, and MAD among the 3600-point methods over the first three noise ranges, while TCDAE and CBAM--Transformer perform better on these error metrics and cosine similarity in the highest range.'
new='Intensity-stratified comparisons show the lowest mean PRD, SSD, and MAD and the highest mean cosine similarity among the selected 3600-point reference methods in all four noise ranges. These findings are restricted to the methods included in this study; absolute errors and between-segment variability still increase at higher noise intensities.'
assert old in s
s=s.replace(old,new)
s=s.replace('Bold: its best means among 3600-point methods.','Bold: its best means among the listed 3600-point methods.')

labels={'mainresults':([2,3,4,5,6,7],{5,6,7}),
        'intensity_prd':([1,2,3,4],set()),'intensity_ssd':([1,2,3,4],set()),
        'intensity_mad':([1,2,3,4],set()),'intensity_cossim':([1,2,3,4],{1,2,3,4})}
counts={}
def reformat(m):
    table=m.group()
    label=next((label for label in labels if '\\label{tab:'+label+'}' in table),None)
    if label is None:return table
    rows=[line for line in table.splitlines() if '&' in line and line.rstrip().endswith('\\\\') and any(k in line for k in ('TFCDiff','DeScoD','DF--','CBAM--','HNF-FiLM'))]
    assert len(rows)==11
    own=next(line for line in rows if 'HNF-FiLM' in line)
    clean=re.sub(r'\\(?:textbf|mathbf)\{([0-9.]+)\}',r'\1',own)
    cells=clean.split('&')
    cols,up=labels[label]
    peers=[re.sub(r'\\(?:textbf|mathbf)\{([0-9.]+)\}',r'\1',r).split('&') for r in rows if '$^{*}$' not in r]
    value=lambda cell:float(re.search(r'\d+(?:\.\d+)?',cell).group())
    n=0
    for j in cols:
        best=(max if j in up else min)(value(row[j]) for row in peers)
        if value(cells[j])==best:
            command='textbf' if label=='mainresults' else 'mathbf'
            cells[j]=re.sub(r'\d+(?:\.\d+)?',lambda n:'\\'+command+'{'+n.group()+'}',cells[j],count=1)
            n+=1
    counts[label]=n
    return table.replace(own,'&'.join(cells),1)
s=re.sub(r'\\begin\{table\*\}.*?\\end\{table\*\}',reformat,s,flags=re.S)
assert counts=={'mainresults':6,'intensity_prd':4,'intensity_ssd':4,'intensity_mad':4,'intensity_cossim':4}
assert 'TCDAE' not in s and 'CBAM--Transformer' not in s
def data_rows(t):
    return [re.findall(r'\d+(?:\.\d+)?',line.split('&',1)[1]) for line in t.splitlines() if '&' in line and not re.match(r'\s*(?:TCDAE|CBAM--Transformer)\s*&',line)]
assert data_rows(before)==data_rows(s), 'A retained numeric entry changed'
p.write_bytes(s.encode('utf-8'))
print('Removed 10 rows from 5 tables; 11 methods retained. Updated discussion and 22 proposed winning means.')
