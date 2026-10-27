"""Audit the supplied benchmark summary and format Table V without inventing SD/RMSE.

The file ending in .csv is actually an XLSX container. Read its XML without
renaming or altering the author's source. No spreadsheet is authored here.
"""

import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'ECG_denoising_comparison.csv'
DATA = ROOT / 'common_qtdb_mixed_bwem_ma_3600_ntype1.npz'
NS = {'x': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
DISPLAY_NAMES = {
    'MyModel': 'Đề xuất (MyModel)', 'TFCDiff': 'TFCDiff', 'DeScoD': 'DeScoD',
    'DeepFilter_DRNN': 'DF--DRNN', 'DeepFilter_FCN_DAE': 'DF--FCN-DAE',
    'DeepFilter_Vanilla_L': 'DF--Vanilla-L', 'DeepFilter_Vanilla_NL': 'DF--Vanilla-NL',
    'DeepFilter_Multibranch_LANL': 'DF--Multibranch LANL',
    'DeepFilter_Multibranch_LANLD': 'DF--Multibranch LANLD', 'TCDAE': 'TCDAE',
    'CBAM_Attention_Skip_DAE': 'CBAM--Attention-Skip',
    'CBAM_ECA_Skip_DAE': 'CBAM--ECA-Skip', 'CBAM_Transformer_DAE': 'CBAM--Transformer',
}


def read_source():
    with zipfile.ZipFile(SOURCE) as archive:
        strings = []
        if 'xl/sharedStrings.xml' in archive.namelist():
            strings = [''.join(node.itertext()) for node in
                       ET.fromstring(archive.read('xl/sharedStrings.xml')).findall('x:si', NS)]
        sheet = ET.fromstring(archive.read('xl/worksheets/sheet1.xml'))
        rows = []
        for row in sheet.findall('.//x:sheetData/x:row', NS):
            values = {}
            for cell in row.findall('x:c', NS):
                column = ''.join(c for c in cell.attrib['r'] if c.isalpha())
                value_node = cell.find('x:v', NS)
                value = value_node.text if value_node is not None else ''
                if cell.attrib.get('t') == 's':
                    value = strings[int(value)]
                elif cell.attrib.get('t') == 'inlineStr':
                    value = ''.join(cell.find('x:is', NS).itertext())
                values[column] = value
            if any(values.values()):
                rows.append(values)
    headers = rows[0]
    result = []
    for row in rows[1:]:
        item = {name: row.get(column, '') for column, name in headers.items()}
        if not item.get('model'):
            continue
        for key in item:
            if key != 'model':
                item[key] = float(item[key])
                if not np.isfinite(item[key]):
                    raise ValueError(f'Nonfinite metric: {key}')
        item['metric_length'] = int(item['metric_length'])
        result.append(item)
    if len({item['model'] for item in result}) != len(result):
        raise ValueError('Duplicate model rows')
    if set(item['model'] for item in result) != set(DISPLAY_NAMES):
        raise ValueError('Unexpected/missing models in benchmark source')
    return result


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    rows = read_source()
    with np.load(DATA, allow_pickle=False) as data:
        clean = data['clean_test'][:, 0].astype(np.float64)
        noisy = data['noisy_test'][:, 0].astype(np.float64)
        if clean.shape != noisy.shape or clean.shape[1] != 3600:
            raise ValueError('Common test has incorrect shape')
        sampling_rate = int(data['sampling_rate'])
        noise_version = int(data['noise_version'])
        record_count = len(np.unique(data['record_id_test']))
        source_ids = data['sample_id_test']
        assert len(np.unique(source_ids)) == len(clean)
    snr_means = {}
    for length in sorted({row['metric_length'] for row in rows}):
        x, y = clean[:, :length], noisy[:, :length]
        snr = 10*np.log10(np.sum(x*x, axis=1)/np.maximum(np.sum((x-y)**2, axis=1), 1e-12))
        snr_means[length] = float(snr.mean())
    for row in rows:
        assert abs(row['SNR_in']-snr_means[row['metric_length']]) < 1e-10
        assert abs(row['SNR_out']-row['SNR_in']-row['ImSNR']) < 1e-10
        assert row['SSD↓'] >= 0 and row['MAD↓'] >= 0
        assert -1 <= row['COS_SIM↑'] <= 1
    full = [row for row in rows if row['metric_length'] == 3600]
    shorter = [row for row in rows if row['metric_length'] != 3600]
    full.sort(key=lambda row: row['model'] == 'MyModel')
    metrics = [('SSD↓', 3, min), ('MAD↓', 3, min), ('PRD_standard↓', 3, min),
               ('COS_SIM↑', 4, max), ('SNR_out', 3, max), ('ImSNR', 3, max),
               ('latency_ms', 2, None)]
    best = {key: reducer(row[key] for row in full)
            for key, _, reducer in metrics if reducer is not None}
    formatted = []
    for title, group, highlight in [('Chấm trên toàn bộ 3600 điểm', full, True),
                                     ('Chấm trên 3584 điểm: không xếp hạng chung', shorter, False)]:
        formatted.append(r'\multicolumn{9}{@{}l}{\textit{' + title + r'}}\\')
        for row in group:
            label = DISPLAY_NAMES[row['model']]
            if row['model'] == 'MyModel':
                label = r'\textbf{' + label + '}'
            values = [label, str(row['metric_length'])]
            for key, decimals, reducer in metrics:
                value = f'{row[key]:.{decimals}f}'
                if highlight and reducer is not None and np.isclose(row[key], best[key], rtol=0, atol=1e-12):
                    value = r'\textbf{' + value + '}'
                values.append(value)
            formatted.append(' & '.join(values) + r'\\')
        formatted.append(r'\midrule')
    output = ROOT/'output/table05'
    output.mkdir(parents=True, exist_ok=True)
    (output/'benchmark_table_rows.tex').write_text('\n'.join(formatted[:-1])+'\n', encoding='utf-8')
    report = {
        'source_file': SOURCE.name, 'source_format': 'XLSX, despite .csv filename',
        'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'dataset_file': DATA.name, 'test_clean_noisy_shape': list(clean.shape),
        'test_record_count': record_count, 'sampling_rate': sampling_rate,
        'noise_version': noise_version, 'snr_input_means_recomputed': snr_means,
        'rows_3600': len(full), 'rows_3584': len(shorter), 'rows': rows,
        'limitations': [
            'Summary-only values; no SD or mean RMSE supplied.',
            'Matching aggregate SNR is a consistency check, not sample-ID proof for each prediction.',
            'PRD_standard retained by source name; not equated with PRD_E without its metric code.',
            'Latency hardware/batch/shot/warmup metadata not supplied; no speed ranking.',
            'MyModel row does not establish the identity of the U4 MIX7 512 checkpoint.',
        ],
    }
    (output/'benchmark_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print((output/'benchmark_table_rows.tex').read_text(encoding='utf-8'))
    print('Validated dataset:', clean.shape, '| test records:', record_count)
    print('Input SNR:', snr_means)


if __name__ == '__main__':
    main()
