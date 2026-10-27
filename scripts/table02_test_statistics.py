"""Count complete QTDB held-out metadata; no inference or noise generation."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def validate_test_statistics(metadata, audits, record_names):
    if len(set(record_names)) != len(record_names) or not record_names:
        raise ValueError('Danh sách record không hợp lệ.')
    if len(audits) != len(record_names) or not audits.record_id.is_unique:
        raise ValueError('Audit phải có đúng một hàng cho mỗi record test.')
    if tuple(audits.record_id) != tuple(record_names):
        raise ValueError('Thiếu record hoặc sai thứ tự audit; không xuất thống kê một phần.')
    required = ['sample_id', 'record_id', 'unpadded_length', 'r_count', 'annotation_source']
    if not set(required).issubset(metadata.columns) or metadata[required].isna().any().any():
        raise ValueError('Metadata thiếu trường bắt buộc hoặc có giá trị rỗng.')
    if not metadata.sample_id.is_unique or not set(metadata.record_id).issubset(record_names):
        raise ValueError('Mã đoạn trùng hoặc record không thuộc test.')
    if not metadata.unpadded_length.between(2, 496).all():
        raise ValueError('Độ dài đoạn không đúng giao thức 512.')
    if not metadata.r_count.isin([0, 1]).all() or not (metadata.annotation_source == 'pu1').all():
        raise ValueError('Sai điều kiện annotation/r_count.')
    counts = metadata.groupby('record_id').size()
    reasons = ['rejected_short_interval', 'rejected_multiple_r', 'rejected_length',
               'rejected_nonfinite_or_flat']
    if not (audits.candidate_intervals == audits[reasons+['accepted_segments']].sum(axis=1)).all():
        raise ValueError('Tổng audit không khớp số đoạn ứng viên.')
    for row in audits.itertuples():
        if int(row.accepted_segments) != int(counts.get(row.record_id, 0)):
            raise ValueError(f'{row.record_id}: số đoạn trong audit không khớp metadata.')
    return {
        'reserved_test_records': len(record_names),
        'processed_test_records': len(audits),
        'test_records_with_valid_segments': int(metadata.record_id.nunique()),
        'test_valid_clean_segments': len(metadata),
        'candidate_intervals': int(audits.candidate_intervals.sum()),
        'rejected_segments': {name: int(audits[name].sum()) for name in reasons},
        'test_records': list(record_names),
        'scope': 'all held-out records, unique clean segments; no sevenfold replication',
        'inference_run': False,
    }


def collect_test_statistics(record_names, extract_record, output_dir, preprocessing_hash):
    output_dir = Path(output_dir)
    cache_dir = output_dir / 'record_cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    all_rows, audit_rows = [], []
    for index, name in enumerate(record_names, 1):
        cache = cache_dir / f'{name}_statistics_v2.json'
        if cache.is_file():
            item = json.loads(cache.read_text(encoding='utf-8'))
            if item.get('preprocessing_sha256') != preprocessing_hash:
                raise ValueError(f'{name}: cache khác mã tiền xử lý; dùng thư mục output mới.')
            rows, audit = item['metadata'], item['audit']
        else:
            # The supplied function is embedded unchanged from the U4 training notebook.
            beats, rows, audit = extract_record(name)
            if len(beats) != len(rows) or len(rows) != int(audit['accepted_segments']):
                raise ValueError(f'{name}: extraction không nhất quán.')
            if beats:
                values = np.stack(beats)
                if values.shape != (len(rows), 512) or not np.isfinite(values).all():
                    raise ValueError(f'{name}: tensor clean không hợp lệ.')
            item = {'preprocessing_sha256': preprocessing_hash, 'metadata': rows, 'audit': audit}
            cache.write_text(json.dumps(item, ensure_ascii=False), encoding='utf-8')
            del beats
        if audit['record_id'] != name or any(row['record_id'] != name for row in rows):
            raise ValueError(f'{name}: cache sai record.')
        all_rows.extend(rows)
        audit_rows.append(audit)
        print(f'[{index}/{len(record_names)}] {name}: {len(rows)} đoạn hợp lệ', flush=True)
    metadata = pd.DataFrame(all_rows, columns=[
        'sample_id', 'patient_id', 'record_id', 'clean_segment_id', 'start_sample',
        'end_sample', 'unpadded_length', 'r_count', 'annotation_source'])
    audits = pd.DataFrame(audit_rows)
    summary = validate_test_statistics(metadata, audits, record_names)
    summary['preprocessing_sha256'] = preprocessing_hash
    summary['numpy_version'] = np.__version__
    summary['pandas_version'] = pd.__version__
    return metadata, audits, summary


def save_test_statistics(metadata, audits, summary, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, frame in [('test_metadata_full.csv', metadata), ('test_record_audit.csv', audits)]:
        path = output_dir / filename
        frame.to_csv(path, index=False)
        summary[f'{filename}_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output_dir / 'table02_test_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    n_records = summary['reserved_test_records']
    n_segments = summary['test_valid_clean_segments']
    tex_row = f'Test (giữ riêng) & {n_records} & ${n_segments:,}'.replace(',', r'\,') + r'$\\'
    (output_dir / 'table02_test_row.tex').write_text(tex_row+'\n', encoding='utf-8')
    print('Dòng Bảng II:', tex_row)
    print('Output:', output_dir.resolve())
