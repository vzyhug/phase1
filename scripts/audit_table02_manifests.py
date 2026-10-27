"""Validate supplied U4 training manifests without modifying the source CSVs."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def sha_array(values):
    values = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(values.shape).encode('ascii'))
    digest.update(str(values.dtype).encode('ascii'))
    digest.update(values.tobytes())
    return digest.hexdigest()


def audit_table02(root):
    directory = root / 'output/logs'
    paths = {name: directory / name for name in (
        'train_metadata_full.csv', 'train_validation_split.csv', 'train_record_audit.csv')}
    meta, split, audit = [pd.read_csv(paths[name]) for name in paths]
    checkpoint_path = root / 'checkpoints/mix/best_u4_mix7_protocol1_mixed512_100ep_v1.pth'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    assert (checkpoint['ablation_id'], checkpoint['artifact'], checkpoint['protocol']) == ('U4', 'MIX7', 1)
    assert len(meta) == len(split) > 0
    assert not meta.isna().any().any() and not split.isna().any().any()
    assert meta.sample_id.is_unique and split.sample_id.is_unique and audit.record_id.is_unique
    assert meta[['sample_id', 'record_id']].equals(split[['sample_id', 'record_id']])
    assert meta.sample_id.equals(meta.clean_segment_id)
    assert meta.patient_id.equals(meta.record_id)
    assert set(split['split']) == {'train', 'validation'}
    assert tuple(audit.record_id) == tuple(checkpoint['train_records'])
    assert set(meta.record_id).issubset(checkpoint['train_records'])
    assert not set(meta.record_id).intersection(checkpoint['test_records'])
    assert set(checkpoint['train_records']).isdisjoint(checkpoint['test_records'])
    assert meta.unpadded_length.between(2, 496).all()
    assert meta.r_count.isin([0, 1]).all() and (meta.annotation_source == 'pu1').all()
    assert (meta.end_sample > meta.start_sample).all()
    counts = meta.groupby('record_id').size()
    assert all(int(row.accepted_segments) == int(counts.get(row.record_id, 0))
               for row in audit.itertuples())
    reasons = ['rejected_short_interval', 'rejected_multiple_r', 'rejected_length',
               'rejected_nonfinite_or_flat']
    assert (audit.candidate_intervals == audit[reasons+['accepted_segments']].sum(axis=1)).all()

    # Kaggle/Linux int64 must be explicit: Windows RandomState returns int32.
    permutation = np.random.RandomState(1234).permutation(len(meta)).astype(np.int64)
    cut = int(0.70*len(permutation))
    train_indices, validation_indices = permutation[:cut], permutation[cut:]
    fingerprint = checkpoint['data_fingerprint']
    assert sha_array(train_indices) == fingerprint['train_indices']
    assert sha_array(validation_indices) == fingerprint['validation_indices']
    expected_split = np.full(len(meta), 'validation', dtype=object)
    expected_split[train_indices] = 'train'
    assert np.array_equal(split['split'].to_numpy(), expected_split)
    train_ids = set(split.loc[split['split'] == 'train', 'sample_id'])
    validation_ids = set(split.loc[split['split'] == 'validation', 'sample_id'])
    assert train_ids.isdisjoint(validation_ids)
    train_records = set(split.loc[split['split'] == 'train', 'record_id'])
    validation_records = set(split.loc[split['split'] == 'validation', 'record_id'])
    result = {
        'source_sha256': {name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for name, path in paths.items()},
        'checkpoint_name': checkpoint_path.name,
        'checkpoint_sha256': hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        'training_pool_records_processed': len(audit),
        'training_pool_records_with_accepted_segments': int(meta.record_id.nunique()),
        'training_pool_accepted_segments': len(meta),
        'train': {'records_with_segments': len(train_records), 'segments': len(train_ids)},
        'validation': {'records_with_segments': len(validation_records), 'segments': len(validation_ids)},
        'train_validation_shared_records': len(train_records & validation_records),
        'train_validation_shared_segment_ids': len(train_ids & validation_ids),
        'test': {'reserved_records': len(checkpoint['test_records']), 'accepted_segments': None,
                 'status': 'not available in the three supplied training manifests'},
        'zero_accepted_records': audit.loc[audit.accepted_segments == 0].to_dict('records'),
        'candidate_intervals': int(audit.candidate_intervals.sum()),
        'rejected_segments_by_reason': {name: int(audit[name].sum()) for name in reasons},
        'split_rule': 'RandomState(1234), floor(0.70*N); Linux int64 fingerprints matched',
        'checks': 'IDs/order/nulls/record membership/audit reconciliation/split hashes passed',
        'grain': 'unique clean ECG segments, not sevenfold noise combinations or batches',
        'limitation': 'No train_clean_full.npy supplied; clean waveform fingerprint not recomputed.',
    }
    return result


def main(root):
    result = audit_table02(root)
    output = root / 'output/table02'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'manifest_audit.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main(Path(__file__).resolve().parents[1])
