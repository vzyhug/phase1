"""Source-backed U0-U4 evaluation helpers, embedded in the portable notebook."""

import gc
import hashlib
import json
import math
from io import StringIO
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
from scipy import signal
import scipy
import torch
import wfdb


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def array_sha(values):
    values = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(values.shape).encode('ascii'))
    digest.update(str(values.dtype).encode('ascii'))
    digest.update(values.tobytes())
    return digest.hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                     separators=(',', ':')).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def checkpoint_preflight(directory, network_sources, expected_architectures,
                         variants=('U0', 'U1', 'U2', 'U3', 'U4')):
    receipts, paths, reference = {}, {}, None
    directory = Path(directory)
    if not variants or not set(variants).issubset({'U0', 'U1', 'U2', 'U3', 'U4'}):
        raise ValueError('Requested checkpoint variants are invalid.')
    for variant in variants:
        name = f'best_{variant.lower()}_mix7_protocol1_mixed512_100ep_v1.pth'
        direct = directory/name
        matches = [direct] if direct.is_file() else sorted(directory.rglob(name))
        if len(matches) != 1:
            raise FileNotFoundError(f'{variant}: cần đúng một {name} trong {directory}; thấy {len(matches)}')
        path = matches[0]
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if (payload.get('ablation_id'), payload.get('artifact'), payload.get('protocol')) != (variant, 'MIX7', 1):
            raise ValueError(f'{variant}: checkpoint khác giao thức.')
        config = dict(payload['config'])
        architecture = config.pop('architecture')
        if architecture != expected_architectures[variant]:
            raise ValueError(f'{variant}: architecture metadata không khớp source.')
        if config['model_normalization'] != 'per_segment_clean_maxabs_shared_with_noisy_v1':
            raise ValueError('Không phải normalization MIX7-512.')
        if config['preprocessing_version'] != 'qtdb_pu1_p_and_beat_40ms_reflect100ms_360hz_endpoints_pad16_v2':
            raise ValueError('Khác tiền xử lý 512.')
        if config['data_protocol'] != 'qtdb_nstdb_balanced_7_nonempty_masks_512_v1':
            raise ValueError('Khác phân phối train MIX7.')
        common = {'config': config, 'train_records': list(payload['train_records']),
                  'test_records': list(payload['test_records']),
                  'data_fingerprint': payload['data_fingerprint']}
        if reference is None:
            reference = common
        if common != reference:
            raise ValueError(f'{variant}: data/loss/diffusion/training config khác các checkpoint còn lại.')
        if len(common['test_records']) != 14 or set(common['train_records']) & set(common['test_records']):
            raise ValueError('Danh sách record test không hợp lệ.')
        if 'ema_model_state_dict' not in payload:
            raise ValueError(f'{variant}: thiếu EMA; không tự fallback raw.')
        paths[variant] = path
        receipts[variant] = {
            'checkpoint_name': path.name, 'checkpoint_sha256': file_sha(path),
            'best_epoch': int(payload['epoch'])+1,
            'best_validation_loss_raw': float(payload['best_validation_loss']),
            'parameters': int(payload['parameter_count']), 'architecture': architecture,
            'network_source_sha256': hashlib.sha256(network_sources[variant].encode()).hexdigest(),
            'config': payload['config'],
        }
        del payload
        gc.collect()
    return paths, receipts, reference


def load_variant(variant, path, receipt, network_sources, weights, device):
    if file_sha(path) != receipt['checkpoint_sha256']:
        raise ValueError('Checkpoint đã đổi sau preflight.')
    if weights not in ('ema', 'raw'):
        raise ValueError('Chọn ema hoặc raw, áp dụng thống nhất.')
    namespace = {'torch': torch, 'math': math}
    exec(network_sources[variant], namespace)
    payload = torch.load(path, map_location='cpu', weights_only=True)
    config = receipt['config']
    model = namespace['ResearchLossDDPM'](
        namespace['UNet1D'](2, 80, 128, 1), config, device).to(device)
    key = 'ema_model_state_dict' if weights == 'ema' else 'state_dict'
    model.load_state_dict(payload[key], strict=True)
    if sum(p.numel() for p in model.parameters()) != receipt['parameters']:
        raise ValueError('Số tham số không khớp checkpoint.')
    del payload
    model.eval()
    return model


def full_test_pairs(reference, directory, preprocessing_hash, extract_record,
                    validate_statistics, smoke_max_clean=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    records = tuple(reference['test_records'])
    selected_records = records if smoke_max_clean is None else records[:1]
    parts, rows, audits = [], [], []
    for name in selected_records:
        cache = directory/f'{name}_clean512.npz'
        if cache.is_file():
            with np.load(cache, allow_pickle=False) as saved:
                if saved['preprocessing_hash'].item() != preprocessing_hash:
                    raise ValueError('Cache khác tiền xử lý; dùng thư mục cache mới.')
                clean = saved['clean']
                metadata = json.loads(saved['metadata'].item())
                audit = json.loads(saved['audit'].item())
        else:
            beats, metadata, audit = extract_record(name)
            clean = np.stack(beats).astype(np.float32) if beats else np.empty((0, 512), np.float32)
            np.savez_compressed(cache, clean=clean, metadata=json.dumps(metadata),
                                audit=json.dumps(audit), preprocessing_hash=preprocessing_hash)
        if clean.shape != (len(metadata), 512) or not np.isfinite(clean).all():
            raise ValueError(f'{name}: cache clean không hợp lệ.')
        if audit['record_id'] != name or any(row['record_id'] != name for row in metadata):
            raise ValueError('Cache sai record.')
        parts.append(clean); rows.extend(metadata); audits.append(audit)
        print(f'{name}: {len(metadata)} đoạn test', flush=True)
    raw = np.concatenate(parts)
    metadata = pd.DataFrame(rows)
    audit_frame = pd.DataFrame(audits)
    statistics = validate_statistics(metadata, audit_frame, selected_records)
    if smoke_max_clean is not None:
        if smoke_max_clean < 7:
            raise ValueError('Smoke test cần >=7 đoạn để có đủ bảy mask.')
        raw = raw[:smoke_max_clean]
        metadata = metadata.iloc[:len(raw)].copy()
    # Never publish a smoke audit as the 14-record Table II count.
    if smoke_max_clean is None:
        audit_frame.to_csv(directory/'test_record_audit.csv', index=False)
        metadata.to_csv(directory/'test_metadata_full.csv', index=False)
    noise = {}
    for artifact in ('BW', 'EM', 'MA'):
        cache = directory/f'{artifact.lower()}_360.npy'
        if cache.is_file():
            values = np.load(cache, allow_pickle=False)
        else:
            record = wfdb_read_with_retry(wfdb.rdrecord, artifact.lower(), pn_dir='nstdb/1.0.0')
            values = record.p_signal.astype(np.float32)
            if int(record.fs) != 360:
                values = signal.resample(values, int(round(len(values)*360/float(record.fs))), axis=0).astype(np.float32)
            np.save(cache, values)
        if values.ndim != 2 or values.shape[1] < 2 or not np.isfinite(values).all():
            raise ValueError('NSTDB không hợp lệ.')
        if array_sha(values) != reference['data_fingerprint'][f'{artifact.lower()}_noise']:
            raise ValueError(f'{artifact}: hash không khớp nguồn NSTDB lúc train.')
        noise[artifact] = values
    clean, noisy, manifest = balanced_test_pairs(raw, metadata, noise)
    manifest_text = manifest.to_csv(index=False, float_format='%.17g')
    receipt = {'scope': 'FULL_TEST' if smoke_max_clean is None else 'SMOKE',
               'pair_rule': 'balanced_7_one_mask_per_clean_test_second_half_channel1_v1',
               'seed': 1234, 'clean_sha256': array_sha(clean), 'noisy_sha256': array_sha(noisy),
               'manifest_sha256': hashlib.sha256(manifest_text.encode()).hexdigest(),
               'preprocessing_sha256': preprocessing_hash, 'test_statistics': statistics,
               'pairs': len(clean), 'noise_group_counts': manifest.noise_group.value_counts().to_dict()}
    manifest.to_csv(directory/('pair_manifest.csv' if smoke_max_clean is None else 'pair_manifest_SMOKE.csv'), index=False)
    atomic_json(directory/('data_receipt.json' if smoke_max_clean is None else 'data_receipt_SMOKE.json'), receipt)
    return clean, noisy, manifest, receipt


def balanced_test_pairs(raw, metadata, noise):
    names = ('BW', 'EM', 'MA', 'BW+EM', 'BW+MA', 'EM+MA', 'BW+EM+MA')
    if len(raw) < 7 or len(raw) != len(metadata) or not metadata.sample_id.is_unique:
        raise ValueError('Cần đủ đoạn duy nhất cho bảy nhóm.')
    pool = np.tile(np.arange(7, dtype=np.uint8), (len(raw)+6)//7)[:len(raw)]
    masks = np.random.RandomState(1234+404).permutation(pool)
    levels = np.random.RandomState(1234).randint(20, 200, size=len(raw)).astype(np.float32)/100
    clean, noisy, rows = np.empty_like(raw), np.empty_like(raw), []
    for index, value in enumerate(raw):
        group = names[int(masks[index])]
        patches, starts = [], {}
        for artifact in group.split('+'):
            source = noise[artifact]
            midpoint = len(source)//2
            heldout = source[midpoint:, 1]  # Protocol 1: opposite train channel, second time half
            count = len(heldout)//512
            if count < 1:
                raise ValueError('NSTDB test half quá ngắn.')
            start = (index % count)*512
            patches.append(heldout[start:start+512]); starts[artifact] = midpoint+start
        mixture = np.sum(np.stack(patches), axis=0)
        if np.ptp(value) <= 0 or np.ptp(mixture) <= 0:
            raise ValueError('Đoạn clean hoặc tổng nhiễu có biên độ bằng 0.')
        scale = max(float(np.max(np.abs(value))), 1e-8)
        clean[index] = value/scale
        noisy[index] = (value+float(levels[index])*float(np.ptp(value))/float(np.ptp(mixture))*mixture)/scale
        row = metadata.iloc[index].to_dict()
        row.update({'pair_id': f"{row['sample_id']}|{group}", 'noise_group': group,
                    'noise_level_r': float(levels[index]), 'clean_maxabs_scale': scale,
                    'noise_start_json': json.dumps(starts, sort_keys=True),
                    'noise_channel_zero_based': 1, 'noise_half': 'second', 'insert_offset': 16})
        rows.append(row)
    if not np.isfinite(noisy).all():
        raise ValueError('Input không hữu hạn.')
    return clean, noisy, pd.DataFrame(rows)


def compute_metrics(clean, noisy, prediction, manifest, latency_ms, region):
    if clean.shape != noisy.shape or clean.shape != prediction.shape or not np.isfinite(prediction).all():
        raise ValueError('Prediction/input không hợp lệ.')
    if region not in ('full512', 'valid') or len(clean) != len(manifest):
        raise ValueError('Metric region hoặc metadata sai.')
    rows = []
    for i, row in enumerate(manifest.to_dict('records')):
        sl = slice(None) if region == 'full512' else slice(16, 16+int(row['unpadded_length']))
        x, y, p = [a[i, sl].astype(np.float64) for a in (clean, noisy, prediction)]
        error = p-x
        energy, ssd = float(np.sum(x*x)), float(np.sum(error*error))
        if energy <= 1e-12:
            raise ValueError('Clean energy bằng 0; không âm thầm bỏ mẫu.')
        snr_in = 10*np.log10(energy/max(float(np.sum((y-x)**2)), 1e-12))
        snr_out = 10*np.log10(energy/max(ssd, 1e-12))
        rows.append({**row, 'metric_region': region, 'ssd': ssd,
                     'rmse': float(np.sqrt(np.mean(error*error))),
                     'mad': float(np.max(np.abs(error))), 'mae': float(np.mean(np.abs(error))),
                     'prd_e_pct': float(100*np.sqrt(ssd/energy)),
                     'cosine': float(np.sum(x*p)/max(np.linalg.norm(x)*np.linalg.norm(p), 1e-12)),
                     'snr_in_db': float(snr_in), 'snr_out_db': float(snr_out),
                     'delta_snr_db': float(snr_out-snr_in), 'latency_ms': float(latency_ms[i])})
    return pd.DataFrame(rows)


def device_receipt(device):
    return {'device': str(device), 'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
            'torch': str(torch.__version__), 'cuda': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version(), 'numpy': np.__version__,
            'scipy': scipy.__version__, 'wfdb': wfdb.__version__, 'python': platform.python_version()}


def sync_device(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def evaluate_chunks(variant, model, clean, noisy, manifest, data_receipt, checkpoint_receipt,
                    config, output_dir, device, deadline):
    run_name = config.get('run_name', variant)
    output_dir = Path(output_dir)/run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    contract = {'variant': variant, 'data': data_receipt, 'checkpoint': checkpoint_receipt,
                'evaluation': config, 'runtime': device_receipt(device)}
    contract_hash = object_sha(contract)
    info_path = output_dir/'run_contract.json'
    if info_path.is_file():
        if object_sha(json.loads(info_path.read_text(encoding='utf-8'))) != contract_hash:
            raise ValueError(f'{variant}: run contract đã đổi (data/model/config/device). Đổi RUN_TAG, không trộn kết quả.')
    else:
        atomic_json(info_path, contract)
    batch_size, chunk_size = config['batch_size'], config['chunk_size']
    if batch_size < 1 or chunk_size < batch_size or chunk_size % batch_size:
        raise ValueError('CHUNK_SIZE phải là bội dương của BATCH_SIZE.')
    count = (len(clean)+chunk_size-1)//chunk_size
    frames, warmed = [], False
    for chunk in range(count):
        start, end = chunk*chunk_size, min((chunk+1)*chunk_size, len(clean))
        path = output_dir/f'chunk_{chunk:05d}.npz'
        if path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                if saved['contract_hash'].item() != contract_hash:
                    raise ValueError('Chunk sai contract.')
                pred, latency, ids = saved['prediction'], saved['latency_ms'], saved['pair_id']
                if saved['prediction_sha256'].item() != array_sha(pred):
                    raise ValueError('Chunk prediction bị hỏng.')
                if not np.array_equal(ids, manifest.iloc[start:end].pair_id.to_numpy(dtype=str)):
                    raise ValueError('Sai thứ tự pair_id trong chunk.')
                if pred.shape != clean[start:end].shape or not np.isfinite(latency).all() or (latency <= 0).any():
                    raise ValueError('Chunk shape/latency không hợp lệ.')
        else:
            if time.perf_counter() >= deadline:
                break
            with torch.inference_mode():
                if not warmed:
                    dummy = torch.from_numpy(noisy[:min(batch_size, len(noisy)), None]).to(device)
                    for _ in range(config['warmup_batches']):
                        if config.get('sampler', 'DDIM') == 'DDPM':
                            model.denoising(dummy, use_ddim=False,
                                            num_shots=config['shots'])
                        else:
                            model.denoising(dummy, use_ddim=True, ddim_steps=config['steps'],
                                            ddim_eta=config['eta'], num_shots=config['shots'])
                    sync_device(device)
                    warmed = True
                outputs, durations = [], []
                for batch_start in range(start, end, batch_size):
                    batch_end = min(batch_start+batch_size, end)
                    batch = torch.from_numpy(noisy[batch_start:batch_end, None]).to(device)
                    # Each Ui and resumed session gets the SAME Gaussian for this batch.
                    seed = config['seed']+batch_start
                    torch.manual_seed(seed)
                    if device.type == 'cuda':
                        torch.cuda.manual_seed_all(seed)
                    sync_device(device)
                    tick = time.perf_counter()
                    if config.get('sampler', 'DDIM') == 'DDPM':
                        result = model.denoising(batch, use_ddim=False,
                                                 num_shots=config['shots'])
                    else:
                        result = model.denoising(batch, use_ddim=True, ddim_steps=config['steps'],
                                                 ddim_eta=config['eta'], num_shots=config['shots'])
                    sync_device(device)
                    elapsed_ms = (time.perf_counter()-tick)*1000
                    if result.shape != batch.shape or not torch.isfinite(result).all():
                        raise ValueError(f'{variant}: prediction lỗi tại {batch_start}.')
                    outputs.append(result[:, 0].cpu().numpy())
                    durations.extend([elapsed_ms/len(batch)]*len(batch))
                pred = np.concatenate(outputs).astype(np.float32)
                latency = np.asarray(durations, dtype=np.float64)
            temporary = path.with_suffix('.tmp.npz')
            np.savez_compressed(temporary, prediction=pred, latency_ms=latency,
                                pair_id=manifest.iloc[start:end].pair_id.to_numpy(dtype=str),
                                contract_hash=contract_hash, prediction_sha256=array_sha(pred))
            temporary.replace(path)
            print(f'{variant}: {end}/{len(clean)} cặp (đã lưu)', flush=True)
        frame = compute_metrics(clean[start:end], noisy[start:end], pred,
                                manifest.iloc[start:end], latency, config['metric_region'])
        frame['variant'] = variant
        frames.append(frame)
    complete = len(frames) == count
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    frame.to_csv(output_dir/('metrics_per_sample.csv' if complete else 'metrics_PARTIAL.csv'), index=False)
    atomic_json(output_dir/'status.json', {'variant': variant, 'complete': complete,
                 'completed_pairs': len(frame), 'expected_pairs': len(clean), 'contract_hash': contract_hash})
    return frame, complete


def summarize_results(results, complete, data_receipt, config, output_dir):
    metrics = ['rmse', 'prd_e_pct', 'delta_snr_db', 'latency_ms', 'ssd', 'mad', 'cosine', 'snr_out_db']
    rows, group_rows = [], []
    for variant in ('U0', 'U1', 'U2', 'U3', 'U4'):
        if not complete.get(variant, False):
            continue
        frame = results[variant]
        row = {'variant': variant, 'N': len(frame), 'metric_region': config['metric_region']}
        for key in metrics:
            row[key+'_mean'] = float(frame[key].mean())
            row[key+'_std'] = float(frame[key].std(ddof=1))
        rows.append(row)
        for group, part in frame.groupby('noise_group', sort=False):
            item = {'variant': variant, 'noise_group': group, 'N': len(part)}
            for key in metrics:
                item[key+'_mean'], item[key+'_std'] = float(part[key].mean()), float(part[key].std(ddof=1))
            group_rows.append(item)
    summary, groups = pd.DataFrame(rows), pd.DataFrame(group_rows)
    output_dir = Path(output_dir)
    official = len(rows) == 5 and data_receipt['scope'] == 'FULL_TEST'
    stem = 'summary_u0_u4' if official else 'summary_u0_u4_PARTIAL_OR_SMOKE'
    summary.to_csv(output_dir/f'{stem}.csv', index=False)
    groups.to_csv(output_dir/f'{stem}_by_noise.csv', index=False)
    if official:
        reference_ids = results['U0'].pair_id.to_numpy()
        for variant in ('U1', 'U2', 'U3', 'U4'):
            if not np.array_equal(reference_ids, results[variant].pair_id.to_numpy()):
                raise ValueError('Không cùng pair_id/thứ tự; không xuất Bảng VI.')
        tex = []
        for row in summary.to_dict('records'):
            values = [row['variant']]+[
                f"${row[key+'_mean']:.4f} \\pm {row[key+'_std']:.4f}$"
                for key in ('rmse', 'prd_e_pct', 'delta_snr_db')]+[f"{row['latency_ms_mean']:.3f}"]
            tex.append(' & '.join(values)+r'\\')
        (output_dir/'table06_rows.tex').write_text('\n'.join(tex)+'\n', encoding='utf-8')
    if complete.get('U4') and data_receipt['scope'] == 'FULL_TEST':
        order = ('BW', 'EM', 'MA', 'BW+EM', 'BW+MA', 'EM+MA', 'BW+EM+MA')
        u4_groups = groups.loc[groups.variant == 'U4'].set_index('noise_group')
        if set(u4_groups.index) != set(order) or u4_groups.index.duplicated().any():
            raise ValueError('U4 group metrics must contain exactly the seven MIX7 groups.')
        u4_groups = u4_groups.loc[list(order)].reset_index()
        u4_groups.to_csv(output_dir/'table07_u4_by_noise.csv', index=False)
        tex = []
        for row in u4_groups.to_dict('records'):
            values = [row['noise_group'], str(int(row['N']))]
            values += [f"{row[key+'_mean']:.4f}" for key in
                       ('rmse', 'prd_e_pct', 'delta_snr_db')]
            tex.append(' & '.join(values)+r'\\')
        (output_dir/'table07_rows.tex').write_text('\n'.join(tex)+'\n', encoding='utf-8')
    return summary, groups, official


def summarize_sampler_results(results, complete, data_receipt, specs, output_dir):
    """Create Table VIII rows only after every sampler covers the same full test."""
    output_dir = Path(output_dir)
    labels = [item['label'] for item in specs]
    if len(set(labels)) != len(labels):
        raise ValueError('Sampler labels must be unique.')
    rows = []
    for spec in specs:
        label = spec['label']
        if not complete.get(label, False):
            continue
        frame = results[label]
        row = {'sampler': spec['sampler'], 'steps': spec['steps'], 'shots': spec['shots'],
               'nfe': spec['nfe'], 'N': len(frame),
               'rmse_mean': float(frame['rmse'].mean()),
               'rmse_std': float(frame['rmse'].std(ddof=1)),
               'latency_ms_mean': float(frame['latency_ms'].mean()),
               'latency_ms_std': float(frame['latency_ms'].std(ddof=1)),
               'label': label}
        rows.append(row)
    summary = pd.DataFrame(rows)
    official = (len(rows) == len(specs) and data_receipt['scope'] == 'FULL_TEST'
                and all(complete.get(label, False) for label in labels))
    if official:
        reference_ids = results[labels[0]].pair_id.to_numpy()
        for label in labels[1:]:
            if not np.array_equal(reference_ids, results[label].pair_id.to_numpy()):
                raise ValueError('Sampler runs do not share the same test pair IDs/order.')
        tex = []
        for row in rows:
            sampler = 'DDPM' if row['sampler'] == 'DDPM' else r'DDIM, $\eta=0$'
            values = [sampler, str(row['steps']), str(row['shots']), str(row['nfe']),
                      f"${row['rmse_mean']:.4f} \\pm {row['rmse_std']:.4f}$",
                      f"${row['latency_ms_mean']:.3f} \\pm {row['latency_ms_std']:.3f}$"]
            tex.append(' & '.join(values)+r'\\')
        (output_dir/'table08_rows.tex').write_text('\n'.join(tex)+'\n', encoding='utf-8')
    stem = 'table08_sampler_summary' if official else 'table08_sampler_summary_PARTIAL'
    summary.to_csv(output_dir/f'{stem}.csv', index=False)
    return summary, official
