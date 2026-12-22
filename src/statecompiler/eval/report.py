"""Merge measured prediction runs and write comparison tables and findings."""

from collections import defaultdict
import csv
import json
from pathlib import Path
from statecompiler.data.schema import write_json
from .metrics import summarize


def merge_predictions(paths):
    import pyarrow.parquet as pq
    files = sorted({file.resolve() for path in paths for file in (path.rglob('predictions.parquet') if path.is_dir() else [path])})
    if not files:
        raise ValueError('No prediction parquet files were found')
    rows, seen = [], set()
    for file in files:
        table = pq.read_table(file)
        if (table.schema.metadata or {}).get(b'run_status') != b'complete':
            raise ValueError(f'Prediction run is incomplete: {file}')
        for row in table.to_pylist():
            key = (row['dataset'], row['method'], row['history_id'], row['question_id'])
            if key in seen:
                raise ValueError(f'Duplicate prediction across input runs: {key}')
            seen.add(key)
            rows.append(row)
    return rows, files


def comparison_summary(rows, repeats=2000):
    summary = summarize(rows, repeats=repeats)
    groups = defaultdict(list)
    for row in rows:
        if row['status'] == 'ok':
            groups[(row['dataset'], row['method'])].append(row)
    for item in summary:
        group = groups[(item['dataset'], item['method'])]
        if item['question_type'] != 'all':
            group = [row for row in group if row['question_type'] == item['question_type']]
        meta = [json.loads(row['metadata_json']) for row in group]
        memory = []
        batches = {}
        for row, metadata in zip(group, meta):
            if metadata.get('artifact_tensor_bytes') is not None:
                memory.append(metadata['artifact_tensor_bytes'])
            else:
                # Infer element width from the global K/V geometry in the row:
                # baseline runs record their actual inference dtype explicitly.
                width = metadata.get('reader_element_bytes')
                memory.append(row['estimated_global_kv_bytes'] * 2 / width if width else None)
            batches[(row['history_id'], metadata.get('batch_id', row['question_id']))] = row['decision_seconds']
        valid_memory = [value for value in memory if value is not None]
        item.update(reader_memory_fp16_bytes_mean=sum(valid_memory) / len(valid_memory) if valid_memory else None,
                    reader_memory_fp16_bytes_max=max(valid_memory) if valid_memory else None,
                    retrieval_index_bytes_mean=sum(row['retrieval_index_bytes'] for row in group) / len(group),
                    mean_batch_decision_seconds=sum(batches.values()) / len(batches),
                    devices=sorted({metadata.get('reader_device', 'unknown') for metadata in meta}),
                    reader_revisions=sorted({metadata.get('reader_revision', 'unknown') for metadata in meta}))
    return summary


def findings(summary, rows):
    overall = [item for item in summary if item['question_type'] == 'all']
    cohorts = defaultdict(set)
    for row in rows:
        metadata = json.loads(row['metadata_json'])
        cohorts[(row['dataset'], row['method'])].add((row['history_id'], row['question_id'], metadata.get('choice_fingerprint')))
    result = []
    for dataset in sorted({item['dataset'] for item in overall}):
        items = [item for item in overall if item['dataset'] == dataset]
        if len({tuple(item['reader_revisions']) for item in items}) != 1:
            result.append(f'{dataset} reader revisions differ across methods. Matched-reader comparisons remain pending.')
            continue
        same = len({frozenset(cohorts[(dataset, item['method'])]) for item in items}) == 1
        if not same:
            result.append(f'{dataset} methods cover different question or Choice sets. Cross-method rankings are pending matched cohorts.')
            continue
        best = max(items, key=lambda item: item['accuracy'])
        result.append(f"On {dataset}, {best['method']} has the highest observed accuracy at {best['accuracy']:.4f}. This is a point-estimate ranking.")
        full = next((item for item in items if item['method'] == 'B1_full'), None)
        compiled = [item for item in items if item['method'].startswith('Z_p')]
        if full and compiled and full['reader_memory_fp16_bytes_mean'] is not None:
            small = min(compiled, key=lambda item: item['reader_memory_fp16_bytes_mean'])
            ratio = full['reader_memory_fp16_bytes_mean'] / small['reader_memory_fp16_bytes_mean']
            gap = small['accuracy'] - full['accuracy']
            result.append(f"On {dataset}, B1_full has {ratio:.2f} times the FP16 reader-memory footprint of {small['method']}. The compiled method's accuracy difference against B1_full is {gap:+.4f}.")
        calibrated = min(items, key=lambda item: item['ece'])
        result.append(f"On {dataset}, {calibrated['method']} has the lowest observed 15-bin ECE at {calibrated['ece']:.4f}.")
    return result[:5]


def write_report(rows, output_dir: Path, repeats=2000):
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = comparison_summary(rows, repeats)
    observations = findings(summary, rows)
    write_json(output_dir / 'main_results.json', {'bootstrap_unit': 'history', 'bootstrap_repeats': repeats,
               'results': summary, 'findings': observations,
               'findings_status': 'complete' if len(observations) == 5 else 'fewer_than_five_supported_findings'})
    columns = ['dataset', 'method', 'question_type', 'questions', 'histories', 'accuracy', 'ece', 'brier',
               'reader_memory_fp16_bytes_mean', 'reader_memory_fp16_bytes_max', 'retrieval_index_bytes_mean',
               'mean_batch_decision_seconds', 'devices', 'reader_revisions', 'ci95']
    with (output_dir / 'main_results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for item in summary:
            writer.writerow({key: json.dumps(item[key]) if isinstance(item[key], (dict, list)) else item[key] for key in columns})
    lines = ['# Measured StateCompiler results', '', '| Dataset | Method | Type | Accuracy with 95% CI | ECE with 95% CI | Brier with 95% CI | Reader memory FP16 MiB |',
             '| --- | --- | --- | --- | --- | --- | --- |']
    for item in summary:
        low, high = item['ci95']['accuracy']
        ece_low, ece_high = item['ci95']['ece']
        brier_low, brier_high = item['ci95']['brier']
        memory = item['reader_memory_fp16_bytes_mean']
        memory_text = f'{memory / 2**20:.3f}' if memory is not None else 'unavailable'
        lines.append(f"| {item['dataset']} | {item['method']} | {item['question_type']} | {item['accuracy']:.4f} ({low:.4f} to {high:.4f}) | {item['ece']:.4f} ({ece_low:.4f} to {ece_high:.4f}) | {item['brier']:.4f} ({brier_low:.4f} to {brier_high:.4f}) | {memory_text} |")
    lines += ['', 'Findings from the available measured runs', ''] + [f'- {item}' for item in observations]
    lines += ['', 'Memory columns are in the CSV and JSON. Baseline global K/V values are FP16-equivalent estimates. Memory artifacts count their BF16 tensor payload. Retrieval storage is reported separately. Timing is mean batch decision latency, with device identities recorded.']
    (output_dir / 'main_results.md').write_text('\n'.join(lines) + '\n')
    return summary, observations
