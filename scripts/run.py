#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv
from tqdm import tqdm
from itercomp.data import load_examples
from itercomp.llm import Gemini
from itercomp.pipeline import run_example
from itercomp.retriever import BGERetriever


def main():
    load_dotenv()
    p = argparse.ArgumentParser(description='Evaluate IterCOMP and comparison methods')
    p.add_argument('--dataset', choices=['musique', 'hotpotqa', '2wiki', 'vimqa'], required=True)
    p.add_argument('--data', required=True, help='Dataset JSON, JSONL or Parquet path')
    p.add_argument('--method', choices=['itercomp', 'bridgecomp', 'raw', 'oracle', 'single'], default='itercomp')
    p.add_argument('--output', required=True, help='Output JSONL (one method/config per file)')
    p.add_argument('--reader-model', default=None, help='Reader model; overrides GEMINI_READER_MODEL')
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--sample', action='store_true', help='Shuffle using --seed before limiting')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--percentile', type=float, default=None)
    p.add_argument('--weight', type=float, default=0.6)
    p.add_argument('--max-iterations', type=int, default=5)
    p.add_argument('--bridge-alpha', type=float, default=1.0)
    p.add_argument('--gate-threshold', type=float, default=0.5)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error('--limit must be positive')
    if not 0 <= args.weight <= 1 or args.max_iterations < 1:
        p.error('--weight must be in [0, 1] and --max-iterations must be positive')
    percentile = args.percentile if args.percentile is not None else (85 if args.dataset == '2wiki' else 90)
    if not 0 <= percentile <= 100:
        p.error('--percentile must be in [0, 100]')
    if not math.isfinite(args.bridge_alpha) or args.bridge_alpha < 0 or not 0 <= args.gate_threshold <= 1:
        p.error('--bridge-alpha must be finite and nonnegative; --gate-threshold must be in [0, 1]')
    if args.method == 'bridgecomp' and sys.version_info < (3, 11):
        p.error('bridgecomp requires Python 3.11 or 3.12 for the Decisions API')
    key = os.getenv('GEMINI_API_KEY', '').strip()
    if not key:
        p.error('Set GEMINI_API_KEY in .env or the environment before running')
    data_path = Path(args.data)
    data_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()
    controller_model = (os.getenv('ITERCOMP_CONTROLLER_MODEL', 'gemma-4-26b-a4b-it')
                        if args.method == 'itercomp' else
                        os.getenv('BRIDGECOMP_CONTROLLER_MODEL', 'gemma-4-26b-a4b-it')
                        if args.method == 'bridgecomp' else
                        os.getenv('GEMINI_CONTROLLER_MODEL', 'gemini-3.5-flash-lite'))
    config = {'dataset': args.dataset, 'data_sha256': data_hash, 'method': args.method,
              'percentile': percentile, 'weight': args.weight, 'max_iterations': args.max_iterations,
              'controller_model': controller_model,
              'reader_model': args.reader_model or os.getenv('GEMINI_READER_MODEL', 'gemini-3.5-flash-lite'),
              'temperature': float(os.getenv('GEMINI_TEMPERATURE', '0')),
              'bge_model': os.getenv('BGE_MODEL', 'BAAI/bge-m3'),
              'bge_max_length': int(os.getenv('BGE_MAX_LENGTH', '512'))}
    if args.method == 'bridgecomp':
        config.update(bridge_alpha=args.bridge_alpha, gate_threshold=args.gate_threshold,
                      gate_model=os.getenv('GEMINI_GATE_MODEL', 'gemini-decision-2'))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if output.exists() and output.stat().st_size:
        if not args.resume:
            p.error('Output exists; use --resume or choose a new output path')
        with output.open(encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row['config'] != config:
                    p.error('Existing results use a different configuration or data file')
                done.add(row['id'])
    examples = load_examples(data_path, args.dataset, args.limit, args.seed, args.sample)
    llm = Gemini(key, config['controller_model'], config['reader_model'], config['temperature'],
                 int(os.getenv('GEMINI_MAX_RETRIES', '4')), config.get('gate_model', 'gemini-decision-2'))
    retriever = BGERetriever(config['bge_model'], os.getenv('BGE_DEVICE', 'cpu'),
                             int(os.getenv('BGE_BATCH_SIZE', '8')), config['bge_max_length'])
    with output.open('a', encoding='utf-8') as f:
        for example in tqdm(examples, desc=args.method):
            if example.id in done:
                continue
            result = run_example(example, args.method, llm, retriever, args.weight, percentile, args.max_iterations,
                                 args.bridge_alpha, args.gate_threshold)
            result['config'] = config
            f.write(json.dumps(result, ensure_ascii=False) + '\n')
            f.flush()
    print(f'Results: {output}')


if __name__ == '__main__':
    main()
