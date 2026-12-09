from collections import Counter
from itertools import count
from math import comb, isfinite, sqrt

import pandas as pd

from .vllm_utils import generate


adapter_ids = count(1)


def extract_answer(text):
    if r'\boxed{' not in text:
        return None
    text = text.rsplit(r'\boxed{', 1)[1]
    answer = ''
    depth = 1
    for char in text:
        if char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
        else:
            answer += char
        if depth == 0:
            break
    if depth:
        return None

    for mark in (r'\$', r'\%', '$', '%', ','):
        answer = answer.replace(mark, '')
    answer = ''.join(answer.split()).rstrip('.')
    value = pd.to_numeric(answer, errors='coerce')
    return float(value) if isfinite(value) else None


def is_correct(pred, gold):
    return pred is not None and abs(pred - float(gold)) <= 1e-4


def format_ok(text, finish_reason):
    if finish_reason != 'stop' or text.count(r'\boxed{') != 1:
        return False
    return extract_answer(text) is not None


def is_repetitive(text):
    words = text.split()
    counts = Counter()
    for i in range(len(words) - 9):
        phrase = tuple(words[i:i + 10])
        counts[phrase] += 1
        if counts[phrase] == 3:
            return True
    return False


def pass_at_k(n, c, k):
    return 1 - comb(n - c, k) / comb(n, k)


def evaluate(llm, data, prefix='', stop=None, lora_path=None, sample=True):
    prompts = [prefix + row['question'] for row in data]
    args = {'stop': stop, 'max_tokens': 512, 'seed': 42, 'lora_path': lora_path}
    if lora_path:
        args['lora_id'] = next(adapter_ids)

    outputs = generate(llm, prompts, temperature=0, **args)
    totals = Counter()
    for row, samples in zip(data, outputs):
        out = samples[0]
        text = out['text']
        reason = out['finish_reason']
        totals['accuracy'] += is_correct(extract_answer(text), row['answer'])
        totals['format_ok'] += format_ok(text, reason)
        totals['repetitive'] += is_repetitive(text)
        totals['truncated'] += reason == 'length'
        totals['mean_tokens'] += len(out['token_ids'])

    if sample:
        outputs = generate(llm, prompts, n=4, temperature=0.6, top_p=0.95, **args)
        for row, samples in zip(data, outputs):
            correct = sum(is_correct(extract_answer(out['text']), row['answer']) for out in samples)
            totals['pass@1'] += pass_at_k(4, correct, 1)

    metrics = {key: value / len(prompts) for key, value in totals.items()}
    acc = metrics['accuracy']
    error = 1.96 * sqrt(acc * (1 - acc) / len(prompts))
    metrics['ci_low'] = acc - error
    metrics['ci_high'] = acc + error
    return metrics


def pass_curve(llm, data, stop, lora_path=None):
    counts, greedy = [], []
    args = {'stop': stop, 'seed': 42, 'max_tokens': 512, 'lora_path': lora_path}
    if lora_path:
        args['lora_id'] = next(adapter_ids)
    for rows in data.iter(batch_size=32):
        prompts = rows['question']
        groups = generate(llm, prompts, temperature=0, **args)
        greedy.extend(group[0]['text'] for group in groups)
        groups = generate(llm, prompts, n=64, temperature=0.6, top_p=0.95, **args)
        for group, gold in zip(groups, rows['answer']):
            counts.append(sum(is_correct(extract_answer(s['text']), gold) for s in group))
    curve = {k: sum(pass_at_k(64, c, k) for c in counts) / len(counts) for k in [1, 2, 4, 8, 16, 32, 64]}
    return curve, greedy


def compare_answers(data, base, grpo):
    examples = {}
    for row, first, second in zip(data, base, grpo):
        base_ok = is_correct(extract_answer(first), row['answer'])
        grpo_ok = is_correct(extract_answer(second), row['answer'])
        if base_ok != grpo_ok:
            name = 'base correct' if base_ok else 'grpo correct'
            if name not in examples:
                examples[name] = {
                    'question': row['question'],
                    'gold': row['answer'],
                    'base': first,
                    'grpo': second
                }
        if len(examples) == 2:
            break
    return examples
