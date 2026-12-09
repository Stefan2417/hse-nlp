from pathlib import Path

import torch
import torch.nn.functional as F
import wandb
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from .evaluate import adapter_ids, extract_answer, format_ok, is_correct
from .vllm_utils import generate


def merge_sft(model_name, adapter, path):
    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16)
    model = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    model.save_pretrained(path)
    AutoTokenizer.from_pretrained(model_name).save_pretrained(path)
    return str(Path(path).resolve())


def token_logps(model, ids, mask):
    logits = model(ids, use_cache=False).logits[:, :-1]
    return -F.cross_entropy(logits[mask].float(), ids[:, 1:][mask], reduction='none')


def update_policy(model, optimizer, scaler, samples, beta, micro_batch):
    device = model.device
    samples.sort(key=lambda s: len(s['prompt_ids']) + len(s['token_ids']))
    total = sum(len(s['token_ids']) for s in samples)
    kl_sum = torch.zeros((), device=device)
    optimizer.zero_grad()
    for start in range(0, len(samples), micro_batch):
        batch = samples[start:start + micro_batch]
        ids, mask = [], []
        old, advantages = [], []
        for sample in batch:
            prompt = sample['prompt_ids']
            answer = sample['token_ids']
            ids.append(torch.tensor(prompt + answer))
            mask.append(torch.tensor([False] * (len(prompt) - 1) + [True] * len(answer)))
            old.extend(sample['logps'])
            advantages.extend([sample['advantage']] * len(answer))
        ids = pad_sequence(ids, batch_first=True).to(device)
        mask = pad_sequence(mask, batch_first=True).to(device)
        with torch.no_grad(), model.disable_adapter():
            ref = token_logps(model, ids, mask)
        logps = token_logps(model, ids, mask)
        old = torch.tensor(old, device=device)
        adv = torch.tensor(advantages, device=device)
        ratio = (logps - old).exp()
        clipped = ratio.clamp(0.8, 1.2)
        gain = torch.minimum(ratio * adv, clipped * adv)
        diff = ref - logps
        kl = diff.expm1() - diff
        loss = (beta * kl - gain).sum() / total
        scaler.scale(loss).backward()
        kl_sum += kl.detach().sum()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    return kl_sum.item() / total


def score_groups(groups, answers, normalize):
    samples = []
    scores = []
    correct = formatted = tokens = count = 0

    for group, gold in zip(groups, answers):
        rewards = []
        for sample in group:
            text = sample['text']
            right = is_correct(extract_answer(text), gold)
            ok = format_ok(text, sample['finish_reason'])
            rewards.append(float(right and ok))
            correct += right
            formatted += ok
            tokens += len(sample['token_ids'])
            count += 1

        score = sum(rewards) / len(group)
        scores.append(score)
        if score in (0, 1):
            continue

        std = (score * (1 - score)) ** 0.5 if normalize else 1
        for sample, reward in zip(group, rewards):
            sample['advantage'] = (reward - score) / std
            samples.append(sample)

    logs = {
        'reward': sum(scores) / len(groups),
        'all_correct': scores.count(1) / len(groups),
        'all_wrong': scores.count(0) / len(groups),
        'accuracy': correct / count,
        'format_ok': formatted / count,
        'mean_tokens': tokens / count
    }
    return samples, logs


def train_grpo(
    model_name,
    llm,
    data,
    stop,
    output_dir,
    rank=8,
    beta=0.01,
    normalize=True,
    micro_batch=2
):
    set_seed(42)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16)
    lora = LoraConfig(
        task_type='CAUSAL_LM',
        r=rank,
        lora_alpha=rank,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
    )
    model = get_peft_model(model, lora).cuda().train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5, weight_decay=0)
    scaler = torch.amp.GradScaler('cuda')
    adapter = str(Path(output_dir).resolve())
    model.save_pretrained(adapter)
    lora_id = next(adapter_ids)

    group_size = 8
    pending = []
    seen = 0
    data = data.shuffle(seed=42)
    for step, rows in enumerate(data.iter(batch_size=32), 1):
        groups = generate(
            llm,
            rows['question'],
            n=group_size,
            temperature=1.0,
            max_tokens=512,
            stop=stop,
            seed=42 + step,
            lora_path=adapter,
            lora_id=lora_id,
            return_logprobs=True
        )
        samples, logs = score_groups(groups, rows['answer'], normalize)
        pending.extend(samples)
        seen += len(groups)
        logs['prompts'] = seen
        if len(pending) >= 8 * group_size:
            logs['kl'] = update_policy(model, optimizer, scaler, pending, beta, micro_batch)
            pending.clear()
            model.save_pretrained(adapter)
            lora_id = next(adapter_ids)
        if wandb.run is not None:
            wandb.log(logs, step=step)
        if step == 1 or step % 10 == 0 or seen == len(data):
            print(step, logs, flush=True)
    return adapter
