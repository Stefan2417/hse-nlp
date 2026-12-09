from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

from .evaluate import evaluate, extract_answer


MODEL_NAME = 'Qwen/Qwen3-0.6B-Base'
IGNORE_LABEL = -100


def tokenize_sft(data, tokenizer):
    def tokenize(row):
        prompt = tokenizer.encode(row['question'], add_special_tokens=False)
        answer = tokenizer.encode(row['answer'], add_special_tokens=False) + [tokenizer.eos_token_id]
        return {
            'input_ids': prompt + answer,
            'labels': [IGNORE_LABEL] * len(prompt) + answer
        }

    return data.map(tokenize, remove_columns=data.column_names)


def train_sft(dataset, llm, stop, model_name=MODEL_NAME, output_dir='runs/sft'):
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16)
    model.config.use_cache = False
    lora = LoraConfig(
        task_type='CAUSAL_LM',
        r=8,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
    )
    model = get_peft_model(model, lora)
    train = dataset['sft_train']
    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=1,
        learning_rate=2e-4,
        lr_scheduler_type='cosine',
        warmup_ratio=0.03,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        fp16=True,
        logging_steps=25,
        logging_first_step=True,
        save_steps=200,
        save_total_limit=1,
        save_only_model=True,
        report_to='wandb'
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenize_sft(train, tokenizer),
        data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=IGNORE_LABEL)
    )

    dev = dataset['dev']
    train = train.shuffle(seed=42).select(range(min(64, len(train))))
    dev = dev.shuffle(seed=42).select(range(min(64, len(dev))))
    train = train.map(lambda row: {'answer': extract_answer(row['answer'])})

    class EvalCallback(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            path = str(Path(args.output_dir).resolve() / f'checkpoint-{state.global_step}')
            train_scores = evaluate(llm, train, stop=stop, lora_path=path, sample=False)
            dev_scores = evaluate(llm, dev, stop=stop, lora_path=path, sample=False)
            logs = {}
            for key in ['accuracy', 'format_ok', 'repetitive']:
                logs[key] = train_scores[key]
                logs['eval_' + key] = dev_scores[key]
            trainer.log(logs)

    trainer.add_callback(EvalCallback())
    trainer.train()
    adapter = str((Path(output_dir) / 'adapter').resolve())
    trainer.save_model(adapter)
    trainer.save_state()
    return adapter
