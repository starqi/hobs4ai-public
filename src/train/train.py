from typing import Any
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.data.data_collator import DataCollatorForLanguageModeling
from transformers.training_args import TrainingArguments
from datasets import Dataset
import torch
from ..util.utils import get_device_name
import argparse
import re
from peft import LoraConfig, PeftModel, get_peft_model
from transformers.trainer import Trainer

def main():
    parser = argparse.ArgumentParser()
    # For this script, too many training args to put here as args, just edit the script,
    # Assuming CUDA defaults, too big to train locally
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--train_file', type=str, default='data/hfukt2.txt')
    parser.add_argument('--lora', action='store_true')
    parser.add_argument('--small_model', action='store_true')
    parser.add_argument('--double_newline_split', action='store_true')
    parser.add_argument('--random_seed', type=int, default=42)
    # TODO FIXME (Minor) This keeps reloading then immediately stopping? It said epoch 1.0 but checkpoint was not at 1.0...  
    # LM head warning is probably unrelated...
    parser.add_argument('--resume_trainer_state', action='store_true') # Independent from whether we load from checkpoint (weights)
    args = parser.parse_args()
    SMALL_MODEL = 'HuggingFaceTB/SmolLM2-135M'
    BIG_MODEL = 'HuggingFaceTB/SmolLM2-1.7B'
    BASE_MODEL = SMALL_MODEL if args.small_model else BIG_MODEL
    if not args.checkpoint:
        args.checkpoint = BASE_MODEL
    isBaseModel = args.checkpoint == BASE_MODEL

    device_name = get_device_name()
    batch_size = 1 # No opportunity to do more than 1 in recent config -> runs out of memory
    device = torch.device(device_name)
    print(f'Using device: {device}, batch size: {batch_size}')

    print(f'Loading training data from: {args.train_file}')
    # 1 line = 1 sequence, preprocessing is responsible for max len
    with open(args.train_file, 'r') as f:
        your_text_data = f.read()
        split_char = '\n' if not args.double_newline_split else '(?<=\n)\n'
        lines = [line for line in re.split(split_char, your_text_data) if line.strip()]

    print('DEBUG SPLIT', lines[0:3])

    print(f'Loading model and tokenizer from checkpoint: {args.checkpoint}')
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, cache_dir='./cache')
    all_special_tokens = set(tokenizer.all_special_tokens)
    tokenizer.pad_token = tokenizer.eos_token

    # Add special tokens only when training starting on base model
    if isBaseModel:
        special_tokens = set()
        special_token_pattern = re.compile(r'^<\|([^|]+)\|>')
        for line in lines:
            match = special_token_pattern.match(line)
            if match:
                speaker_token = f'<|{match.group(1)}|>'
                special_tokens.add(speaker_token)
        special_tokens = list(special_tokens)

        new_tokens = [x for x in special_tokens if not x in all_special_tokens]
        print('New tokens', new_tokens)
        special_tokens_dict = {'additional_special_tokens': new_tokens}
        tokenizer.add_special_tokens(special_tokens_dict)

    print('eos_token_id:', tokenizer.eos_token_id)
    print('Special tokens: ', tokenizer.all_special_tokens)
    print('model_max_length:', tokenizer.model_max_length)

    if isBaseModel:
        model = AutoModelForCausalLM.from_pretrained(args.checkpoint, cache_dir='./cache')
        model.resize_token_embeddings(len(tokenizer))
        if args.lora:
            print('Using base + LoRA')
            lora_config = LoraConfig(
                r=32,
                lora_alpha=128,
                # target_modules is autodiscovered
                #lora_dropout=0.05,
                bias='none',
                task_type='CAUSAL_LM',
            )
            model = get_peft_model(model, lora_config)
        else:
            print('Using full base')
            # Enable training of all parameters
            for param in model.parameters():
                param.requires_grad = True
    else:
        if args.lora:
            print('Continuing LoRA')
            model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, cache_dir='./cache')
            model.resize_token_embeddings(len(tokenizer))
            model = PeftModel.from_pretrained(model, args.checkpoint)
            for name, param in model.named_parameters():
                if 'lora' in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False
        else:
            print('Continuing full base')
            model = AutoModelForCausalLM.from_pretrained(args.checkpoint, cache_dir='./cache')
    model = model.to(device)  # pyright: ignore[reportArgumentType]
    model.train()
    # Sanity check: At this point, model is from pretrained, but special tokens are handled, 
    # and if LoRA, then model is wrapped in LoRA. But checkpoint is not loaded yet.
    print(model)
    print('Memory footprint:', model.get_memory_footprint()/1e6, 'MB')  # pyright: ignore[reportCallIssue]
    print('Trainable parameters:')
    def print_trainable_parameters(model: Any):
        trainable = 0
        total = 0
        for n, p in model.named_parameters():
            total += p.numel()
            if p.requires_grad:
                trainable += p.numel()
        print(f'Trainable params: {trainable} | Total params: {total} | Trainable%: {100 * trainable / total:.2f}')
    print_trainable_parameters(model)

    # Reminder: PyArrow, column-oriented, 1 text column, many entries
    dataset = Dataset.from_dict({'text': lines})

    print("DEBUG: First 3 items before shuffle:")
    for i in range(min(3, len(dataset))):
        print(f"  [{i}]: {dataset[i]['text'][:200]}")
    
    dataset = dataset.shuffle(seed=args.random_seed)

    print("DEBUG: First 3 items after shuffle:")
    for i in range(min(3, len(dataset))):
        print(f"  [{i}]: {dataset[i]['text'][:200]}")
    
    # Note from debugger: For 300 lines, this function will be called ONCE, with 300 rows
    # This is `batched` and `batch_size` params
    def tokenize_function(examples: Any) -> Any:
        # Tutorial said we don't need padding here
        return tokenizer(examples['text'], truncation=True, padding=False, max_length=tokenizer.model_max_length)
    tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=['text'])

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # NOTE Just ignore any warnings if checkpoint config (e.g. save_steps) does not match hard coded config here.
    # Also ignore, lm_head errors? No idea. Stopping immediately might just be because you finished training, like steps > epoch.
    training_args = TrainingArguments(
        output_dir='test-trainer',
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        num_train_epochs=1,
        logging_steps=1,
        save_steps=120,
        save_total_limit=2,
        fp16=True, # Not working on MPS, 'not a GPU', manually set it, not handling automatically
        learning_rate=5e-4,
        #max_grad_norm=1.0,
        #warmup_steps=200,
        #weight_decay=0.01,
    )

    # Warn if any line is too long for tokenization
    for idx, line in enumerate(lines):
        tokenized = tokenizer.encode(line)
        if len(tokenized) > tokenizer.model_max_length:
            print(f'WARNING: Line {idx+1} exceeds max tokenization length ({tokenizer.model_max_length} tokens): {len(tokenized)} tokens. Snippet: {line[:80]}...')

    trainer = Trainer(
        model,
        training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
        compute_metrics=None,
        #callbacks=
    )
    trainer.train(resume_from_checkpoint=args.resume_trainer_state)

if __name__ == '__main__':
    main()
