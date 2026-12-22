import argparse
import random
import time
from pathlib import Path
from common import load, augment, read, prompt, dump

CONFIGS = {'att8': (8, False, False), 'all8': (8, True, False),
           'all16': (16, True, False), 'nf16': (16, True, True)}
ATT = ['q_proj','k_proj','v_proj','o_proj','in_proj_qkv','in_proj_z',
       'in_proj_a','in_proj_b','out_proj']


def train(name, full):
    import torch
    from transformers import set_seed, get_linear_schedule_with_warmup
    from peft import get_peft_model, LoraConfig, prepare_model_for_kbit_training
    set_seed(42)
    rank, all_layers, quant = CONFIGS[name]
    model, tok = load(quant)
    model.config.use_cache = False
    if quant:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = get_peft_model(model, LoraConfig(
        task_type='CAUSAL_LM', r=rank, lora_alpha=2*rank, lora_dropout=0.05,
        target_modules='all-linear' if all_layers else ATT))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    assert all('lora_' in k for k,p in model.named_parameters() if p.requires_grad)
    samples = []
    for row in augment(read('data/train.jsonl'), 5000):
        x = tok.encode(prompt(tok, row), add_special_tokens=False)
        y = tok.encode(dump(row['answers']), add_special_tokens=False)+[tok.eos_token_id]
        if len(x)+len(y) <= 1024:
            samples.append((x+y, [-100]*len(x)+y))
        if not full and len(samples) == 640:
            break
    samples.sort(key=lambda t:len(t[0]))
    batches = [samples[i:i+2] for i in range(0,len(samples),2)]
    random.Random(42).shuffle(batches)
    opt = torch.optim.AdamW(params, lr=2e-4)
    steps = (len(batches)+3)//4
    scheduler = get_linear_schedule_with_warmup(opt, max(1,steps//20), steps)
    scaler = torch.amp.GradScaler('cuda')
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.monotonic()
    for i in range(0,len(batches),4):
        group = batches[i:i+4]
        opt.zero_grad(set_to_none=True)
        for batch in group:
            size = max(len(x) for x,y in batch)
            def pad(col, val):
                return torch.tensor([b[col]+[val]*(size-len(b[col])) for b in batch], device='cuda')
            mask = torch.tensor([[1]*len(x)+[0]*(size-len(x)) for x,y in batch], device='cuda')
            with torch.autocast('cuda', dtype=torch.float16):
                loss = model(input_ids=pad(0,tok.pad_token_id), attention_mask=mask,
                             labels=pad(1,-100), use_cache=False).loss
            scaler.scale(loss/len(group)).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params,1.)
        previous = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= previous:
            scheduler.step()
        if i%80 == 0:
            print(i//4, steps, loss.item(), flush=True)
    torch.cuda.synchronize()
    info = dict(quant=quant, trainable_params=sum(p.numel() for p in params),
                train_minutes=round((time.monotonic()-start)/60,2),
                peak_memory_gb=round(torch.cuda.max_memory_allocated()/1e9,3),
                gpu=torch.cuda.get_device_name(), samples=len(samples), steps=steps)
    folder = Path('runs')/(name+('_full' if full else ''))
    model.save_pretrained(folder)
    (folder/'hw03.json').write_text(dump(info))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('name', choices=CONFIGS)
    p.add_argument('--full', action='store_true')
    a = p.parse_args()
    train(a.name, a.full)
