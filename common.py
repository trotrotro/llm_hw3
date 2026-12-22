import json
import random
from pathlib import Path

MODEL = "Qwen/Qwen3.5-0.8B"
SYSTEM = ('Return only a JSON array of calls in the form '
          '[{"name":"function_name","arguments":{"parameter":value}}]. '
          'Use only listed tools and parameter names. Respect JSON types. '
          'Include all requested calls. If no suitable tool exists return [].')


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def dump(x):
    return json.dumps(x, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def parse(s):
    try:
        calls = json.loads(s)
        dump(calls)
        if isinstance(calls, list) and all(
            isinstance(c, dict) and isinstance(c.get('name'), str)
            and isinstance(c.get('arguments'), dict) for c in calls
        ):
            return calls
    except (ValueError, RecursionError):
        pass
    return None


def prompt(tok, row, shots=()):
    messages = [dict(role='system', content=SYSTEM)]
    for item in [*shots, row]:
        messages.append(dict(role='user', content='Tools: '+dump(item['tools'])+
                             '\nRequest: '+item['query']))
        if item is not row:
            messages.append(dict(role='assistant', content=dump(item['answers'])))
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def augment(rows, n):
    rng = random.Random(42)
    rows = rng.sample(rows, len(rows))
    pool = [t for row in rows for t in row['tools']]
    out = []
    for i, row in enumerate(rows[:n]):
        tools = row['tools'].copy()
        if i % 5 == 0:
            names = {a['name'] for a in row['answers']}
            tools = [t for t in tools if t['name'] not in names]
            if not tools:
                tools = [rng.choice([t for t in pool if t['name'] not in names])]
            row = dict(row, answers=[])
        rng.shuffle(tools)
        out.append(dict(row, tools=tools))
    return out


def load(quant=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError('Выберите GPU T4 в Colab')
    kw = {}
    if quant:
        kw['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, device_map={'': 0}, dtype=torch.float32, **kw)
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return model, tok
