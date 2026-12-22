import argparse
from pathlib import Path
from common import load, read, dump, parse, prompt


def main(adapter, source, output, few=False):
    import torch
    from peft import PeftModel
    quant = False
    if adapter != 'none':
        from transformers.utils import cached_file
        import json
        meta = cached_file(adapter, 'hw03.json', _raise_exceptions_for_missing_entries=False)
        quant = bool(meta and json.loads(Path(meta).read_text())['quant'])
    model, tok = load(quant)
    if adapter != 'none':
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    shots = []
    if few:
        shots = augment_examples()
    rows = read(source)
    texts = [prompt(tok, r, shots) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))
    answers = [None]*len(rows)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        for start in range(0, len(order), 4):
            ids = order[start:start+4]
            batch = tok([texts[i] for i in ids], padding=True, return_tensors='pt',
                        add_special_tokens=False, return_token_type_ids=False).to('cuda')
            generated = model.generate(**batch, do_sample=False, num_beams=1,
                                       max_new_tokens=256, pad_token_id=tok.pad_token_id)
            for i, seq in zip(ids, generated[:, batch.input_ids.shape[1]:]):
                answers[i] = dict(id=rows[i]['id'], calls=parse(tok.decode(seq, skip_special_tokens=True)))
            if start % 40 == 0:
                print(start, '/', len(order), flush=True)
    Path(output).write_text(''.join(dump(x)+'\n' for x in answers))


def augment_examples():
    from common import augment
    rows = augment(read('data/train.jsonl'), 5000)
    return [min((r for r in rows if len(r['answers']) == n), key=lambda r: len(dump(r)))
            for n in (1, 2, 0)]


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('adapter', 'input', 'output'):
        p.add_argument('--'+key, required=True)
    p.add_argument('--few', action='store_true')
    a = p.parse_args()
    main(a.adapter, a.input, a.output, a.few)
