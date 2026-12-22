import csv
import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from common import read, dump, parse
from train import CONFIGS

ROOT = 'https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/6bd8165e1b533c07225363bdc9271e70e660ed25/homeworks/hw03_lora_tools/'
R = Path('runs')
FILES = 'README.md train.py predict.py common.py run.py requirements.txt'.split()


def fetch():
    R.mkdir(exist_ok=True)
    Path('data').mkdir(exist_ok=True)
    for name,n in [('train',5000),('dev',300),('test_inputs',500),('score',0)]:
        path = Path('data/'+name+'.jsonl' if n else 'score.py')
        if not path.exists():
            with urllib.request.urlopen(ROOT+str(path), timeout=120) as response:
                path.write_bytes(response.read())
        if n:
            rows = read(path)
            assert len(rows)==len({r['id'] for r in rows})==n


def run(*args):
    subprocess.run([sys.executable,*args], check=True)


def evaluate(name):
    from score import score
    folder = R/name
    base = name in ('zero','three')
    if not base and not (folder/'hw03.json').exists():
        run('train.py', name.split('_')[0], *(['--full'] if '_' in name else []))
    path = R/(name+'.jsonl')
    if not path.exists():
        run('predict.py','--adapter','none' if base else folder,'--input','data/dev.jsonl',
            '--output',path,*(['--few'] if name=='three' else []))
    result = score(read(path),read('data/dev.jsonl'))
    info = dict(trainable_params=0,train_minutes=0,peak_memory_gb='') if base else json.loads((folder/'hw03.json').read_text())
    print(name, result['accuracy'], flush=True)
    return dict(name=name,**info,dev_accuracy=result['accuracy'],result=result)


def errors(name, result):
    refs = {r['id']:r for r in read('data/dev.jsonl')}
    preds = {r['id']:r['calls'] for r in read(R/(name+'.jsonl'))}
    bad = [d for d in result['details'] if not d['correct']]
    chosen = {d['reason']:d for d in bad}
    items = list(chosen.values())
    items.extend(d for d in bad if d not in items)
    lines = []
    for d in items[:5]:
        k = d['id']
        r,g = refs[k],preds[k]
        a = r['answers']
        if g is None:
            hint = 'Проверить синтаксис JSON и завершение генерации.'
        elif not a:
            hint = 'Следовало вернуть []. Проверить, соответствует ли описание выбранной функции запросу.'
        elif not g:
            hint = 'Модель пропустила доступную функцию '+a[0]['name']+'.'
        elif sorted(x['name'] for x in a)!=sorted(x['name'] for x in g):
            from collections import Counter
            counts = lambda xs: Counter(x['name'] for x in xs)
            hint = f'Пропущены {dict(counts(a)-counts(g))}, лишние {dict(counts(g)-counts(a))}.'
        else:
            def fields(xs):
                return {(x['name'],key) for x in xs for key in x['arguments']}
            def values(xs,f,key):
                return sorted(dump(x['arguments'][key]) for x in xs if x['name']==f and key in x['arguments'])
            hint = 'Сверить значения и типы полей '+', '.join(
                f+'.'+key for f,key in sorted(fields(a)|fields(g)) if values(a,f,key)!=values(g,f,key))
            if hint.endswith(' '):
                hint = 'Проверить распределение аргументов между вызовами.'
        lines.append(f"### {k} — {d['reason']}\n\n{r['query'][:240]}\n\nЭталон `{dump(a)}`\n\nОтвет `{dump(g)}`\n\n{hint}")
    return '\n\n'.join(lines)


def report(rows, best):
    keys = 'name trainable_params train_minutes peak_memory_gb dev_accuracy'.split()
    with open('experiments.csv','w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows.values())
    b = rows[best]
    rank, layers, quant = CONFIGS[best.split('_')[0]]
    lines = ['# Вызов инструментов с Qwen3.5-0.8B',
             f"Итоговый вариант **{best}**, ранг {rank}, alpha {2*rank}, "+
             ('все линейные слои' if layers else 'attention и DeltaNet')+
             (', NF4' if quant else ', без квантизации')+
             f". GPU {b['gpu']}. В обучении {b['samples']} примеров, {b['steps']} групп обновления.",
             'Системная инструкция задаёт JSON-массив name/arguments и [] при отсутствии функции. '
             'Затем идут описания инструментов и запрос. Thinking отключён. В three показаны три примера из train '
             'с одним, двумя и нулём вызовов. Генерация жадная, до 256 токенов.',
             'В каждом пятом примере удалены все целевые функции, при пустом списке добавлена посторонняя из train. '
             'Так модель видит отказы. Примеры длиннее 1024 токенов исключены. Loss только на ответе и EOS. '
             'AdamW, LR 0.0002, линейный спад, dropout 0.05, эффективный батч 8, AMP FP16. '
             'Время охватывает цикл обучения, память — пик выделенной CUDA-памяти в ГБ. Для базовых моделей обучение отсутствует.',
             '## Dev', '|Вариант|Параметры|Мин|ГБ|Exact|Имена|С функцией|Без функции|\n|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in rows.items():
        s = r['result']
        lines[-1] += f"\n|{name}|{r['trainable_params']}|{r['train_minutes']}|{r['peak_memory_gb']}|{s['accuracy']:.2%}|{s['name_accuracy']:.2%}|{s['by_group']['с инструментом'][0]:.2%}|{s['by_group']['без инструмента'][0]:.2%}|"
    for a,c,label in [('zero','three','Три примера'),('att8','all8','Расширение набора матриц'),
                      ('all8','all16','Ранг 8 → 16 при alpha/r = 2'),('all16','nf16','Квантизация NF4')]:
        diff = rows[c]['dev_accuracy']-rows[a]['dev_accuracy']
        lines.append(f'{label} ({a} → {c}) — изменение точности на {100*diff:+.2f} п. п.')
    lines += ['Четыре адаптера сравнивались на одинаковых 640 примерах. Лучший обучен заново на расширенной выборке. '
              'Итог выбран по максимальной точности dev среди адаптеров. Один запуск на вариант не позволяет оценить разброс по seed.',
              '## Ошибки на dev', errors(best,b['result']),
              '## Помощь ИИ','ChatGPT (Codex) подготовил код, схему экспериментов и автоматическую сборку отчёта.']
    Path('report.md').write_text('\n\n'.join(lines))


def main():
    fetch()
    rows = {k:evaluate(k) for k in ['zero','three',*CONFIGS]}
    winner = max(CONFIGS,key=lambda k: rows[k]['dev_accuracy'])
    full = winner+'_full'
    rows[full] = evaluate(full)
    best = max([winner,full],key=lambda k:rows[k]['dev_accuracy'])
    report(rows,best)
    shutil.make_archive('adapter','zip',R/best)
    test = 'data/test_inputs.jsonl'
    outputs = ['test_answers_base.jsonl','test_answers.jsonl']
    for adapter,path in zip(['none',R/best],outputs):
        run('predict.py','--adapter',adapter,'--input',test,'--output',path)
        out = read(path)
        assert [x['id'] for x in out]==[x['id'] for x in read(test)]
        valid = sum(parse(dump(x['calls'])) is not None for x in out)
        print(path,valid,'/ 500',flush=True)
        if valid < 475:
            print('ВНИМАНИЕ: менее 95% корректных ответов')
    with zipfile.ZipFile('submission.zip','w',zipfile.ZIP_DEFLATED) as z:
        for path in FILES+outputs+['experiments.csv','report.md']:
            z.write(path)
        z.writestr('selected.txt',best+'\n')


if __name__ == '__main__':
    main()
