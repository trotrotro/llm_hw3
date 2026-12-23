# HW03 · Qwen3.5-0.8B

Толченицына Елизавета, М05-512д

Адаптер — [скачать](https://github.com/trotrotro/llm_hw3/releases/download/v1.0/adapter.zip)

## Итоговая модель

Выбран `all8_full` (LoRA, r=8, alpha=16). Точность полного совпадения на dev составила 81%. Для повторения только финального обучения на Tesla T4 выполните в чистой копии проекта

```bash
python -m pip install -r requirements.txt
python -c "from run import fetch; fetch()"
python train.py all8 --full
python predict.py --adapter runs/all8_full --input data/test_inputs.jsonl --output reproduced.jsonl
```

Для проверки готового адаптера достаточно первых двух команд и команд из раздела «Предсказания».

## Воспроизведение всех экспериментов

Запускайте в отдельной копии проекта. Скрипт перезапишет таблицу, тестовые ответы и отчёт, заменив ручной разбор ошибок автоматически созданным текстом.

В чистой среде Colab с T4 выполните из корня проекта

```bash
python -m pip install -r requirements.txt
python run.py
```

Скрипт скачивает данные и score.py из [репозитория курса](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw03_lora_tools). Источник данных — Salesforce/xlam-function-calling-60k, CC BY 4.0. Для обучения используется только train с перемешиванием инструментов и имитацией отсутствия функции.

Повторный запуск использует готовые адаптеры и dev-ответы из runs. Для нового эксперимента используйте чистую папку. Первичная компиляция ядер занимает дополнительное время. Для отдельных запусков сначала выполните загрузку материалов и затем нужную команду обучения.

```bash
python -c "from run import fetch; fetch()"
python train.py att8
python train.py all8
python train.py all16
python train.py nf16
```

att8 охватывает проекции внимания и DeltaNet. all8 и all16 охватывают все линейные слои. nf16 использует QLoRA с NF4. Число в имени означает ранг. Для расширенной выборки добавьте --full. В selected.txt записано имя выбранной папки. Например, all16_full воспроизводится командой `python train.py all16 --full`.

## Предсказания

Распакуйте архив релиза в adapter с сохранением hw03.json. Этот файл определяет режим NF4. GPU обязателен.

```bash
python -m zipfile -e adapter.zip adapter
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter adapter --input data/test_inputs.jsonl --output test_answers.jsonl
python predict.py --adapter adapter --input data/dev.jsonl --output dev_answers.jsonl
python score.py --pred dev_answers.jsonl --ref data/dev.jsonl --errors errors.jsonl
python predict.py --adapter none --few --input data/dev.jsonl --output three.jsonl
```

Для Hub передайте идентификатор вместо adapter и разместите hw03.json рядом с adapter_config.json. Данные, runs и веса базовой модели не публикуются.

Работа выполнена с использованием Codex (модель GPT-6.3 Astra)
