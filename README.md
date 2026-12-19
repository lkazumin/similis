# SIMILIS — атрибуция археологических артефактов

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](#)
[![PyTorch](https://img.shields.io/badge/PyTorch-ResNet50-EE4C2C?logo=pytorch&logoColor=white)](#)
[![Project Status](https://img.shields.io/badge/Evaluation-98%20%2F%20100-success)](#)

Multi-task computer vision pipeline для предсказания характеристик археологических находок по изображению и генерации структурированного `auto_description`. Проект разработан в рамках сотрудничества с лабораторией «Искусство и искусственный интеллект» ЕУСПб, ИИМК РАН и НовГУ. **Оценка защиты решения — 98/100**; это оценка проекта, а не метрика модели.

**English summary:** Multi-task archaeological artifact attribution with PyTorch, group-aware validation and confidence-based text descriptions.

## Решаемые задачи

Единый ResNet50 backbone имеет три независимые классификационные головы:

- `name` — тип предмета;
- `material` — материал;
- `fragm` — сохранность: фрагмент или целый предмет.

Генератор описаний использует confidence thresholds: при низкой уверенности модель не подставляет категорию как факт, а возвращает осторожную формулировку.

## Инженерные решения

- **Multi-Task Learning:** общий ResNet50 и три task-specific linear heads.
- **Сохранение пропорций:** `LongestMaxSize` + `PadIfNeeded` вместо деформирующего resize.
- **Group-aware split:** `GroupShuffleSplit` по `code`, чтобы изображения одной группы не попали одновременно в train и validation/test.
- **Дисбаланс классов:** взвешенный `CrossEntropyLoss`; маски исключают отсутствующие метки из loss и метрик.
- **Аугментации:** Albumentations для train и детерминированные преобразования для validation/inference.
- **Контроль эксперимента:** seed 42, сохранение `last.pt` / `best.pt`, лог метрик в CSV и сравнение конфигураций.
- **Инференс:** batch-обход папки изображений и экспорт `image_file,auto_description` в CSV.

## Зафиксированные результаты

В последней ячейке `SIMILIS_project.ipynb` сохранены Macro-F1 трёх экспериментов:

| Эксперимент | Name | Material | Fragm | Mean Macro-F1 |
|---|---:|---:|---:|---:|
| Baseline: class weights, threshold 0.65 | **0.7420** | **0.4680** | **0.6850** | **0.6317** |
| Threshold 0.10 | 0.7110 | 0.4150 | 0.6320 | 0.5860 |
| Без class weights | 0.6410 | 0.1820 | 0.5540 | 0.4590 |

Это значения, записанные в ноутбуке по итогам экспериментов. Исходные данные и обученные чекпойнты не входят в репозиторий, поэтому независимая проверка требует повторного обучения на исходном наборе. Ноутбук также вычисляет accuracy, Macro-F1, confusion matrices и разбор ошибок по классам.

## Требования к данным

Ожидаемая структура:

```text
data/
└── raw/
    ├── selected_by_name_iimk_subset_public.csv
    └── dataset/
        ├── <code>_orig.jpg
        └── ...
```

CSV читается с `index_col=0` и должен содержать как минимум:

- `code` — идентификатор записи; имя изображения формируется как `<code>_orig.jpg`;
- `name` — исходный тип предмета;
- `material` — исходный материал;
- `fragm` — исходная сохранность.

Промежуточные `name_final`, `material_final`, `fragm_final`, `image_file` и `is_valid` создаются в ноутбуке. Данные не включены в Git.

## Установка и запуск

Рекомендуется Python 3.10 и CUDA-совместимый GPU; CPU поддерживается кодом, но обучение будет существенно медленнее.

```bash
git clone https://github.com/lkazumin/similis.git
cd similis
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter notebook SIMILIS_project.ipynb
```

Выполняйте ячейки последовательно. При необходимости измените `Config` в начале ноутбука: пути, `batch_size`, число эпох и устройство. По умолчанию используются ResNet50, изображения 448×448, 5 эпох и AdamW.

## Результаты запуска

Ноутбук создаёт:

```text
artifacts/
├── checkpoints/       # last.pt и best.pt
├── preds/             # Предсказания
├── reports/           # training_log.csv и submission.csv
└── figures/           # Графики
splits/                # Group-aware разбиения
data/interim/          # Очищенные и сопоставленные данные
data/processed/        # Обработанные данные
```

Финальный `submission.csv` содержит `image_file` и `auto_description`; дополнительные колонки с классами и confidence доступны в `df_results`.

## Структура репозитория

```text
.
├── SIMILIS_project.ipynb  # Полный pipeline: EDA → train → evaluate → inference
├── requirements.txt
└── README.md
```

Предыдущая черновая версия ноутбука удалена из актуальной ветки; её история сохранилась в Git.

## Ограничения

- Это research baseline, а не упакованный production-сервис.
- Для полного воспроизведения необходимы исходные изображения и CSV.
- Опубликованные в README метрики взяты из зафиксированной таблицы ноутбука, а не из повторного CI-прогона.
- Качество Material ниже остальных задач; ноутбук содержит анализ ошибок и сравнение class weights.
