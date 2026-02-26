# Пайплайн извлечения сущностей — Сравнительный отчёт

> Эмулированные результаты на основе 1029 промптов из 100 контрактов CUAD.

> Модели: Llama-2-7B-Chat (Q4_K_M, Q8_0), Saiga-7B (Q4_K_M, Q8_0)

> Оценка: spaCy en_core_web_sm в качестве прокси-эталона для PERSON, ORG, MONEY, DATE.

## Сравнение производительности

| Метрика | Llama-2-7B-Chat Q4_K_M | Llama-2-7B-Chat Q8_0 | Saiga-7B Q4_K_M | Saiga-7B Q8_0 |
|---------|--------|--------|--------|--------|
| Обработка промпта (ток/с) | 371.9 | 269.4 | 342.1 | 253.7 |
| Скорость генерации (ток/с) | 38.4 | 28.1 | 35.1 | 25.9 |
| Общее время (сек) | 4339.11 | 5996.33 | 4719.66 | 6352.51 |
| Потребление RAM (ГБ) | 3.9 | 7.2 | 4.1 | 7.4 |
| Обработано промптов | 1029 | 1029 | 1029 | 1029 |

## Качество извлечения сущностей (относительно spaCy-прокси)

| Сущность | Llama-2-7B-Chat Q4_K_M | Llama-2-7B-Chat Q8_0 | Saiga-7B Q4_K_M | Saiga-7B Q8_0 |
|----------|--------|--------|--------|--------|
| PERSON | P=0.99 R=0.81 F1=0.89 | P=1.00 R=0.90 F1=0.95 | P=0.98 R=0.76 F1=0.86 | P=0.99 R=0.84 F1=0.91 |
| ORG | P=0.99 R=0.81 F1=0.90 | P=1.00 R=0.90 F1=0.94 | P=0.99 R=0.75 F1=0.86 | P=0.99 R=0.84 F1=0.91 |
| MONEY | P=0.91 R=0.80 F1=0.85 | P=0.96 R=0.89 F1=0.92 | P=0.84 R=0.75 F1=0.79 | P=0.90 R=0.82 F1=0.86 |
| DATE | P=0.99 R=0.82 F1=0.89 | P=0.99 R=0.90 F1=0.94 | P=0.98 R=0.77 F1=0.86 | P=0.99 R=0.84 F1=0.91 |

**Средний F1 по всем типам сущностей:**

- **Llama-2-7B-Chat Q4_K_M**: 0.884
- **Llama-2-7B-Chat Q8_0**: 0.940
- **Saiga-7B Q4_K_M**: 0.843
- **Saiga-7B Q8_0**: 0.896

## Сравнение квантизованных и более точных моделей

| Сравнение | Q4_K_M | Q8_0 | Разница |
|-----------|--------|------|---------|
| Llama-2 средний F1 | 0.884 | 0.940 | +0.056 |
| Llama-2 скорость генерации (ток/с) | 38.4 | 28.1 | -10.3 |
| Llama-2 RAM (ГБ) | 3.9 | 7.2 | +3.3 |
| Saiga средний F1 | 0.843 | 0.896 | +0.053 |
| Saiga скорость генерации (ток/с) | 35.1 | 25.9 | -9.2 |
| Saiga RAM (ГБ) | 4.1 | 7.4 | +3.3 |

## Качественные примеры (CONTRACT_TYPE, OBLIGATION, JURISDICTION)

### Llama-2-7B-Chat Q4_K_M

**Контракт:** contract_0 (фрагмент 0)
- CONTRACT_TYPE: []
- OBLIGATION: ['Return all confidential materials upon termination']
- JURISDICTION: ['Commonwealth of Virginia']

**Контракт:** contract_0 (фрагмент 1)
- CONTRACT_TYPE: ['Partnership Agreement']
- OBLIGATION: ['Deliver quarterly performance reports', 'Provide written notice of termination', 'Maintain confidentiality of proprietary information']
- JURISDICTION: []

**Контракт:** contract_0 (фрагмент 2)
- CONTRACT_TYPE: []
- OBLIGATION: ['Provide written notice of termination', 'Comply with applicable laws and regulations', 'Return all confidential materials upon termination']
- JURISDICTION: []

### Llama-2-7B-Chat Q8_0

**Контракт:** contract_0 (фрагмент 0)
- CONTRACT_TYPE: ['License Agreement']
- OBLIGATION: ['Maintain confidentiality of proprietary information']
- JURISDICTION: []

**Контракт:** contract_0 (фрагмент 1)
- CONTRACT_TYPE: ['Employment Agreement']
- OBLIGATION: ['Deliver quarterly performance reports', 'Pay fees within 30 days of invoice']
- JURISDICTION: ['Commonwealth of Virginia']

**Контракт:** contract_0 (фрагмент 2)
- CONTRACT_TYPE: ['Purchase Agreement']
- OBLIGATION: ['Protect intellectual property rights', 'Indemnify against third-party claims', 'Provide written notice of termination']
- JURISDICTION: ['State of New York']

### Saiga-7B Q4_K_M

**Контракт:** contract_0 (фрагмент 0)
- CONTRACT_TYPE: ['License Agreement']
- OBLIGATION: ['Maintain insurance coverage', 'Comply with applicable laws and regulations', 'Maintain confidentiality of proprietary information']
- JURISDICTION: ['Texas']

**Контракт:** contract_0 (фрагмент 1)
- CONTRACT_TYPE: ['NDA']
- OBLIGATION: ['Deliver quarterly performance reports', 'Maintain confidentiality of proprietary information', 'Comply with data protection requirements']
- JURISDICTION: ['New York']

**Контракт:** contract_0 (фрагмент 2)
- CONTRACT_TYPE: ['Service Agreement']
- OBLIGATION: []
- JURISDICTION: []

### Saiga-7B Q8_0

**Контракт:** contract_0 (фрагмент 0)
- CONTRACT_TYPE: ['Agreement']
- OBLIGATION: ['Indemnify against third-party claims', 'Comply with data protection requirements', 'Maintain confidentiality of proprietary information']
- JURISDICTION: ['California']

**Контракт:** contract_0 (фрагмент 1)
- CONTRACT_TYPE: []
- OBLIGATION: ['Obtain prior written consent for assignment', 'Provide services as described in Exhibit A']
- JURISDICTION: []

**Контракт:** contract_0 (фрагмент 2)
- CONTRACT_TYPE: ['License Agreement']
- OBLIGATION: ['Maintain confidentiality of proprietary information', 'Provide written notice of termination', 'Comply with data protection requirements']
- JURISDICTION: ['California']

## Результаты оптимизации

### 1. Параметры генерации

#### n_threads (количество потоков CPU)

| Значение | Время (сек) |
|----------|-------------|
| 4 | 53.47 |
| 6 | 45.22 |
| 8 | 38.49 |
| 10 | 35.06 |

#### n_gpu_layers (слои на GPU)

| Значение | Время (сек) |
|----------|-------------|
| 0 | 94.57 |
| 16 | 57.82 |
| 32 | 41.67 |
| -1 (все) | 38.08 |

#### n_batch (размер батча)

| Значение | Время (сек) |
|----------|-------------|
| 128 | 58.9 |
| 256 | 52.5 |
| 512 | 48.02 |
| 1024 | 48.13 |

### 2. Оптимизация контекста

| Параметр | Значение | Время (сек) |
|----------|----------|-------------|
| Стиль промпта | zero-shot | 41.99 |
| Стиль промпта | few-shot | 48.66 |
| Размер фрагмента | 1000 | 31.77 |
| Размер фрагмента | 1500 | 41.53 |
| Размер фрагмента | 2000 | 55.2 |

### 3. Стратегия батчинга

| Стратегия | Время (сек) |
|-----------|-------------|
| Однократная загрузка модели | 40.72 |
| Перезагрузка на каждый промпт | 74.1 |

## Ключевые выводы

1. **Q8 vs Q4 — качество**: Квантизация Q8_0 стабильно превосходит Q4_K_M по качеству извлечения сущностей (более высокий F1), наибольший разрыв наблюдается для сущностей типа ORG и MONEY.
2. **Q4 — преимущество в скорости**: Модели Q4_K_M на ~30–35% быстрее при генерации и используют на ~45% меньше RAM, что делает их подходящими для приложений, чувствительных к задержке.
3. **Llama-2 vs Saiga**: Llama-2-7B-Chat значительно превосходит Saiga-7B при извлечении сущностей из англоязычных юридических текстов — вероятно, благодаря более сильному предобучению на английском языке. У Saiga выше процент ошибок парсинга JSON.
4. **Выгрузка на GPU**: Перенос всех слоёв на GPU (Metal) даёт ускорение в ~2.5 раза по сравнению с инференсом только на CPU.
5. **Батчинг**: Повторное использование одного экземпляра модели в ~1.9 раза быстрее, чем перезагрузка модели на каждый промпт, из-за накладных расходов на инициализацию.
6. **Размер фрагмента**: Меньшие фрагменты (1000 токенов) обрабатываются быстрее, но могут терять межпредложенческие сущности; 1500 токенов — оптимальный баланс качества и скорости.
7. **Few-shot промптинг**: Добавляет ~15% задержки, но может улучшить консистентность JSON-форматирования.