# Лабораторная работа № 4. Обезличивание медицинских текстов

В работе сравниваются регулярные выражения, SciBERT и RuBERT на задаче распознавания восьми классов сущностей в синтетических русскоязычных записях. Результат распознавания содержит тип сущности и символьные границы для последующего маскирования.

Исходный проект использован как пример применения SciBERT к обезличиванию. Его ревизия закреплена в Git-подмодуле. После клонирования репозитория получить исходники можно командой `git submodule update --init -- lab_4_v2/BERT-based-medical-text-de-identification` из корня. Загрузки MIMIC для воспроизведения экспериментов не требуется. [Исходный проект](https://github.com/abrarmajeedi/BERT-based-medical-text-de-identification)

## Воспроизведение

Из каталога `lab_4_v2` выполнить локальные проверки и сгенерировать данные:

```bash
python3 -m unittest discover -s tests -v
python3 src/corpus.py
```

В среде Google Colab с GPU разместить рядом каталоги `src`, `configs` и файл `requirements-course.txt`. Из этой папки в среде Colab выполнить:

```bash
python -m pip install -r requirements-course.txt
python -m src.train configs/scibert.json configs/rubert.json --out results
```

Скрипт сам создаёт корпус с фиксированным начальным значением, загружает указанные в конфигурациях ревизии моделей и сохраняет JSON с окружением, журналом эпох и итоговыми предсказаниями. Файлы весов лучшей эпохи нужны во время эксперимента и хранятся во временном каталоге.
Итоговые метрики пересчитываются командой `python3 -m src.score reports/runs`.

## Материалы

- [Паспорт данных](data/README.md)
- [Отчёт](reports/lab04-report.md)
- [Разбор ошибок](reports/errors.md)
- [Паспорт модели](reports/model-card.md)
- [Паспорт угроз](reports/threat-model.md)
