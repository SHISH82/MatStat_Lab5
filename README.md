# Лабораторная работа №5 — Корреляционный анализ и эллипсы рассеивания

## Задание

Сгенерировать двумерные выборки объёмом n = 20, 60, 100 из:
- двумерного нормального распределения N(0, 0, 1, 1, ρ), ρ ∈ {0; 0,5; 0,9};
- смеси 0,9 · N(0, 0, 1, 1, 0,9) + 0,1 · N(0, 0, 10, 10, −0,9).

Для каждой выборки:
1. Вычислить коэффициенты корреляции Пирсона, Спирмена и квадрантный методом Монте-Карло (1000 повторений): E(z), D(z), |E(z) − ρ|.
2. Построить диаграммы рассеяния и эллипсы равновероятности.

## Структура

```
Lab_5/
├── main.py                        — точка входа
├── config.py                      — SAMPLE_SIZES, RHO_VALUES, MONTE_CARLO_ITERATIONS
├── runner.py                      — MonteCarloCorrelationRunner, MonteCarloResult
├── requirements.txt
├── distributions/
│   ├── base.py                    — ABC BivariateDistribution
│   ├── bivariate_normal.py        — BivariateNormal
│   ├── mixture.py                 — BivariateNormalMixture
│   └── __init__.py                — build_distributions()
├── estimators/
│   ├── base.py                    — ABC CorrelationEstimator
│   ├── functions.py               — PearsonCorrelation, SpearmanCorrelation, QuadrantCorrelation
│   └── __init__.py                — build_estimators()
├── plotting/
│   ├── renderer.py                — ScatterEllipsePlotter
│   └── __init__.py
├── output/                        — JPEG-графики (не коммитить)
└── report/
    └── report_5.pdf
```

## Запуск

```bash
cd Lab_5
pip install -r requirements.txt
python3 main.py
```

Программа выводит таблицу оценок в терминал и сохраняет 4 JPEG-файла в `output/`.

## Оценщики

| Оценщик | Формула |
|---|---|
| Пирсон | r = K / (s_X · s_Y), K = (1/n)Σ(xᵢ−x̄)(yᵢ−ȳ) |
| Спирмен | формула Пирсона, применённая к рангам uᵢ, vᵢ |
| Квадрантный | r_Q = (n₁ + n₃ − n₂ − n₄) / n, центр = (med x, med y) |

## Теоретическая корреляция смеси

ρ_mix = cov(X,Y) / (σ_X · σ_Y)

cov = 0,9 · 0,9 · 1 · 1 + 0,1 · (−0,9) · 10 · 10 = −8,19  
σ²_X = σ²_Y = 0,9 · 1 + 0,1 · 100 = 10,9  
**ρ_mix ≈ −0,7514**

## Эллипс рассеивания

Строится через собственное разложение выборочной ковариационной матрицы.  
Масштаб полуосей: √(χ²₀.₉(2) · λᵢ), где χ²₀.₉(2) ≈ 4,605.
