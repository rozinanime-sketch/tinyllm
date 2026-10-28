#!/usr/bin/env python3
"""Сравнение своего tl-boost с LightGBM, XGBoost и CatBoost на данных ранжировщика и
классификатора «есть ли ответ» (tl-rag train-rerank / train-gate --dump data/bench-boost).

Разовый замер, не часть проекта: библиотеки стоят в отдельном окружении data/bench-venv.
Настройки одинаковые: 300 деревьев, глубина 5, шаг 0.1. Метрики считает один код для всех.

    data/bench-venv/bin/python scripts/bench_boost.py
"""
import time

import numpy as np

D = 'data/bench-boost'


def load(name, with_score=False):
    a = np.loadtxt(f'{D}/{name}.csv', delimiter=',', dtype=np.float64)
    group, y = a[:, 0].astype(int), a[:, 1]
    x = a[:, 2:-1] if with_score else a[:, 2:]
    score = a[:, -1] if with_score else None
    return group, y, x, score


def group_sizes(group):
    _, counts = np.unique(group, return_counts=True)  # группы идут подряд
    return counts


def rank_metrics(group, y, s):
    """Доля вопросов, где кусок с ответом (метка 2) — первый и в первых трёх; NDCG@3."""
    top1 = top3 = ndcg = 0.0
    starts = np.r_[0, np.cumsum(group_sizes(group))]
    n = len(starts) - 1
    for a, b in zip(starts[:-1], starts[1:]):
        order = np.argsort(-s[a:b], kind='stable')
        yy = y[a:b][order]
        top1 += yy[0] >= 2
        top3 += (yy[:3] >= 2).any()
        gains = (2 ** yy[:3] - 1) / np.log2(np.arange(2, 2 + len(yy[:3])))
        ideal = np.sort(y[a:b])[::-1][:3]
        ig = ((2 ** ideal - 1) / np.log2(np.arange(2, 2 + len(ideal)))).sum()
        ndcg += gains.sum() / ig if ig > 0 else 0
    return 100 * top1 / n, 100 * top3 / n, ndcg / n


def auc(y, s):
    order = np.argsort(s)
    r = np.empty(len(s))
    r[order] = np.arange(1, len(s) + 1)
    pos = y > 0.5
    n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def clf_metrics(y, logit):
    p = 1 / (1 + np.exp(-logit))
    acc = ((p >= 0.5) == (y > 0.5)).mean()
    eps = 1e-7
    ll = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
    return 100 * acc, auc(y, logit), ll


T, DEPTH, LR = 300, 5, 0.1

# --- ранжировщик ---
gtr, ytr, xtr, _ = load('rerank-train')
gte, yte, xte, s_tl = load('rerank-test', True)
print(f'reranker: {len(group_sizes(gtr))} train questions, {len(group_sizes(gte))} held out, {xtr.shape[1]} features')
rows = [('tl-boost (own)', s_tl, None)]

import lightgbm as lgb
LGB = {'learning_rate': LR, 'max_depth': DEPTH, 'num_leaves': 2 ** DEPTH, 'verbose': -1}
t0 = time.time()
m = lgb.train({**LGB, 'objective': 'lambdarank'}, lgb.Dataset(xtr, ytr, group=group_sizes(gtr)), num_boost_round=T)
rows.append(('LightGBM', m.predict(xte), time.time() - t0))

import xgboost as xgb
XGB = {'eta': LR, 'max_depth': DEPTH, 'tree_method': 'hist'}
t0 = time.time()
dtr = xgb.DMatrix(xtr, ytr)
dtr.set_group(group_sizes(gtr))
m = xgb.train({**XGB, 'objective': 'rank:ndcg'}, dtr, num_boost_round=T)
rows.append(('XGBoost', m.predict(xgb.DMatrix(xte)), time.time() - t0))

from catboost import CatBoostRanker, Pool
t0 = time.time()
m = CatBoostRanker(loss_function='YetiRank', iterations=T, learning_rate=LR, depth=DEPTH, verbose=False)
m.fit(Pool(xtr, ytr, group_id=gtr))
rows.append(('CatBoost (YetiRank)', m.predict(xte), time.time() - t0))

base = rank_metrics(gte, yte, -xte[:, 2])  # признак 2 — место в выдаче BM25
print(f'  {"":<22} {"top-1":>7} {"top-3":>7} {"NDCG@3":>8} {"train, s":>9}')
print(f'  {"BM25 alone":<22} {base[0]:>6.1f}% {base[1]:>6.1f}% {base[2]:>8.4f} {"":>9}')
for name, s, t in rows:
    a, b, c = rank_metrics(gte, yte, s)
    print(f'  {name:<22} {a:>6.1f}% {b:>6.1f}% {c:>8.4f} {("%.1f" % t) if t else "(Rust)":>9}')

# --- классификатор ---
_, ytr, xtr, _ = load('gate-train')
_, yte, xte, s_tl = load('gate-test', True)
print(f'\nanswer gate: {len(ytr)} train, {len(yte)} held out, {xtr.shape[1]} features')
rows = [('tl-boost (own)', s_tl, None)]
t0 = time.time()
m = lgb.train({**LGB, 'objective': 'binary'}, lgb.Dataset(xtr, ytr), num_boost_round=T)
rows.append(('LightGBM', m.predict(xte, raw_score=True), time.time() - t0))
t0 = time.time()
m = xgb.train({**XGB, 'objective': 'binary:logistic'}, xgb.DMatrix(xtr, ytr), num_boost_round=T)
rows.append(('XGBoost', m.predict(xgb.DMatrix(xte), output_margin=True), time.time() - t0))
from catboost import CatBoostClassifier
t0 = time.time()
m = CatBoostClassifier(iterations=T, learning_rate=LR, depth=DEPTH, verbose=False)
m.fit(xtr, ytr)
rows.append(('CatBoost', m.predict(xte, prediction_type='RawFormulaVal'), time.time() - t0))
print(f'  {"":<22} {"accuracy":>9} {"AUC":>7} {"logloss":>8} {"train, s":>9}')
for name, s, t in rows:
    a, b, c = clf_metrics(yte, s)
    print(f'  {name:<22} {a:>8.1f}% {b:>7.4f} {c:>8.4f} {("%.1f" % t) if t else "(Rust)":>9}')
