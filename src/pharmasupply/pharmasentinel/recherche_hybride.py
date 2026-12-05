"""Fusion RRF des classements existants, sans recalcul de l'index d'embeddings."""

import numpy as np


def rechercher_hybride(index, question, k=5, constante=60):
    if type(constante) is not int or constante < 1:
        raise ValueError("La constante RRF doit être un entier positif")
    if k is not None and (type(k) is not int or k < 1):
        raise ValueError("k doit être un entier positif")
    scores = np.zeros(len(index.passages), dtype=np.float64)
    positions = {pid: i for i, pid in enumerate(index.passages.passage_id)}
    for method in ["bm25", "dense"]:
        ranking = index.rechercher(question, method, k=None)
        ids = [positions[pid] for pid in ranking.passage_id]
        scores[ids] += 1. / (constante + ranking.rang.to_numpy())
    order = np.argsort(-scores, kind="stable")
    if k is not None:
        order = order[:k]
    results = index.passages.iloc[order].copy()
    results["rang"] = np.arange(1, len(results) + 1)
    results["score"] = scores[order]
    results["methode"] = "hybride"
    return results.reset_index(drop=True)
