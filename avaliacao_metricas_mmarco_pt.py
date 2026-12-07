#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experimento reproduzivel: metricas de ranking no mMARCO portugues (dev/small).

O script:
1) carrega qrels e consultas de mmarco/pt/dev/small/v1.1 via ir_datasets;
2) seleciona uma amostra de consultas;
3) monta um universo experimental reduzido: documentos relevantes dessas consultas
   + uma amostra de documentos negativos do corpus;
4) executa um baseline BM25 nessa amostra;
5) calcula Precision@10, Recall@100, RR@10, AP e nDCG@10.

IMPORTANTE:
- O corpus completo mMARCO-PT tem aproximadamente 8,84 milhoes de passagens.
- Para tornar o experimento executavel em maquina comum, a busca ocorre em um
  subconjunto de candidatos, NAO no corpus completo.
- Os qrels do mMARCO-PT sao binarios (relevancia 1). Portanto, nDCG e calculado
  com relevancia binaria, nao com graus 0..4.
- Os numeros desta amostra servem para demonstrar e validar a implementacao;
  nao devem ser reportados como resultado oficial do benchmark.
"""

from __future__ import annotations

import argparse
import math
import random
import re
import statistics
from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, Sequence

# --------------------------- METRICAS --------------------------------------

def _is_relevant(doc_id: str, qrels_for_query: Mapping[str, int],
                 relevance_threshold: int = 1) -> bool:
    return qrels_for_query.get(doc_id, 0) >= relevance_threshold


def precision_at_k(ranking: Sequence[str], qrels_for_query: Mapping[str, int],
                   k: int, relevance_threshold: int = 1) -> float:
    """Fracao dos K primeiros resultados que sao relevantes."""
    if k <= 0:
        raise ValueError("k deve ser > 0")
    top_k = list(ranking[:k])
    if not top_k:
        return 0.0
    # Denominador K: a rotina de busca abaixo sempre devolve K resultados,
    # quando existem candidatos suficientes.
    return sum(_is_relevant(d, qrels_for_query, relevance_threshold)
               for d in top_k) / k


def recall_at_k(ranking: Sequence[str], qrels_for_query: Mapping[str, int],
                k: int, relevance_threshold: int = 1) -> float:
    """Fracao de todos os documentos julgados relevantes recuperada no top K."""
    if k <= 0:
        raise ValueError("k deve ser > 0")
    relevant = {d for d, rel in qrels_for_query.items()
                if rel >= relevance_threshold}
    if not relevant:
        return 0.0
    return sum(d in relevant for d in ranking[:k]) / len(relevant)


def reciprocal_rank(ranking: Sequence[str],
                    qrels_for_query: Mapping[str, int],
                    relevance_threshold: int = 1,
                    k: int | None = None) -> float:
    """RR = 1/posicao do primeiro documento relevante; zero se nao houver."""
    results = ranking if k is None else ranking[:k]
    if k is not None and k <= 0:
        raise ValueError("k deve ser > 0")
    for rank, doc_id in enumerate(results, start=1):
        if _is_relevant(doc_id, qrels_for_query, relevance_threshold):
            return 1.0 / rank
    return 0.0


def average_precision(ranking: Sequence[str],
                      qrels_for_query: Mapping[str, int],
                      relevance_threshold: int = 1) -> float:
    """
    AP = media da Precision@i nos ranks em que aparece um relevante,
    dividida pelo total de relevantes existentes nos qrels.
    Relevantes nao recuperados contribuem implicitamente com zero.
    """
    relevant = {d for d, rel in qrels_for_query.items()
                if rel >= relevance_threshold}
    if not relevant:
        return 0.0
    hits = 0
    precision_sum = 0.0
    seen = set()
    for rank, doc_id in enumerate(ranking, start=1):
        if doc_id in seen:
            continue
        seen.add(doc_id)
        if doc_id in relevant:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / len(relevant)


def dcg_at_k(ranking: Sequence[str], qrels_for_query: Mapping[str, int],
             k: int) -> float:
    """DCG@K = soma((2^relevancia - 1) / log2(rank + 1))."""
    if k <= 0:
        raise ValueError("k deve ser > 0")
    score = 0.0
    for rank, doc_id in enumerate(ranking[:k], start=1):
        rel = qrels_for_query.get(doc_id, 0)
        score += (2 ** rel - 1) / math.log2(rank + 1)
    return score


def ndcg_at_k(ranking: Sequence[str], qrels_for_query: Mapping[str, int],
              k: int) -> float:
    """nDCG@K = DCG@K / IDCG@K, onde IDCG ordena relevancias decrescentes."""
    if k <= 0:
        raise ValueError("k deve ser > 0")
    dcg = dcg_at_k(ranking, qrels_for_query, k)
    ideal_rels = sorted(qrels_for_query.values(), reverse=True)[:k]
    idcg = sum((2 ** rel - 1) / math.log2(rank + 1)
               for rank, rel in enumerate(ideal_rels, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_run(run: Mapping[str, Sequence[str]],
                 qrels: Mapping[str, Mapping[str, int]],
                 p_k: int = 10, r_k: int = 100,
                 rr_k: int = 10, ndcg_k: int = 10) -> Dict[str, float]:
    """Calcula media macro das metricas por consulta."""
    query_ids = [qid for qid, rels in qrels.items()
                 if any(v >= 1 for v in rels.values())]
    if not query_ids:
        raise ValueError("Nao ha consultas com documentos relevantes.")
    per_query = {
        "Precision@%d" % p_k: [],
        "Recall@%d" % r_k: [],
        "RR@%d" % rr_k: [],
        "MAP (media de AP)": [],
        "nDCG@%d" % ndcg_k: [],
    }
    for qid in query_ids:
        ranking = run.get(qid, [])
        rels = qrels[qid]
        per_query["Precision@%d" % p_k].append(
            precision_at_k(ranking, rels, p_k))
        per_query["Recall@%d" % r_k].append(
            recall_at_k(ranking, rels, r_k))
        per_query["RR@%d" % rr_k].append(
            reciprocal_rank(ranking, rels, k=rr_k))
        per_query["MAP (media de AP)"].append(average_precision(ranking, rels))
        per_query["nDCG@%d" % ndcg_k].append(
            ndcg_at_k(ranking, rels, ndcg_k))
    return {name: statistics.mean(values)
            for name, values in per_query.items()}


# --------------------------- M-MARCO + BM25 -------------------------------

def tokenize(text: str) -> List[str]:
    """Tokenizacao simples, suficiente para baseline didatico."""
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def load_mmarco_sample(num_queries: int = 100, num_negative_docs: int = 3000,
                       scan_docs: int = 50000, seed: int = 42):
    """
    Carrega mMARCO-PT dev/small/v1.1.
    Seleciona consultas com qrels e documentos positivos + negativos amostrados.
    """
    try:
        import ir_datasets
    except ImportError as exc:
        raise SystemExit(
            "Dependencia ausente. Execute: pip install ir-datasets rank-bm25"
        ) from exc

    dataset_id = "mmarco/pt/dev/small/v1.1"
    print("Carregando dataset:", dataset_id)
    dataset = ir_datasets.load(dataset_id)

    qrels_by_query = defaultdict(dict)
    for judgment in dataset.qrels_iter():
        qrels_by_query[str(judgment.query_id)][str(judgment.doc_id)] = int(
            judgment.relevance
        )

    query_texts = {}
    for query in dataset.queries_iter():
        qid = str(query.query_id)
        if qid in qrels_by_query:
            query_texts[qid] = query.text

    eligible = sorted(set(qrels_by_query) & set(query_texts))
    rng = random.Random(seed)
    rng.shuffle(eligible)
    selected_qids = eligible[:num_queries]
    if not selected_qids:
        raise RuntimeError("Nenhuma consulta com qrels foi carregada.")

    selected_qrels = {qid: qrels_by_query[qid] for qid in selected_qids}
    positive_ids = {
        doc_id for rels in selected_qrels.values()
        for doc_id, rel in rels.items() if rel >= 1
    }

    docs_store = dataset.docs_store()
    documents = {}

    # Recupera todos os documentos relevantes da amostra.
    for doc_id in positive_ids:
        doc = docs_store.get(doc_id)
        if doc is not None:
            documents[doc_id] = doc.text

    # Amostra negativa deterministica, percorrendo apenas o prefixo scan_docs
    # do iterador do corpus para evitar varrer os 8,8M documentos.
    negative_pool = []
    for i, doc in enumerate(dataset.docs_iter()):
        if i >= scan_docs:
            break
        doc_id = str(doc.doc_id)
        if doc_id not in positive_ids:
            negative_pool.append((doc_id, doc.text))

    rng.shuffle(negative_pool)
    for doc_id, text in negative_pool[:num_negative_docs]:
        documents[doc_id] = text

    # Remove qrels de positivos que nao tenham sido encontrados no docstore.
    for qid in selected_qids:
        selected_qrels[qid] = {
            d: rel for d, rel in selected_qrels[qid].items()
            if d in documents
        }

    # Garante pelo menos um relevante por consulta na amostra.
    selected_qids = [
        qid for qid in selected_qids
        if any(rel >= 1 for rel in selected_qrels[qid].values())
    ]
    query_texts = {qid: query_texts[qid] for qid in selected_qids}
    selected_qrels = {qid: selected_qrels[qid] for qid in selected_qids}

    return query_texts, documents, selected_qrels


def run_bm25(query_texts: Mapping[str, str],
             documents: Mapping[str, str],
             top_k: int = 100):
    """Executa BM25 sobre o corpus amostral e retorna rankings por query."""
    try:
        from rank_bm25 import BM25Okapi
    except ImportError as exc:
        raise SystemExit(
            "Dependencia ausente. Execute: pip install ir-datasets rank-bm25"
        ) from exc

    doc_ids = list(documents)
    tokenized_corpus = [tokenize(documents[doc_id]) for doc_id in doc_ids]
    bm25 = BM25Okapi(tokenized_corpus)

    run = {}
    for qid, query in query_texts.items():
        scores = bm25.get_scores(tokenize(query))
        # Ordenacao decrescente; desempate pelo indice original para reproducibilidade.
        ranked_indices = sorted(
            range(len(doc_ids)), key=lambda idx: (-float(scores[idx]), idx)
        )[:top_k]
        run[qid] = [doc_ids[idx] for idx in ranked_indices]
    return run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=int, default=100,
                        help="numero de consultas da amostra (default: 100)")
    parser.add_argument("--negative-docs", type=int, default=3000,
                        help="numero de passagens negativas no corpus amostral")
    parser.add_argument("--scan-docs", type=int, default=50000,
                        help="quantos docs iniciais percorrer para amostrar negativos")
    parser.add_argument("--top-k", type=int, default=100,
                        help="quantos resultados gerar por consulta")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    query_texts, documents, qrels = load_mmarco_sample(
        num_queries=args.queries,
        num_negative_docs=args.negative_docs,
        scan_docs=args.scan_docs,
        seed=args.seed,
    )
    print(f"Consultas avaliadas: {len(query_texts)}")
    print(f"Documentos no corpus amostral: {len(documents)}")

    run = run_bm25(query_texts, documents, top_k=args.top_k)
    metrics = evaluate_run(run, qrels)

    print("\nResultados BM25 na amostra (medias macro por consulta)")
    print("-" * 55)
    for metric, value in metrics.items():
        print(f"{metric:15s}: {value:.4f}")

    # Salva ranking e julgamentos para auditoria/reproducibilidade.
    import json
    with open("mmarco_pt_sample_run.json", "w", encoding="utf-8") as f:
        json.dump(run, f, ensure_ascii=False)
    with open("mmarco_pt_sample_qrels.json", "w", encoding="utf-8") as f:
        json.dump(qrels, f, ensure_ascii=False)
    with open("mmarco_pt_sample_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("\nArquivos salvos: mmarco_pt_sample_run.json, "
          "mmarco_pt_sample_qrels.json, mmarco_pt_sample_metrics.json")


if __name__ == "__main__":
    main()
