# Avaliacao de metricas no mMARCO-PT

## Instalar
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements_mmarco_pt.txt
```

## Executar
```bash
python avaliacao_metricas_mmarco_pt.py
```

Amostra maior:
```bash
python avaliacao_metricas_mmarco_pt.py --queries 200 --negative-docs 5000 --scan-docs 100000
```

## O que o script faz
- Usa `mmarco/pt/dev/small/v1.1` do `ir_datasets`.
- Seleciona consultas com julgamentos de relevancia (qrels).
- Cria um corpus amostral com documentos relevantes das consultas escolhidas e
  documentos negativos amostrados do prefixo do corpus.
- Executa BM25 usando `rank_bm25`.
- Calcula Precision@10, Recall@100, RR@10, AP por consulta (e sua media,
  MAP) e nDCG@10.
- Salva rankings, qrels e metricas em JSON.

## Ressalvas metodologicas
Este e um experimento didatico/reprodutivel em um universo reduzido de candidatos.
Nao e a avaliacao oficial do mMARCO-PT: a recuperacao nao percorre as 8,8 milhoes
de passagens. Os documentos sem julgamento explicito entram como nao relevantes
para o calculo, seguindo a convencao operacional de qrels incompletos. Alem disso,
os qrels do mMARCO-PT sao binarios (relevancia 1), portanto o nDCG nao explora
graus graduais de relevancia. Para resultados publicaveis, use o run oficial
completo e o protocolo oficial de avaliacao.
