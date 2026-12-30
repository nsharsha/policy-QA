# Architecture (v1.1)

```mermaid
flowchart LR
    Q[POST /ask] --> R[Retriever<br/>dense MiniLM / BM25 / hybrid]
    R --> G{top-1 score<br/>> 0.41 ?}
    G -- no --> REF1[refuse: no_relevant_section]
    G -- yes --> M{LLM enabled?}
    M -- no --> EX[extractive answer<br/>best sentences]
    M -- yes --> L[LLM JSON answer<br/>prompt answer_v1, temp 0]
    L --> V{citations valid?<br/>>=1 inline, all in retrieved set}
    V -- no, first time --> L2[retry with feedback]
    L2 --> V2{valid?}
    V2 -- no --> REF2[refuse: citation_check_failed]
    V -- yes --> OUT
    V2 -- yes --> OUT
    L -- model refuses --> REF3[refuse: model reason]
    EX --> OUT[AnswerResult<br/>answer, citations from retrieval,<br/>regulation_version, model, prompt_version]
```

Evaluation (offline): `eval/run_retrieval_eval.py` (Recall@k, MRR, nDCG, bootstrap CIs) and
`eval/run_answer_eval.py` (refusal accuracy, citation precision/recall, faithfulness and relevance via a separate judge model).
Dataset: `eval/data/dev.jsonl` (calibration, prompt tuning) and `eval/data/test.jsonl` (frozen, run once).
