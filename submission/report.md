---
candidate_name: "Abhishek Dewangan"
github_repo: "https://github.com/abhishek2k4/FIPL-Winter-Assessment26-27"
llm_models: ["none"]
embedding_model: "BAAI/bge-small-en-v1.5"
retrieval: "BM25 + character trigrams + semantic search + exact error-code boost; top 5 tickets and top 5 note chunks"
storage: ["JSON index files"]
extensions_built: ["smarter_retrieval", "better_testing"]
avg_cost_usd_per_ticket: 0.0
p95_latency_seconds: 0.046047
---

# Report

## 1. Summary

I built a deterministic ERP support-ticket assistant in Python. It classifies tickets, checks clarity, retrieves relevant historical evidence, routes technical issues, protects developer-only fixes, and produces schema-valid JSONL predictions. Its strongest result is the official practice evaluation: all four accuracy/F1/citation metrics were 1.0, with no external model API cost.

## 2. Architecture

```mermaid
flowchart TD
    A[Incoming JSONL ticket] --> B[Decode, validate and normalize]
    B --> C[Scope, clarity, module and routing rules]
    K[(60 past tickets + 65 module-note chunks)] --> D[Hybrid retrieval]
    C --> D
    D --> E[Evidence and relevance filters]
    E --> F[Public and private response generation]
    F --> G[Schema checks and telemetry]
    G --> H[Prediction JSONL]
    H --> I[Role-controlled view]
```

T-20007 shows the flow:

1. The ticket is decoded and checked, then classified as an Inventory issue despite its misleading portal module.
2. Retrieval searches historical tickets and module notes for the use-by/expiry issue.
3. The evidence filter rejects unrelated fixes; relevant same-module guidance can support the response.
4. The pipeline returns a grounded answer or clearly says no verified fix was found, then records confidence and latency.

I chose this flow because retrieval alone is not enough: decisions, evidence checks and privacy need separate deterministic controls.

## 3. How it decides

- **R1 — Scope:** Rules identify normal ERP support issues and distinguish them from requests such as training, new features, unsupported integrations or physical-hardware work. Out-of-scope tickets are sent for manual handling.
- **R2 — Clarity:** The rules check whether the reported symptom is understandable. A clear issue does not become unclear just because the knowledge base has no answer. When information is genuinely missing, the output lists it and suggests a rewrite.
- **R4 — Developer routing:** Explicit technical symptoms, regression signals and exact error-code evidence can trigger developer routing. A high similarity score by itself is not enough.
- **R5 — Privacy:** `knowledge_base.py` separates public resolution text from developer-only text. `privacy.py` builds views from an allow-list. A technical fix is returned only when the role is `developer`, both user and assigned-developer IDs are non-empty, and they match. Ticket text cannot grant access. This is application-level authorization; production use would need trusted identity and assignment data rather than relying on CLI arguments.

## 4. Finding the right sources

The index uses only the 60 historical tickets and five module files; the practice set is not indexed. Module notes are split into 65 stable chunks. `retrieval.py` combines scaled BM25 (0.30), character-trigram similarity (0.10), and local BGE semantic similarity (0.60), with a +0.5 exact error-code bonus. It returns up to five historical tickets and five note chunks. `pipeline.py` then filters for issue and module relevance and rejects conflicting or unrelated evidence. This hybrid approach handles both exact terms and paraphrased wording better than keyword search alone, while the local embedding model avoids paid API calls.

## 5. Techniques and why

| Technique | Simpler option | Why I chose it | Evidence |
|---|---|---|---|
| Hybrid retrieval | BM25 only | Helps match paraphrased issue wording | T-20007, T-20008 and T-20015 exposed wording gaps during testing |
| Module and issue evidence gates | Use the highest similarity result | Reduces unrelated or cross-module fixes | Evidence-quality regression tests |
| Public/private split and allow-list views | Hide fixes in prompt instructions | Enforces R5 in Python code | Privacy tests for client, support and assigned developer |
| Encoding detection and per-line fallback | Read only UTF-8 and stop on bad input | Handles PowerShell UTF-8/UTF-16 files without losing valid records | UTF-8 BOM and UTF-16LE regression tests |
| Repeatable tests and official evaluator | Check outputs manually | Makes behaviour and scores reproducible | 43 tests; 20 practice predictions |

## 6. Results

| Metric | Value on practice_tickets |
|---|---:|
| solvability_accuracy | 1.0 |
| clarity_f1 | 1.0 |
| technical_routing_f1 | 1.0 |
| citation_hit_rate | 1.0 |
| avg_cost_usd_per_ticket | 0.0 |

Three near-misses found during development:

- **T-20007:** Use-by wording did not initially match the expiry guidance. I improved matching across the different phrases.
- **T-20008:** A relevant Sales rate note was semantically close but lexically weak. Same-module semantic acceptance fixed the missed evidence.
- **T-20015:** Timesheet and approved-absence wording did not initially connect to the relevant payroll note. Normalization and same-module semantic matching addressed it.

These were corrected before the final evaluation. The official citation metric counts a ticket as a hit when at least one expected source is cited; it does not require every expected source.

## 7. Limitations and next steps

The practice set has only 20 tickets, so a perfect score does not prove performance on unseen ERP data. The decision logic and confidence score are rule-based heuristics, not calibrated probabilities. The 0.046047-second p95 was measured after warm-up on this local machine over the 20 practice tickets; it is not a production-load benchmark. Reported API cost is zero because inference and embeddings are local; it excludes electricity and hardware costs. With more time, I would test on a larger independently labelled set, improve confidence calibration, and connect role checks to trusted authentication and ticket-assignment records.