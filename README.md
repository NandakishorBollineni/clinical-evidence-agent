# EvidenceLens - clinical research evidence agent

Turns a research question into a source-linked evidence briefing built only from open-access Europe PMC case reports. Retrieval over a licensed corpus, an abstention gate, and a citation check that withholds any claim it cannot trace to an exact quote.

**Live demo:** https://clinical-evidence-agent.vercel.app

## What it does

- Retrieves the most relevant case reports for a research question from a snapshot of 24 Europe PMC records, all open access and explicitly CC BY.
- Ranks by term relevance over title and abstract, then extracts at most two supporting sentences per document.
- Verifies every extracted quote as an exact normalized substring of the source text. A mismatch withholds the output rather than showing it.
- Abstains when nothing relevant is retrieved instead of answering from general knowledge.
- Works with no model key at all in extractive mode: the briefing is made of source sentences and links. With a Gemini key configured, generated claims are still checked against retrieved excerpts and invalid claims are withheld; an API or quota failure falls back to extractive evidence.
- Returns a trace with every response: what was searched, what matched, what was verified.

## Architecture

```mermaid
flowchart TD
  U[Research question] --> P[Planner: tokenize and validate]
  E[Europe PMC REST API] --> F[License and metadata filter]
  F --> C[Public CC BY snapshot or live records]
  P --> R[Retriever: BM25 ranking]
  C --> R
  R --> A[Evidence analyst: select sentences]
  A --> V{Exact source check}
  V -->|Grounded| B[Briefing with source links]
  V -->|Mismatch| N[Withhold output]
  B --> J[Export JSON and trace]
```

## Data lineage

The snapshot was fetched from the Europe PMC REST API on 2026-12-09. Query: `TITLE_ABS:"case report" AND OPEN_ACCESS:Y AND TITLE_ABS:pneumonia`, JSON, `resultType=core`, page size 40. Of the 40 records returned, 24 contained a PMC identifier, an abstract and an explicit CC BY licence; those 24 public articles form the corpus. Records keep author, publication year, DOI where supplied, the original article link, title and abstract. Each article's own attribution and licence apply. This is not a hospital EHR dataset, and no synthetic patient data is used.

## Measured evaluation

Run locally on 2026-12-09.

| Research query | Matching documents | Returned sources | Source-grounded excerpts |
|---|---:|---:|---:|
| pneumonia | 24 | 5 | 10 |
| antibiotic treatment | 15 | 5 | 9 |
| infection | 13 | 5 | 8 |
| lung cancer | 3 | 3 | 3 |
| zzzznonexistentxyz | 0 | 0 | 0 |

All 30 returned excerpts in this four-query evaluation passed the exact-text grounding check. That measures source fidelity, not relevance, factual correctness, clinical validity, or agreement with clinician summaries. Exact matching can preserve a misleading statement or miss negation and context.

## Limits

- Research explorer only. Not a medical device, not clinical decision support, and no substitute for a clinician. It never recommends treatment and does not analyse personal medical records.
- The corpus is pneumonia-related case reports, not all of medicine.
- The verification stage checks quotations, not truth: a faithfully quoted sentence can still be wrong in context.
- Case reports cannot establish causality or broad clinical recommendations.
- No private clinical records, patient identifiers or API secrets should be entered.

## Screenshot

![The EvidenceLens research page: a research question, the corpus status and the execution trace.](docs/screenshot.png)

## Source and licence

This repository is the public overview of the project: description, live demo and licence. The source code is private.

All rights reserved. No permission is granted to copy, modify, distribute, sublicense or reuse the project or the material here without prior written permission. See [LICENSE](LICENSE).
