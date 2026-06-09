# Phase: VietDrugAI — Test Coverage + GNN Personalization — Specification

**Created:** 2026-06-09
**Ambiguity score:** 0.08 (gate: ≤ 0.20)
**Requirements:** 12 locked

## Goal
Raise VietDrugAI test coverage to the existing `--cov-fail-under=80` gate with meaningful, fully-offline tests (risk-classification matrix, mocked-Neo4j KG queries, bidirectional pair lookup, Redis cache hit/miss, the `/v1/check-interactions` API contract, and recall ≥ 0.95 on a labelled high-severity fixture set) and finish GNN personalization so `patient_context` (age, weight_kg, eGFR, conditions) demonstrably changes `personalized_score`.

## Background
Current state, grounded in the repo (`src/vietdrugai/**`):

- **Service stub.** `services/interaction_service.py` defines `InteractionService.check(...)` which loops over `current_meds`, calls `self._kg.find_interactions(med, new_med)`, then **hardcodes `score = 0.0`** with comment `# TODO: GNN-based personalization scoring with patient_context` (line 33). `_classify_risk(pairs)` maps severities → `none/low/moderate/high` (note: `contraindicated` and `high` both collapse to `"high"`). `needs_human_review(score)` returns `score < self._review_threshold` (default `0.85`).
- **GNN defined but never used.** `models/gnn.py` defines `DrugInteractionGNN(nn.Module)` (GraphSAGE backbone, `SAGEConv` layers, `forward(x, edge_index, drug_pair)`). It is **not imported anywhere** in the service. There is no checkpoint loading, no `.eval()`, and `patient_context` never reaches any model. (Separate research code lives under the top-level `src/models/`, `src/train.py`, etc. — out of scope here.)
- **KG layer has no cache and is directional.** `graph/knowledge_graph.py` `KnowledgeGraph.find_interactions(drug_a, drug_b)` runs a single Cypher `MATCH (a:Drug {inn:$a})-[r:INTERACTS_WITH]->(b:Drug {inn:$b})` — a **one-direction** match, so `(B,A)` interactions are missed. `redis_url` and `cache_ttl_seconds` exist in `core/config.py` but Redis is **never imported or used**; the only `lru_cache` is on `get_settings()`.
- **API route is a stub.** `api/routes/interactions.py` `POST /v1/check-interactions` returns a hardcoded empty `CheckInteractionsResponse` with comment `# TODO: wire up InteractionService` (line 42). Pydantic DTOs already exist: `CheckInteractionsRequest` (`patient_id`, `current_medications`, `new_medication`, `patient_context`), `PatientContext` (`age` 0–120, `weight_kg`, `egfr`, `conditions`), `Interaction`, and `CheckInteractionsResponse` (`personalized_score` constrained `ge=0.0, le=1.0`).
- **Tests nearly absent.** Only `tests/unit/test_interaction_service.py` exists (3 tests for `_classify_risk`: `none`, `high_when_contraindicated`, `moderate`). No `conftest.py`, no API tests, no KG tests, no GNN tests, no fixtures. `pyproject.toml` enforces `addopts = "-v --cov=src/vietdrugai --cov-report=term-missing --cov-fail-under=80"` and `asyncio_mode = "auto"`; dev deps include `pytest`, `pytest-asyncio`, `pytest-cov`. **`httpx` is a runtime dep** (FastAPI `TestClient` available); there is no live Neo4j/Redis in test.
- **Patient safety driver.** This service backs the API Gateway `POST /v1/check-interactions`. Missing a high-severity interaction (false negative) can harm patients (P0), which is why a labelled-recall requirement is included.

## Requirements

1. **Risk-classification matrix**: `_classify_risk` is exhaustively tested across all severity inputs and combinations.
   - Current: 3 ad-hoc tests (`none`, single `contraindicated`, `moderate`+`low`).
   - Target: a parametrized matrix covering empty, each single severity (`low`, `moderate`, `high`, `contraindicated`), and mixed sets, asserting the documented mapping (`contraindicated`/`high` → `"high"`; `moderate` present → `"moderate"`; only `low` → `"low"`; empty → `"none"`), including the precedence that `high` wins over `moderate`/`low`.
   - Acceptance: `pytest tests/unit/test_interaction_service.py` passes with ≥ 9 parametrized cases and the `interaction_service.py` `_classify_risk` lines show 100% coverage in `term-missing`.

2. **`needs_human_review` boundary**: the review threshold is tested at and around the boundary.
   - Current: `needs_human_review` is untested.
   - Target: tests assert `True` for `score < threshold`, `False` for `score == threshold` and `score > threshold`, using the default `0.85` and at least one custom `review_threshold`.
   - Acceptance: tests for the three boundary points (`0.84`, `0.85`, `0.86` at default) pass; `needs_human_review` line shows as covered.

3. **KG query with mocked Neo4j**: `KnowledgeGraph.find_interactions` is tested without a live database.
   - Current: `knowledge_graph.py` has no tests; requires a real Neo4j driver.
   - Target: a test injects a mocked async driver/session (e.g. `AsyncMock`) so `find_interactions` runs offline, asserting (a) the Cypher contains `INTERACTS_WITH` and is parameterized with `$a`/`$b` (no string interpolation of drug names), (b) records are mapped to `list[dict]`, and (c) an empty result yields `[]`.
   - Acceptance: `pytest tests/unit/test_knowledge_graph.py` passes with no network/socket access; mock asserts `session.run` was called with the drug names as bound parameters.

4. **Bidirectional pair lookup**: interaction lookup returns the same edges regardless of argument order.
   - Current: the Cypher uses a single directed arrow `(a)-[r:INTERACTS_WITH]->(b)`, so `find_interactions("B","A")` misses an interaction stored as `(A,B)`.
   - Target: `find_interactions` is made order-independent (undirected match `-[r:INTERACTS_WITH]-` or an explicit `(a)-->(b) OR (b)-->(a)` union) so `find_interactions(x, y)` and `find_interactions(y, x)` return the same interaction set.
   - Acceptance: a test with a mocked driver proves the query is undirected (no `]->(` directed pattern, or both orderings supplied) and a service-level test confirms an A↔B interaction is found when `new_medication` is supplied in either position.

5. **Redis cache hit/miss**: `find_interactions` results are cached with hit/miss behavior covered.
   - Current: `redis_url`/`cache_ttl_seconds` are config-only; no cache code exists.
   - Target: `KnowledgeGraph` (or a thin cache wrapper) consults an injected async Redis client keyed by the normalized drug pair before querying Neo4j; on miss it queries and stores with `cache_ttl_seconds`; on hit it returns the cached value **without** calling the Neo4j session.
   - Acceptance: with a fake/mocked Redis, a test asserts (miss) `redis.get`→`None`, Neo4j queried once, `redis.set` called with the TTL; (hit) `redis.get` returns a value and `session.run` is **not** called. Both run offline.

6. **GNN personalization changes the score**: `personalized_score` is a real function of `patient_context`.
   - Current: `score = 0.0` is hardcoded; `DrugInteractionGNN` is never invoked; `patient_context` is ignored.
   - Target: `InteractionService.check` builds model input from `patient_context` (age, weight_kg, eGFR, conditions) plus the interaction pair and produces `personalized_score ∈ [0.0, 1.0]` via the GNN (or a documented deterministic scorer adapter when no checkpoint is present). The score MUST vary with patient inputs.
   - Acceptance: a test fixes the same drug pair and asserts that two materially different contexts (e.g. `{age:30, egfr:95}` vs `{age:85, egfr:25}`) produce **different** `personalized_score` values, and that all returned scores satisfy `0.0 <= score <= 1.0`.

7. **eGFR / renal context monotonicity**: worse renal function does not lower risk for a renally-cleared interaction.
   - Current: no patient feature feeds scoring.
   - Target: the personalization adapter encodes eGFR such that, holding the drug pair fixed, a low-eGFR context yields a `personalized_score` **greater than or equal to** that of a high-eGFR context for a renally-sensitive labelled pair.
   - Acceptance: a test asserts `score(low_egfr) >= score(high_egfr)` for the designated renal fixture pair, and the assertion is non-trivial (the two scores are not equal for at least one fixture).

8. **GNN forward-shape contract**: `DrugInteractionGNN` runs offline on a tiny synthetic graph.
   - Current: `models/gnn.py` has no tests; never executed in CI.
   - Target: a unit test instantiates `DrugInteractionGNN` with small dims, runs `forward(x, edge_index, drug_pair)` on a synthetic tensor graph (CPU), and asserts output shape and value range.
   - Acceptance: `pytest tests/unit/test_gnn.py` passes; output is a tensor of the expected length with every element in `[0.0, 1.0]` (Sigmoid head); test uses `torch.manual_seed` for determinism and runs on `cpu` only.

9. **API contract — happy path**: `POST /v1/check-interactions` returns a populated, schema-valid response wired to the service.
   - Current: the route returns a hardcoded empty response and never calls `InteractionService`.
   - Target: the route depends on `InteractionService` (via FastAPI dependency override in tests), maps service output to `CheckInteractionsResponse`, and returns real `risk_level`, `interactions`, `personalized_score`, `human_review_required`, `latency_ms`.
   - Acceptance: a `TestClient` test with the service dependency overridden by a fake (mocked KG/score) returns HTTP 200, body validates against `CheckInteractionsResponse`, and a seeded high-severity pair yields `risk_level == "high"` with a non-empty `interactions` list.

10. **API contract — validation & error paths**: malformed requests are rejected with 422; no 500s leak.
    - Current: no API tests; validation behavior unverified.
    - Target: tests confirm Pydantic validation returns HTTP 422 for invalid input (e.g. `age` out of `0..120`, missing `new_medication`, `patient_context` absent) and that a no-interaction request returns 200 with `risk_level == "none"` and empty `interactions`.
    - Acceptance: at least three 422 cases pass and one empty-result 200 case passes; no test produces an unhandled 500.

11. **High-severity recall fixture**: recall on a labelled fixture set meets the safety bar.
    - Current: no labelled fixtures and no recall measurement exist.
    - Target: a committed, offline fixture file (≥ 15 labelled drug pairs incl. known high/contraindicated VN-relevant interactions, served via the mocked KG) drives a test computing recall of `risk_level ∈ {high}` against the labels.
    - Acceptance: a test asserts **recall ≥ 0.95** for high/contraindicated pairs (zero or near-zero false negatives) and reports the confusion counts; the fixture is loaded from a repo file, not a live service.

12. **Coverage gate green offline**: the full suite passes the 80% gate with no live dependencies.
    - Current: coverage is far below 80% (most of `src/vietdrugai` is untested) and the gate would fail.
    - Target: `make test` (i.e. `pytest`) passes including `--cov-fail-under=80`, with Neo4j and Redis fully mocked and no network access required.
    - Acceptance: `pytest` exits 0; `term-missing` reports total `src/vietdrugai` coverage ≥ 80%; the run completes with all external services (Neo4j, Redis, Postgres) un-launched.

## Boundaries
**In scope:**
- Unit + API tests for `interaction_service.py`, `knowledge_graph.py`, `models/gnn.py`, and `api/routes/interactions.py`.
- Wiring `InteractionService` into the `/v1/check-interactions` route (replacing the stub) and into a dependency-injectable form for testing.
- Making `find_interactions` bidirectional and adding a Redis-backed cache (hit/miss).
- Finishing GNN personalization so `patient_context` changes `personalized_score`, with a deterministic fallback adapter usable when no checkpoint is present.
- A committed offline labelled fixture set for recall.
- `conftest.py` with fixtures/mocks for Neo4j (`AsyncMock`), Redis (fake), and the FastAPI `TestClient`.

**Out of scope:**
- Training/retraining the GNN or producing a real `runs/best.ckpt` — model training is a separate ML-research track (top-level `src/`, `scripts/train_gnn.py`, `configs/`); this phase only consumes/adapts the model. Reason: training requires data + GPU and is not falsifiable in an offline unit suite.
- The research code under top-level `src/models/`, `src/train.py`, `src/evaluate.py`, `src/data/**`, `src/features/**`. Reason: separate kaggle-merged research pipeline, not the FastAPI service.
- `GET /v1/drugs/{drug_id}` (Postgres `DrugRepository`) and `POST` drug ingestion. Reason: PostgreSQL metadata path is a distinct concern from interaction checking.
- Live integration tests against real Neo4j/Redis/Postgres or `docker-compose`. Reason: tests must run offline and deterministically in CI.
- Authentication/authorization of the endpoint (`internal_api_token` enforcement). Reason: auth is owned by the API Gateway repo's SPEC.
- Performance/latency SLO tuning beyond returning a measured `latency_ms`. Reason: load testing is a later phase.

## Constraints
- Coverage gate: total `src/vietdrugai` coverage MUST be ≥ 80% (`--cov-fail-under=80`, already in `pyproject.toml`); the suite MUST pass this gate.
- Offline-only: NO live Neo4j, Redis, or Postgres — all external I/O mocked (`AsyncMock`/fakes). No network or socket access during tests.
- Async tests use the existing `asyncio_mode = "auto"` (pytest-asyncio); no new async test runners.
- Torch/PyG tests run on `cpu` only and are seeded (`torch.manual_seed`) for determinism; no CUDA assumptions.
- Public DTO contract is fixed: `CheckInteractionsResponse.personalized_score` stays constrained to `[0.0, 1.0]`; field names/shapes in `api/routes/interactions.py` are unchanged.
- Python ≥ 3.11; new code passes `ruff check` and `mypy --strict` (per existing `[tool.ruff.lint]` / `[tool.mypy]`).
- Recall bar: high/contraindicated recall ≥ 0.95 on the committed fixture set (patient-safety floor).
- Tests are added under `tests/` (e.g. `tests/unit/`, `tests/api/`); fixtures live in the repo, not fetched at runtime.

## Acceptance Criteria
- [ ] `pytest` exits 0 with `--cov-fail-under=80` satisfied and no live Neo4j/Redis/Postgres started.
- [ ] `_classify_risk` covered by a parametrized matrix (≥ 9 cases) at 100% line coverage for that function.
- [ ] `needs_human_review` boundary tested at `< / == / >` threshold (default and one custom).
- [ ] `KnowledgeGraph.find_interactions` tested with a mocked async driver; asserts parameterized Cypher and `[]` on empty.
- [ ] `find_interactions` is bidirectional: a test proves order-independent results for an A↔B pair.
- [ ] Redis cache hit/miss covered: miss queries Neo4j + sets TTL; hit skips `session.run`.
- [ ] `personalized_score` differs for two materially different `patient_context` values on the same pair, and all scores ∈ `[0.0, 1.0]`.
- [ ] Renal monotonicity holds: `score(low_egfr) >= score(high_egfr)` for the renal fixture (non-trivially).
- [ ] `DrugInteractionGNN.forward` runs offline on a synthetic graph; output shape correct, values ∈ `[0.0, 1.0]`.
- [ ] `POST /v1/check-interactions` (service wired, dependency-overridden) returns 200 with a schema-valid populated body; high-severity pair → `risk_level == "high"`.
- [ ] Validation/error paths: ≥ 3 invalid requests → 422; empty-result request → 200 `risk_level == "none"`; no 500s.
- [ ] Recall ≥ 0.95 for high/contraindicated pairs on a committed offline labelled fixture (≥ 15 pairs).
- [ ] New code passes `ruff check src tests` and `mypy src`.

## Ambiguity Report
| Dimension          | Score | Min  | Status | Notes |
|--------------------|-------|------|--------|-------|
| Goal Clarity       | 0.92  | 0.75 | PASS   | Single measurable goal: 80% coverage + score varies with patient_context. |
| Boundary Clarity   | 0.90  | 0.70 | PASS   | In/out scope enumerated; research code, auth, Postgres, live services excluded with reasons. |
| Constraint Clarity | 0.91  | 0.65 | PASS   | Offline mocks, 80% gate, cpu+seeded torch, recall ≥ 0.95, fixed DTO contract. |
| Acceptance Criteria| 0.90  | 0.70 | PASS   | 12 pass/fail checkboxes, each tied to a concrete command/assertion. |
| **Ambiguity**      | 0.08  | ≤0.20| PASS   | Residual: exact GNN feature-encoding (model vs deterministic adapter) left to implementation. |

## Interview Log
| Round | Perspective     | Question summary | Decision locked |
|-------|-----------------|------------------|-----------------|
| 1     | Researcher      | Must `personalized_score` come from the real GNN, or is a deterministic adapter acceptable when no checkpoint exists? | GNN when a checkpoint is present; otherwise a documented deterministic scorer adapter — score MUST still vary with `patient_context` (R6/R7); training stays out of scope. |
| 2     | Simplifier      | Add live Neo4j/Redis integration tests too? | No — offline mocks only (`AsyncMock`/fakes); live `docker-compose` integration is out of scope to keep CI deterministic. |
| 3     | Boundary Keeper | Does this phase cover `GET /v1/drugs/{id}`, auth-token enforcement, and the top-level research `src/`? | No — Postgres drug lookup, endpoint auth (Gateway-owned), and research pipeline are explicitly out of scope. |
| 4     | Failure Analyst | What is the worst failure and how is it gated? | False negative on a high/contraindicated interaction (patient harm). Gated by R11 recall ≥ 0.95 on a committed labelled fixture plus R4 bidirectional lookup so order-flipped pairs are not missed. |

---
*Phase: vietdrugai-tests-gnn*
*Spec created: 2026-06-09*
