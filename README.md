# SentinelRAG

A production-grade, async Retrieval-Augmented Generation (RAG) platform.

SentinelRAG turns any document corpus into an intelligent, queryable knowledge
layer — the shape of system powering modern AI copilots, internal search, and
grounded support agents.

## Why this is valuable

Every company today has fragmented knowledge (docs, tickets, wikis, code,
policies). Naive LLM chat hallucinates on top of it. A well-built RAG pipeline:

- Grounds answers in your own data with citations.
- Stays fresh via streaming ingestion.
- Scales horizontally (stateless API + worker pool).
- Is observable enough to trust in production (traces, metrics, SLOs).

## Architecture

```
              +---------+    +------------------+    +-----------+
  HTTP/REST   |         |    |                  |    |           |
  GraphQL --->|FastAPI  |--->|  Redis Stream    |--->| Ingest    |
  gRPC        | gateway |    |  (ingest.docs)   |    | workers   |
              +----+----+    +------------------+    +-----+-----+
                   |                                       |
                   | query                                 | embed + upsert
                   v                                       v
              +----+-------------------+            +------+------+
              |  RAG service           |<-----------+  Qdrant     |
              |  (retrieve + synth)    |  search    |  (vectors)  |
              +----+-------------------+            +-------------+
                   |
                   v
              +----+----+
              |  LLM    |  (OpenAI-compatible / local)
              +---------+

  Cross-cutting:  OpenTelemetry traces -> OTel Collector -> (Jaeger/Tempo)
                  Prometheus metrics   -> Prometheus      -> Grafana
```

## Tech stack

| Concern               | Choice                                          |
|-----------------------|-------------------------------------------------|
| HTTP API              | FastAPI (async) + Uvicorn                       |
| GraphQL               | Strawberry (async, type-safe)                   |
| gRPC                  | grpc.aio + protobuf                             |
| Queue / stream        | Redis Streams + consumer groups                 |
| Vector DB             | Qdrant (async client)                           |
| Embeddings / LLM      | OpenAI-compatible HTTP (pluggable)              |
| Tracing               | OpenTelemetry SDK -> OTel Collector (OTLP)      |
| Metrics               | prometheus_client -> Prometheus -> Grafana      |
| Async runtime         | asyncio, httpx, redis.asyncio                   |
| Packaging             | pyproject.toml (uv / pip)                       |

## Quickstart

```bash
cp .env.example .env           # set OPENAI_API_KEY (or point to a local model)
docker compose up --build
```

Endpoints once up:

- REST docs:       http://localhost:8000/docs
- GraphQL:         http://localhost:8000/graphql
- Metrics:         http://localhost:8000/metrics
- gRPC:            localhost:50051
- Prometheus:      http://localhost:9090
- Grafana:         http://localhost:3000  (admin / admin)
- Qdrant dashboard http://localhost:6333/dashboard

## Try it

Ingest a document:

```bash
curl -X POST http://localhost:8000/v1/ingest \
  -H "Authorization: Bearer dev-token" \
  -H "Content-Type: application/json" \
  -d '{"tenant_id":"acme","doc_id":"handbook-1","text":"Our refund policy is 30 days.","metadata":{"source":"handbook"}}'
```

Query it:

```bash
curl -X POST http://localhost:8000/v1/query \
  -H "Authorization: Bearer dev-token" \
  -H "Content-Type: application/json" \
  -d '{"tenant_id":"acme","question":"What is the refund policy?"}'
```

## Repository layout

```
src/sentinelrag/
  api/          FastAPI app, REST routes, GraphQL schema, middleware, auth
  grpc_server/  grpc.aio server + generated stubs
  workers/      Redis Stream consumer (ingestion pipeline)
  domain/       RAG service, chunking, domain models
  infra/        Redis, Qdrant, LLM, embeddings clients
  config.py     Pydantic settings
  telemetry.py  OpenTelemetry bootstrap
  metrics.py    Prometheus metric definitions
proto/          gRPC .proto source
deploy/         Prometheus, OTel, Grafana configs + dashboards
```

## Design notes

- **Backpressure**: ingest API accepts fast and returns 202; heavy work
  (chunking, embedding, vector upsert) happens in stream consumers.
- **Exactly-once-ish**: Redis Streams consumer groups with `XACK` after
  successful upsert; failed messages go to a DLQ stream after N retries.
- **Tenant isolation**: every vector carries `tenant_id`; retrieval filters on it.
- **Graceful degradation**: if the LLM is down, query API still returns
  retrieved chunks so clients can render "context-only" answers.
- **Observability**: every request has a trace id; key stages (`chunk`,
  `embed`, `upsert`, `retrieve`, `synthesize`) emit spans + histograms.
