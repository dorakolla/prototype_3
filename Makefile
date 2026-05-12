.PHONY: install proto lint run-api run-worker run-grpc up down

install:
	pip install -e ".[dev]"

# Generate gRPC Python stubs from proto/
proto:
	python -m grpc_tools.protoc \
	  -Iproto \
	  --python_out=src \
	  --grpc_python_out=src \
	  proto/sentinelrag/v1/rag.proto

lint:
	ruff check src

run-api:
	uvicorn sentinelrag.api.main:app --host 0.0.0.0 --port 8000 --reload

run-worker:
	python -m sentinelrag.workers.ingest_worker

run-grpc:
	python -m sentinelrag.grpc_server.server

up:
	docker compose up --build

down:
	docker compose down -v
