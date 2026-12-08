# Customer Complaint Intelligence

An end-to-end data and machine learning pipeline that ingests real-world financial consumer complaints, cleans and models them in a Medallion architecture, classifies complaint categories using a pre-trained language model, and drafts policy-grounded responses using PydanticAI and RAG.

## Architecture Overview
1. **Ingestion (`src/ingest.py`):** AWS Lambda-ready Python pipeline fetching CFPB complaint data via `httpx`, validating schemas with `Pydantic`, and cleaning text with `Polars`.
2. **Warehouse & Modeling:** PostgreSQL (`pgvector`) structured into `bronze`, `silver`, and `gold` Medallion layers via `dbt`.
3. **NLP Classifier:** Lightweight pre-trained embeddings + `scikit-learn` classifier.
4. **Agentic RAG Assistant:** PydanticAI + Gemini grounded in local compliance playbooks to prevent hallucinations.

## Quickstart
```bash
make install   # Install dependencies
make ci        # Run linter and pytest suite
make ingest    # Run ingestion pipeline locally
```

## Project Milestones
- [x] **Milestone 1:** Project skeleton, CI/CD Makefile, and initial documentation
- [ ] **Milestone 2:** TDD CFPB API ingestion & Polars cleaning Lambda
- [ ] **Milestone 3:** PostgreSQL (`pgvector`) & `dbt` Medallion models
- [ ] **Milestone 4:** NLP classifier training & evaluation
- [ ] **Milestone 5:** PydanticAI + RAG chatbot interface
- [ ] **Milestone 6:** Terraform AWS deployment & final portfolio polish
