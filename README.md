# Customer Complaint Intelligence

An end-to-end data and machine learning pipeline that ingests customer banking queries and complaints, cleans and models them in a Medallion architecture, classifies complaint categories using a pre-trained language model, and drafts policy-grounded responses using PydanticAI and RAG.

## Architecture Overview
1. **Ingestion (`src/ingest.py` & `src/config.py`):** AWS Lambda-ready Python pipeline fetching the BANKING77 dataset via `httpx` and `Polars`, enforcing fail-fast validation, and writing idempotently to `bronze.complaints_raw` in PostgreSQL.
2. **Warehouse & Modeling:** PostgreSQL (`pgvector`) structured into `bronze`, `silver`, and `gold` Medallion layers via `dbt`.
3. **NLP Classifier:** Lightweight pre-trained embeddings + `scikit-learn` classifier.
4. **Agentic RAG Assistant:** PydanticAI + Gemini grounded in local compliance playbooks to prevent hallucinations.

## Quickstart
```bash
make install   # Install dependencies
make up        # Start local PostgreSQL + pgvector container
make ci        # Run linter and pytest suite
make ingest    # Run ingestion pipeline locally
```

## Project Milestones
- [x] **Milestone 1:** Project skeleton, CI/CD Makefile, and initial documentation
- [x] **Milestone 2:** TDD BANKING77 ingestion & Polars cleaning Lambda
- [X] **Milestone 3:** PostgreSQL (`pgvector`) & `dbt` Medallion models
- [ ] **Milestone 4:** NLP classifier training & evaluation
- [ ] **Milestone 5:** PydanticAI + RAG chatbot interface
- [ ] **Milestone 6:** Terraform AWS deployment & final portfolio polish

## Dataset Citation
This project uses the **BANKING77** dataset (13,083 customer banking queries across 77 intents, licensed under CC-BY-4.0):
> Iñigo Casanueva, Tadas Temčinas, Daniela Gerz, Matthew Henderson, and Ivan Vulić. 2020. *Efficient Intent Detection with Dual Sentence Encoders*. In Proceedings of the 2nd Workshop on NLP for ConvAI - ACL 2020. Data available at https://github.com.
