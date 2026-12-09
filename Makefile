.DEFAULT_GOAL := help
.PHONY: help install lint format test ci ingest tf-plan deploy 

help:
		@echo "Available commands:"
		@echo " make install     -  Install python dependencies"
		@echo " make lint        -  Check code style with Ruff"
		@echo " make format		 -  Auto-format Python code"
		@echo " make test 		 -  Run pytest suite"
		@echo " make ci			 -  Run full local CI checks (lint and test)"
		@echo " make ingest      -  Run the CFPB(data extraction) Lambda locally"
		@echo " make tf-plan	 -  Preview AWS terraform changes"
		@echo " make deploy      -  Run CI checks and then apply Terraform to deploy AWS"

install:
		pip install --upgrade pip && pip install -r requirements.txt

lint:
		ruff check --fix src tests

format:
		ruff format src tests

test: 
		pytest -v

ci:     lint test

ingest:
		python -m src.ingest

tf-plan:
		cd infra && terraform init -backend=false && terraform plan

deploy: ci
		infra && terraform apply -auto-approve