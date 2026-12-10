.DEFAULT_GOAL := help
.PHONY: help install lint format test ci ingest tf-plan deploy up down dbt train

help:
		@echo "Available commands:"
		@echo " make install     -  Install python dependencies"
		@echo " make lint        -  Check code style with Ruff"
		@echo " make format		 -  Auto-format Python code"
		@echo " make test 		 -  Run pytest suite"
		@echo " make ci			 -  Run full local CI checks (lint and test)"
		@echo " make ingest      -  Run the Banking77(data extraction) Lambda locally"
		@echo " make tf-plan	 -  Preview AWS terraform changes"
		@echo " make deploy      -  Run CI checks and then apply Terraform to deploy AWS"
		@echo " make up          -  Run docker up to initialise a local Postgres vector database"
		@echo " make down		 -  Close down the local Postgres docker container"
		@echo " make dbt		 - 	Running Dbt transorm tests and build"
		@echo " make train       -  Train and Evaluate the Logistic Model"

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
		cd infra && terraform apply -auto-approve 

up:
		docker compose up -d --wait

down:
		docker compose down -v

dbt:
		cd transform && DBT_PROFILES_DIR=. dbt seed && DBT_PROFILES_DIR=. dbt build --full-refresh

train:
		python -m src.train_model
