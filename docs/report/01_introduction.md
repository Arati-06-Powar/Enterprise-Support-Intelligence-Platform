# Chapter 1: Introduction

## 1.1 Background and Motivation

Modern software and enterprise organizations maintain their operational knowledge across heterogeneous repositories—PDF security policies, Word HR handbooks, plain-text troubleshooting runbooks, and historical IT service management (ITSM) ticket logs. Employees needing routine help (such as minimum password complexity, Work From Home (WFH) stipend rules, VPN diagnostic procedures, or checking ticket status) either interrupt support engineers directly or wait for manual triage queues.

Conventional enterprise chatbots suffer from three well-documented failure modes when deployed inside internal environments:
1. **Hallucination without Grounding:** Standalone Large Language Models (LLMs) generate plausible-sounding but fabricated answers when corporate policy nuances are missing from model weights.
2. **Access-Control Leakage:** Naive Retrieval-Augmented Generation (RAG) implementations embed all corporate documents into a single vector space and apply permissions only after top-$k$ retrieval—risking confidential leakage into model prompts or empty/skewed result sets.
3. **Uncontrolled Agent Actions:** Granting an AI assistant write access to ITSM workflows without confidence gates or human approval creates operational and security risks.

## 1.2 Problem Statement

To design, implement, evaluate, and harden an **Enterprise Support Intelligence Platform** that unifies grounded policy Q&A, classical machine-learning ticket triage, and human-in-the-loop (HITL) governance inside one auditable full-stack application.

Specifically, the system must:
- Answer internal IT and HR queries strictly from uploaded organizational documents with verifiable `[n]` page-level citations, and abstain safely when evidence is insufficient.
- Enforce document-level access control (`public`, `internal`, `hr-restricted`) at the database query layer **before** semantic/lexical ranking.
- Classify support tickets automatically into department categories and priority levels using trained classical ML models with confidence-based fallback to human triage.
- Pause sensitive permission-changing workflows via persistent human-in-the-loop approvals while resisting common direct and indirect prompt-injection attacks and redacting PII.
- Measure its own retrieval, faithfulness, citation accuracy, ticket macro F1, security compliance, and latency using reproducible benchmarks.

## 1.3 Scope of the Project

All documents, user identities, `1,400` labelled support tickets, and `220` evaluation queries (`80` DEV / `140` frozen TEST) used in this project are **synthetic**, created specifically to avoid exposing private enterprise data. The architecture spans:
- **Backend:** Python 3.12, FastAPI, SQLAlchemy, Alembic, LangGraph, PostgreSQL 16 + `pgvector` (HNSW + GIN FTS), `sentence-transformers`, `scikit-learn` / `xgboost`, Ragas, and MLflow.
- **Frontend:** React + Vite SPA served via Nginx reverse proxy (`Employee Assistant`, `Tickets`, `Admin Panel`, and `AI Evaluation Dashboard`).
- **DevOps:** Containerized Docker Compose stack and GitHub Actions CI.

## 1.4 Report Organization

The remainder of this report is organized as follows: **Chapter 2** reviews existing literature on RAG, hybrid search, and ITSM automation; **Chapter 3** formalizes system objectives; **Chapter 4** presents system architecture and relational/vector database design; **Chapter 5** explains algorithms and technologies; **Chapter 6** details module-by-module implementation; **Chapter 7** defines the synthetic datasets and experimental setup; **Chapter 8** reports real measured results across retrieval, ticket ML, and frozen evaluation; **Chapter 9** analyzes security hardening and honest limitations; and **Chapter 10** concludes with references.
