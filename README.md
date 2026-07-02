---
title: SHL Assessment Agent
emoji: 🏢
colorFrom: pink
colorTo: purple
sdk: docker
pinned: false
---

# SHL Assessment Agent

An agentic Retrieval-Augmented Generation (RAG) system that recommends the most relevant SHL assessments from the official SHL product catalog through a conversational FastAPI API.

The system understands hiring requirements, asks clarification questions when needed, updates recommendations as user requirements change, compares assessments using catalog information, and returns only verified SHL catalog URLs.

---

# Features

- Conversational SHL assessment recommendation
- Semantic search over the complete SHL catalog
- Clarification for ambiguous requests
- Multi-turn stateless conversations
- Recommendation refinement when requirements change
- Assessment comparison using catalog data
- Prompt injection and out-of-scope protection
- URL validation against the scraped SHL catalog
- FastAPI REST API
- Docker deployment on Hugging Face Spaces

---

# System Architecture

```text
                 +----------------------+
                 |        User          |
                 +----------+-----------+
                            |
                            | Conversation History
                            v
                 +----------------------+
                 |     FastAPI API      |
                 |  (/health, /chat)    |
                 +----------+-----------+
                            |
                            v
                 +----------------------+
                 |     SHL Agent        |
                 | Decision Controller  |
                 +----------+-----------+
                            |
            +---------------+----------------+
            |                                |
            |                                |
            v                                v
 +--------------------+          +----------------------+
 | Clarification &    |          | Safety Guardrails    |
 | Conversation Logic |          | Injection Detection  |
 +--------------------+          | Scope Validation     |
                                 +----------+-----------+
                                            |
                                            v
                              +--------------------------+
                              |      Retrieval Engine    |
                              |   ChromaDB + Embeddings  |
                              +-----------+--------------+
                                          |
                                          v
                            +-----------------------------+
                            | SHL Product Vector Database |
                            +-------------+---------------+
                                          |
                                          v
                             +----------------------------+
                             | URL Verification Layer     |
                             | Original SHL Catalog JSON  |
                             +-------------+--------------+
                                           |
                                           v
                              +--------------------------+
                              | Structured Recommendations|
                              +--------------------------+
```

---

# Technology Stack

| Component       | Technology                             |
| --------------- | -------------------------------------- |
| Backend         | FastAPI                                |
| Language        | Python                                 |
| Vector Database | ChromaDB                               |
| Embedding Model | sentence-transformers/all-MiniLM-L6-v2 |
| Validation      | Pydantic v2                            |
| Deployment      | Docker + Hugging Face Spaces           |
| Retrieval       | Semantic Vector Search                 |

---

# Project Workflow

```
User Query
      │
      ▼
Conversation Analysis
      │
      ▼
Need Clarification?
      │
 ┌────┴────┐
 │         │
Yes        No
 │          │
 ▼          ▼
Ask User   Extract Constraints
               │
               ▼
       Semantic Retrieval
               │
               ▼
      Rank SHL Assessments
               │
               ▼
      Validate Catalog URLs
               │
               ▼
 Generate Final Recommendation
```

---

# API Endpoints

## Health Check

```
GET /health
```

Response

```json
{
  "status": "ok"
}
```

---

## Chat

```
POST /chat
```

The API is stateless. Every request contains the complete conversation history.

Example request

```json
{
  "messages": [
    {
      "role": "user",
      "content": "I need a Java assessment for entry level developers."
    }
  ]
}
```

Example response

```json
{
  "reply": "Based on your requirements, here are suitable SHL assessments...",
  "recommendations": [
    {
      "name": "Core Java (Entry Level) (New)",
      "url": "https://www.shl.com/products/product-catalog/view/core-java-entry-level-new/",
      "test_type": null
    }
  ],
  "end_of_conversation": true
}
```

---

# Running Locally

Install dependencies

```bash
pip install -r requirements.txt
```

Start the API

```bash
uvicorn app.main:app --reload
```

Interactive API

```
http://127.0.0.1:8000/docs
```

---

# Evaluation

The agent was tested against conversational evaluation traces covering:

- Clarification behaviour
- Recommendation quality
- Mid-conversation refinement
- Assessment comparison
- Prompt injection resistance
- Out-of-scope requests
- Schema validation

---

# Repository Structure

```
app/
    agent.py
    main.py
    models.py

catalog/
    shl_catalog.json

evaluation/
    evaluate.py

requirements.txt
Dockerfile
README.md
```

---

# Design Highlights

- Semantic retrieval over the SHL assessment catalog
- Stateless conversational API
- Catalog-grounded recommendations
- Verified SHL URLs only
- Guardrails against hallucinated links
- Modular architecture for retrieval, ranking and response generation

---

# Deployment

The application is containerized using Docker and deployed on Hugging Face Spaces.

```

---

```
