---
title: SHL Assessment Agent
emoji: 🏢
colorFrom: pink
colorTo: purple
sdk: docker
pinned: false
---

# SHL Assessment Agent

An agentic Retrieval-Augmented Generation (RAG) system that recommends the most relevant SHL assessments from the official SHL Product Catalog through a conversational FastAPI API.

The system understands hiring requirements, asks clarification questions when needed, updates recommendations as user requirements change, compares assessments using catalog information, and returns only verified SHL catalog URLs.

---

# 🚀 Live Demo

### Hugging Face Space

https://jyoti-90-shl-assessment-agent.hf.space

### API Documentation (Swagger)

https://jyoti-90-shl-assessment-agent.hf.space/docs

### Health Endpoint

https://jyoti-90-shl-assessment-agent.hf.space/health

> If the Space is sleeping, the first request may take 20–60 seconds to start.

---

# Features

- Conversational SHL assessment recommendation
- Semantic search over the complete SHL catalog
- Multi-turn stateless conversations
- Clarification for ambiguous requests
- Recommendation refinement when requirements change
- Assessment comparison using catalog metadata
- Prompt injection protection
- Out-of-scope request handling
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
                              |   Retrieval Engine       |
                              | ChromaDB + MiniLM        |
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
| LLM             | Google Gemini                          |
| Embedding Model | sentence-transformers/all-MiniLM-L6-v2 |
| Vector Database | ChromaDB                               |
| Retrieval       | LangChain Retriever                    |
| Validation      | Pydantic v2                            |
| Deployment      | Docker + Hugging Face Spaces           |

---

# Retrieval Pipeline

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
Generate Embedding
               │
               ▼
ChromaDB Semantic Search
               │
               ▼
Rank Retrieved Assessments
               │
               ▼
Validate Catalog URLs
               │
               ▼
Generate Grounded Response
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
  "end_of_conversation": false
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

Swagger Documentation

```
http://127.0.0.1:8000/docs
```

---

# Evaluation

The agent was evaluated using conversational transcripts covering:

- Clarification behaviour
- Recommendation quality
- Recommendation refinement
- Assessment comparison
- Prompt injection resistance
- Out-of-scope handling
- Schema validation
- URL validation
- Recall@10

Run evaluation

```bash
python evaluation/evaluate.py
```

The evaluator automatically:

- Parses sample conversations
- Sends requests to the running API
- Validates response schema
- Computes Recall@10
- Verifies recommendation count (1–10)
- Validates SHL catalog URLs
- Generates CSV and JSON reports

---

# Repository Structure

```text
app/
│── agent.py
│── retriever.py
│── prompts.py
│── models.py
│── main.py

data/
│── catalog.json
│── chroma_db/

evaluation/
│── evaluate.py
│── sample_conversations.zip

requirements.txt
Dockerfile
README.md
```

---

# Safety Features

- Prompt injection detection
- Out-of-scope request rejection
- Catalog-grounded recommendations
- URL verification
- Hallucination prevention
- Structured response validation

---

# Design Highlights

- Semantic retrieval over the SHL assessment catalog
- Stateless conversational API
- Catalog-grounded recommendations
- Verified SHL URLs only
- Modular retrieval and ranking pipeline
- Easily extensible architecture

---

# Deployment

The application is containerized using Docker and deployed on Hugging Face Spaces.

Production URL

```
https://jyoti-90-shl-assessment-agent.hf.space
```

---

# License

This project was developed as part of the SHL AI Engineer Assessment.
