# SHL Assessment Recommendation Agent

## Overview

This project implements a conversational SHL Assessment Recommendation Agent using FastAPI.

The agent helps users select appropriate SHL assessments by understanding hiring requirements, asking clarification questions when needed, refining recommendations during multi-turn conversations, and comparing assessments from the SHL product catalog.

---

## Features

- FastAPI REST API
- Stateless conversation handling
- Clarification for vague requests
- Assessment recommendation
- Recommendation refinement
- Assessment comparison
- Prompt injection detection
- Out-of-scope detection
- Semantic retrieval using vector search
- Recommendations only from scraped SHL catalog

---

## API

### GET /health

Returns service health.

### POST /chat

Accepts conversation history and returns:

- assistant reply
- assessment recommendations
- end_of_conversation flag

---

## Project Structure

app/
evaluation/
catalog/
vectorstore/

---

## Installation

```bash
pip install -r requirements.txt
```

Run

```bash
uvicorn app.main:app --reload
```

---

## Evaluation

```bash
python evaluation/evaluate.py --base-url http://127.0.0.1:8000
```

---

## Technologies

- Python
- FastAPI
- FAISS
- Sentence Transformers
- HuggingFace
- Pydantic
