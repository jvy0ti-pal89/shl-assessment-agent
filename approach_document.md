# SHL Assessment Agent – Approach Document

## Overview

The objective was to build a conversational SHL Assessment Recommendation Agent that can understand hiring requirements, retrieve relevant assessments from the complete SHL catalog, ask clarification questions when needed, refine recommendations as requirements change, compare assessments, and remain strictly within the SHL assessment domain.

The application is implemented as a stateless FastAPI service with two endpoints:

- **GET /health** – Readiness endpoint
- **POST /chat** – Stateless conversational endpoint

Each request contains the full conversation history, allowing the agent to reconstruct context without maintaining server-side session state.

---

# System Design

The solution follows a Retrieval-Augmented Generation (RAG) architecture.

```
User
   │
   ▼
FastAPI API
   │
   ▼
Conversation Controller
   │
   ├── Safety Checks
   ├── Clarification Logic
   ├── Constraint Extraction
   ├── Comparison Handler
   └── Recommendation Engine
                │
                ▼
         Chroma Vector Store
                │
                ▼
      SHL Catalog Embeddings
                │
                ▼
      URL Validation Layer
                │
                ▼
      Structured API Response
```

The agent first analyzes the user's intent before deciding whether additional clarification is required or whether sufficient information exists to retrieve recommendations.

---

# Retrieval Setup

The complete SHL product catalog was scraped and converted into structured JSON.

Each assessment includes metadata such as:

- Assessment name
- URL
- Description
- Job levels
- Languages
- Assessment type
- Skills
- Duration
- Remote testing support

The catalog is embedded using the **sentence-transformers/all-MiniLM-L6-v2** embedding model.

Embeddings are stored inside **ChromaDB**, enabling semantic similarity search rather than keyword matching.

For every recommendation request, the agent retrieves the most relevant catalog entries and ranks them according to the extracted hiring constraints.

---

# Prompt Design

Instead of using a single static prompt, the conversation is divided into multiple decision stages.

The agent performs the following sequence:

1. Detect prompt injection attempts.
2. Reject out-of-scope requests.
3. Detect comparison queries.
4. Extract hiring constraints from conversation history.
5. Ask clarification questions when information is insufficient.
6. Retrieve relevant assessments.
7. Generate grounded recommendations.
8. Validate returned URLs against the original catalog.

This keeps recommendations grounded in catalog data while reducing hallucinations.

---

# Recommendation Strategy

Recommendations are generated only after enough information has been collected.

The agent supports:

- Job role recommendations
- Skill-based recommendations
- Experience-level filtering
- Mid-conversation refinement
- Assessment comparison

Returned recommendations always contain:

- Assessment name
- Official SHL catalog URL
- Assessment type (when available)

A URL validation step ensures every returned link originates from the scraped SHL catalog.

---

# Safety Measures

Several guardrails were implemented.

- Prompt injection detection
- Out-of-scope request rejection
- Catalog-only recommendations
- URL validation
- Pydantic response validation
- Stateless conversation handling

These safeguards ensure schema compliance and prevent unsupported recommendations.

---

# Evaluation

Evaluation consisted of both automated replay testing and manual verification.

The replay evaluation was used to verify:

- Clarification behavior
- Recommendation quality
- Recommendation refinement
- Comparison handling
- Response schema compliance
- Safety behavior

Additional manual tests were performed using the FastAPI Swagger interface to validate multi-turn conversations and edge cases.

---

# Challenges and Improvements

Several implementation issues were encountered during development.

- Conversation history initially mixed turns across different conversations, which was corrected by maintaining history per conversation.
- URL validation errors occurred due to inconsistent catalog field names (`link` vs `url`). The metadata conversion layer was updated to support both formats.
- Comparison detection initially failed because the helper method was incorrectly placed inside another function. Refactoring resolved the issue.
- Response validation errors were fixed by ensuring all returned recommendations contained valid URLs before constructing the API response.

These iterations improved robustness and reduced runtime errors during evaluation.

---

# AI Assistance

AI tools were used during development for:

- Debugging Python errors
- Refactoring helper functions
- Improving prompt structure

All implementation, testing, debugging, integration, and final verification were completed manually.

---

# Future Improvements

Given additional time, the following enhancements would be implemented:

- Learning-to-rank for improved recommendation ordering
- Hybrid retrieval combining semantic and keyword search
- Metadata-aware reranking
- Expanded comparison explanations
- Comprehensive automated unit and integration testing
- Larger evaluation benchmark with additional conversation traces

---

The final solution provides a production-ready conversational SHL assessment recommendation service with semantic retrieval, catalog-grounded responses, multi-turn refinement, comparison support, and strict adherence to the required API schema.
