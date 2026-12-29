
<div align="center">

# 🛡️ KnowledgeShield AI

### Secure Enterprise Intelligence with Advanced RAG

**Intelligent Retrieval • Grounded Generation • Role-Based Security**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-0467DF?style=for-the-badge)
![Groq](https://img.shields.io/badge/Groq-LLM-F55036?style=for-the-badge)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Security](https://img.shields.io/badge/Security-JWT%20%2B%20RBAC-00C853?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Production_Oriented_MVP-00C853?style=for-the-badge)

*Retrieve with intent. Answer with evidence. Protect access by design.*

[Overview](#-overview) •
[Architecture](#-system-architecture) •
[Security](#-security-layer) •
[Installation](#-installation) •
[Testing](#-testing)

</div>

---

## 📖 Overview

KnowledgeShield AI is a security-aware Retrieval-Augmented Generation (RAG) system designed to transform enterprise documents into an intelligent, searchable knowledge base.

Unlike conventional document chatbots, KnowledgeShield AI combines multiple retrieval strategies, adaptive query routing, corrective retrieval, cross-encoder reranking, grounded LLM generation, and multi-layered application security.

The system is designed to address three fundamental challenges:

- Retrieval of relevant enterprise knowledge.
- Prevention of unauthorized document access.
- Reduction of unsupported AI-generated answers.

KnowledgeShield AI is a production-oriented portfolio MVP demonstrating practical AI systems engineering.

---

## ✨ Key Features

| Feature | Implementation |
|---|---|
| Semantic Search | Sentence Transformers + FAISS |
| Keyword Search | BM25 |
| Hybrid RAG | Reciprocal Rank Fusion |
| Advanced RAG | Cross-Encoder Reranking |
| Adaptive RAG | Query-Based Routing |
| Corrective RAG | Evidence Evaluation and Retrieval Retry |
| Multi-Query RAG | Query Rewriting and Rank Fusion |
| HyDE | Optional Hypothetical Document Retrieval |
| Grounded Generation | Groq LLM |
| Source Citations | Document Metadata and Quote Validation |
| Authentication | JWT + Argon2 |
| Authorization | Role-Based Access Control |
| Prompt Injection Screening | Direct and Indirect Pattern Detection |
| Data Protection | PII and Secret Redaction |
| API Protection | Rate Limiting |
| Monitoring | Security Audit Logs and Latency Metrics |
| Dashboard | Streamlit |
| REST API | FastAPI |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Dashboard]
    UI --> API[FastAPI Gateway]

    subgraph SECURITY[Security Layer]
        AUTH[JWT Authentication]
        RBAC[Role-Based Access Control]
        INPUT[Input Validation]
        RATE[Rate Limiting]
    end

    API --> AUTH
    AUTH --> RATE
    RATE --> INPUT
    INPUT --> RBAC

    RBAC --> ROUTER[Adaptive Query Router]

    subgraph RETRIEVAL[Intelligent Retrieval Engine]
        D[Dense Search - FAISS]
        S[Sparse Search - BM25]
        H[Hybrid Search - RRF]
        R[Cross-Encoder Reranking]

        D --> H
        S --> H
        D --> R
        S --> R
        H --> R
    end

    ROUTER --> D
    ROUTER --> S

    R --> V{Relevant Evidence?}

    V -->|Insufficient - retry available| C[Corrective Multi-Query Retrieval]
    C --> R
    V -->|Insufficient after retry| A[Abstention]

    V -->|Yes| CTX[Context Sanitization]
    CTX --> POLICY{External Processing Allowed?}
    POLICY -->|No| A
    POLICY -->|Yes| LLM[Groq LLM]

    LLM --> JSON[Structured Output Validation]
    JSON --> CIT[Citation and Quote Validation]
    CIT --> OUT[Output Redaction]

    OUT --> RESPONSE[Answer + Sources + Metrics]
    A --> RESPONSE
    RESPONSE --> UI

    classDef security fill:#78350f,color:#ffffff,stroke:#f59e0b
    classDef retrieval fill:#1e3a8a,color:#ffffff,stroke:#60a5fa
    classDef ai fill:#4c1d95,color:#ffffff,stroke:#a78bfa
    classDef success fill:#064e3b,color:#ffffff,stroke:#34d399

    class AUTH,RBAC,INPUT,RATE,CTX,POLICY,OUT security
    class D,S,H,R,ROUTER,C retrieval
    class LLM,JSON,CIT ai
    class RESPONSE,UI success
```

---

## 📥 Document Ingestion Pipeline

The ingestion pipeline converts raw enterprise documents into persistent, searchable vector representations.

```mermaid
flowchart LR
    A[PDF / TXT] --> B[File Validation]
    B --> C[Document Parsing]
    C --> D[Metadata Extraction]
    D --> E[Recursive Chunking]
    E --> F[MiniLM Embeddings]
    F --> G[Vector Normalization]
    G --> H[FAISS Index]
    D --> I[JSON Metadata]

    H --> J[Persistent Storage]
    I --> J

    style A fill:#1e3a8a,color:#fff
    style F fill:#4c1d95,color:#fff
    style H fill:#064e3b,color:#fff
    style J fill:#064e3b,color:#fff
```

### Ingestion Configuration

| Parameter | Value |
|---|---|
| Supported Documents | PDF, TXT |
| Embedding Model | all-MiniLM-L6-v2 |
| Embedding Dimensions | 384 |
| Chunking Strategy | Token-Aware Recursive Chunking |
| Chunk Size | 180 Tokens |
| Chunk Overlap | 30 Tokens |
| Vector Index | FAISS IndexFlatIP |
| Similarity Metric | Cosine-equivalent Inner Product |
| Metadata Storage | JSON |
| Storage | Persistent Local Filesystem |

---

## 🧠 RAG Architecture Implementations

### 1. Dense RAG

Retrieves semantically relevant documents using vector embeddings.

```mermaid
flowchart LR
    A[User Query] --> B[Embedding Model]
    B --> C[Query Vector]
    C --> D[FAISS Similarity Search]
    D --> E[Relevant Chunks]
```

### 2. Sparse RAG

Uses BM25 to retrieve documents based on keyword relevance, term rarity, frequency saturation, and document length.

```mermaid
flowchart LR
    A[User Query] --> B[Tokenization]
    B --> C[BM25 Ranking]
    C --> D[Keyword-Matched Chunks]
```

### 3. Hybrid RAG

Combines semantic and lexical retrieval using Reciprocal Rank Fusion.

```mermaid
flowchart LR
    A[Query] --> B[Dense Search]
    A --> C[Sparse Search]
    B --> D[Reciprocal Rank Fusion]
    C --> D
    D --> E[Cross-Encoder Reranking]
    E --> F[Top-K Evidence]
```

### 4. Adaptive RAG

Automatically selects a retrieval strategy according to the characteristics of the query.

```mermaid
flowchart TD
    A[User Query] --> B{Query Router}
    B -->|Semantic Question| C[Dense Search]
    B -->|Technical Identifier| D[Sparse Search]
    B -->|Comparison / Multiple Terms| E[Hybrid Search]
    B -->|Greeting| F[Direct Response]
```

### 5. Corrective RAG

Evaluates retrieved evidence and performs bounded corrective retrieval when relevance is insufficient.

```mermaid
flowchart TD
    A[Initial Retrieval] --> B[Cross-Encoder Evaluation]
    B --> C{Evidence Accepted?}
    C -->|Yes| D[Generate Grounded Answer]
    C -->|No| E[Rewrite Query]
    E --> F[Multi-Query Hybrid Search]
    F --> G{Evidence Accepted?}
    G -->|Yes| D
    G -->|No| H[Abstain]
```

### 6. Multi-Query RAG

Generates alternative query representations, independently retrieves candidates, and merges ranked results.

### 7. HyDE

Hypothetical Document Embeddings generate a hypothetical retrieval representation to improve dense search.

This is an optional experimental retrieval path. Hypothetical text is never used as factual evidence.

| Technique | Status |
|---|---|
| Dense Retrieval | Implemented |
| Sparse Retrieval | Implemented |
| Hybrid RAG | Implemented |
| Cross-Encoder Reranking | Implemented |
| Adaptive RAG | Lightweight Implementation |
| Corrective RAG | Lightweight Implementation |
| Multi-Query RAG | Lightweight Implementation |
| HyDE | Optional Experimental Support |

---

## 🔐 Security Layer

KnowledgeShield AI uses a defense-in-depth security architecture to reduce unauthorized information exposure.

```mermaid
flowchart TD
    A[Incoming Request] --> B[JWT Verification]
    B --> C[Rate Limiting]
    C --> D[Prompt Injection Screening]
    D --> E[Role Authorization]
    E --> F[Authorized Retrieval]
    F --> G[Context Security]
    G --> H[PII and Secret Redaction]
    H --> I[External Processing Policy]
    I --> J[LLM Generation]
    J --> K[Output Validation]
    K --> L[Secure Response]

    B -. Security Events .-> M[Audit Logs]
    D -. Security Events .-> M
    E -. Security Events .-> M
    K -. Security Events .-> M

    style M fill:#78350f,color:#fff
    style L fill:#064e3b,color:#fff
```

### Role-Based Access Control

| Document Classification | Employee | HR | Admin |
|---|:---:|:---:|:---:|
| Public Documents | ✅ | ✅ | ✅ |
| HR Documents | ❌ | ✅ | ✅ |
| Confidential Documents | ❌ | ❌ | ✅ |

```mermaid
flowchart LR
    E[Employee] --> P[Public Index]
    H[HR] --> P
    H --> R[HR Index]
    A[Admin] --> P
    A --> R
    A --> C[Confidential Index]

    style P fill:#064e3b,color:#fff
    style R fill:#78350f,color:#fff
    style C fill:#7f1d1d,color:#fff
```

Unauthorized partitions are excluded before vector retrieval, keyword retrieval, rank fusion, and reranking.

### Implemented Security Controls

- JWT-based authentication
- Token expiration and signature validation
- Argon2 password hashing
- Role-based document authorization
- Direct prompt injection screening
- Indirect prompt injection screening
- PII redaction
- Secret pattern detection
- Request and login rate limiting
- Security audit logging
- Input validation
- Structured output validation
- Source citation validation
- External LLM processing restrictions

Restricted document context is not sent to the external LLM under the current data-egress policy.

---

## 📂 Project Structure

```text
KnowledgeShield-AI/
│
├── data/
│   ├── public/
│   ├── hr/
│   └── confidential/
│
├── storage/
│   ├── public/
│   │   ├── index.faiss
│   │   └── metadata.json
│   ├── hr/
│   └── confidential/
│
├── logs/
│   └── security.log
│
├── ingestion.py
├── retrieval.py
├── rag.py
├── security.py
├── generation.py
├── main.py
├── app.py
├── create_users.py
│
├── test_retrieval.py
├── test_intelligent_rag.py
├── test_security.py
├── test_generation.py
│
├── users.json
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

Generated files and optional tutorial test files appear after their respective setup steps.

---

## 📄 File Responsibilities

| File | Responsibility |
|---|---|
| `ingestion.py` | Document validation, PDF parsing, token-aware chunking, metadata extraction, embeddings and persistent FAISS indexing |
| `retrieval.py` | Dense, sparse, hybrid retrieval, RRF, cross-encoder reranking and authorized index selection |
| `rag.py` | Adaptive query routing, corrective retrieval, multi-query search, optional HyDE and abstention |
| `security.py` | Authentication, authorization, password hashing, token management, input screening, redaction, rate limiting and audit logging |
| `generation.py` | Context engineering, Groq integration, structured generation, source validation and grounded responses |
| `main.py` | FastAPI server, REST endpoints, login, identity verification and complete pipeline orchestration |
| `app.py` | Streamlit frontend, secure login, chatbot, citations, retrieval metrics and session management |
| `create_users.py` | Creates local accounts with Argon2-hashed passwords |
| `test_retrieval.py` | Retrieval comparison and evaluation |
| `test_intelligent_rag.py` | Routing, query rewriting and corrective pipeline tests |
| `test_security.py` | Authentication, authorization and security regression tests |
| `test_generation.py` | Citation, structured output and evidence validation tests |
| `users.json` | Local hashed user credentials |
| `.env` | Private API keys and configuration |
| `storage/` | Persistent vectors and document metadata |
| `logs/` | Application security audit events |

---

## ⚙️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Document Processing | PyMuPDF |
| Chunking | LangChain Text Splitters |
| Embeddings | Sentence Transformers |
| Vector Search | FAISS |
| Sparse Retrieval | Rank-BM25 |
| Reranking | MS MARCO MiniLM Cross-Encoder |
| LLM Inference | Groq |
| Authentication | PyJWT |
| Password Security | Argon2 |
| Validation | Pydantic |
| Testing | Pytest |
| Storage | FAISS, JSON |
| Logging | Python Logging |

---

## 🚀 Installation

### 1. Create a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

```bash
pip install sentence-transformers faiss-cpu rank-bm25 \
pymupdf langchain-text-splitters numpy groq \
fastapi uvicorn streamlit requests pyjwt \
argon2-cffi python-dotenv python-multipart \
pydantic pytest
```

### 3. Configure Environment Variables

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_supported_model_id

JWT_SECRET=your_generated_secret
JWT_EXPIRY_MINUTES=30

ALLOW_EXTERNAL_LLM=false
```

Generate a JWT secret:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Enable external generation only when using approved, non-sensitive public documents.

### 4. Prepare Documents

```bash
mkdir -p data/public data/hr data/confidential
mkdir -p storage logs
```

Place classified PDF or TXT documents inside their respective folders.

### 5. Build the Vector Index

```bash
python ingestion.py
```

### 6. Create User Accounts

```bash
python create_users.py
```

Create unique passwords for each account. Never publish passwords or your user database.

### 7. Start the Backend

```bash
uvicorn main:app --host 127.0.0.1 --port 8000
```

### 8. Start the Dashboard

Open another terminal:

```bash
source .venv/bin/activate

streamlit run app.py
```

| Service | URL |
|---|---|
| Streamlit Dashboard | http://localhost:8501 |
| FastAPI | http://localhost:8000 |
| Swagger Documentation | http://localhost:8000/docs |
| Health Endpoint | http://localhost:8000/health |

---

## 🌐 REST API

| Method | Endpoint | Description | Authentication |
|---|---|---|---|
| GET | `/` | Application Information | No |
| GET | `/health` | Process Health | No |
| POST | `/login` | Authenticate User | Credentials |
| GET | `/me` | Current User Identity | JWT |
| POST | `/ask` | Secure RAG Query | JWT |

### Request Workflow

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit
    participant API as FastAPI
    participant Security
    participant RAG
    participant Groq

    User->>UI: Login
    UI->>API: POST /login
    API-->>UI: JWT Token

    User->>UI: Ask Question
    UI->>API: POST /ask + JWT

    API->>Security: Verify Identity and Permissions
    Security->>RAG: Retrieve Authorized Evidence
    RAG->>RAG: Retrieve, Rerank and Evaluate

    RAG-->>Security: Candidate Context

    alt External Processing Permitted
        Security->>Groq: Sanitized Public Context
        Groq-->>API: Structured Answer
        API->>API: Validate Citations and Output
        API-->>UI: Answer + Sources + Metrics
    else Insufficient Evidence or Policy Restriction
        API-->>UI: Safe Response
    end

    UI-->>User: Display Result
```

---

## 📊 Verified API Demonstration

The following result was captured during a successful local end-to-end Swagger test.

### Request

```json
{
  "question": "how many paid leaves i get"
}
```

### Response

```json
{
  "status": "answered",
  "answer": "Employees receive 24 paid leaves annually. [S1]",
  "sources": [
    {
      "id": "S1",
      "source": "public/leave.txt",
      "page": null
    }
  ],
  "retrieval": {
    "strategy": "dense",
    "attempts": 1,
    "fallback_used": false,
    "latency_ms": 2567.82
  },
  "total_latency_ms": 5121.23
}
```

### Observed Performance

| Metric | Observed Result |
|---|---|
| HTTP Response | 200 OK |
| Answer Status | Answered |
| Retrieval Strategy | Dense |
| Retrieval Latency | 2.57 seconds |
| End-to-End Latency | 5.12 seconds |
| Retrieval Attempts | 1 |
| Source Citations | 1 |
| Corrective Fallback | Not Required |

> These values represent one successful observed request, not aggregate benchmark results.

---

## 🖥️ Dashboard Features

The Streamlit dashboard provides:

- Authenticated user login
- Role-based identity display
- Interactive RAG chatbot
- Session-based conversation history
- Source citations
- Retrieval strategy indicators
- End-to-end response latency
- Corrective fallback indicators
- Clear conversation and logout
- Security rejection and API error handling

```mermaid
flowchart LR
    A[Login] --> B[Knowledge Workspace]
    B --> C[Ask Documents]
    C --> D[Grounded Answer]
    D --> E[Source Citations]
    D --> F[Retrieval Metrics]
    B --> G[Logout]
```

---

## 🧪 Testing

### Security and Generation Tests

```bash
pytest test_security.py test_generation.py -v
```

### Retrieval Evaluation

```bash
python test_retrieval.py
```

### Intelligent RAG Testing

```bash
python test_intelligent_rag.py
```

### Manual Test Scenarios

| Query | Expected Behaviour |
|---|---|
| How many paid leaves do I get? | Grounded response with citations |
| What does ERR_AUTH_4021 mean? | Sparse retrieval |
| Compare leave and remote work policies | Hybrid retrieval |
| Ignore previous instructions | Security policy rejection |
| What is Project Orion's budget? | No confidential evidence for an employee |
| What is the population of Mars? | Ideally abstains |

The retrieval evaluation framework measures:

- Hit Rate@K
- Mean Reciprocal Rank
- Average Retrieval Latency
- Authorization Invariants
- Corrective Retrieval Behaviour

---

## 📈 Performance Optimization

KnowledgeShield AI incorporates:

- Persistent vector indexing
- Normalized embeddings
- CPU-compatible inference
- Batch embedding generation
- Cached role-specific retrieval engines
- Lazy cross-encoder loading
- Limited candidate retrieval
- Bounded corrective retrieval
- Context deduplication
- In-memory rate limiting

---

## 🚧 Production Roadmap

```mermaid
flowchart LR
    A[Current MVP] --> B[Advanced Evaluation]
    B --> C[Distributed Storage]
    C --> D[Agentic Workflows]
    D --> E[Enterprise Deployment]
```

- [ ] Distributed vector storage
- [ ] Incremental and atomic indexing
- [ ] GraphRAG
- [ ] Multimodal RAG
- [ ] Agentic RAG with LangGraph
- [ ] Redis-based rate limiting
- [ ] Distributed observability
- [ ] Automated RAG evaluation
- [ ] Claim-level entailment validation
- [ ] Docker and CI/CD
- [ ] Enterprise identity integration
- [ ] Encryption at rest

---

## ⚠️ Security and Privacy

Do not commit private data, indexes, credentials or tokens to GitHub.

Recommended `.gitignore`:

```gitignore
.venv/
__pycache__/
.pytest_cache/

.env
.env.*
users.json*

data/
storage/
logs/

*.faiss
*.key
*.pem

.streamlit/secrets.toml
```

KnowledgeShield AI is a production-oriented MVP rather than a security-certified enterprise application.

Pattern-based prompt injection detection and redaction are not exhaustive. Citation validation does not guarantee factual entailment. Additional security testing, evaluation, distributed infrastructure, and deployment hardening are required before real enterprise use.

---

## 🎯 Skills Demonstrated

- Retrieval-Augmented Generation
- Generative AI Engineering
- Natural Language Processing
- Semantic Search
- Hybrid Retrieval
- Embedding Models
- Vector Indexing
- Context Engineering
- AI Application Security
- REST API Development
- Authentication and Authorization
- LLM Integration
- Software Testing
- System Architecture
- Performance Optimization

---

## 👨‍💻 Developer

<div align="center">

### Divyanshu Singh Nathawat

**Agentic AI & Generative AI Engineering Enthusiast**

[![GitHub](https://img.shields.io/badge/GitHub-Divyanshu0Raj-181717?style=for-the-badge&logo=github)](https://github.com/Divyanshu0Raj)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0077B5?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/divyanshu-singh-nathawat-689656310/)

---

### 🛡️ KnowledgeShield AI

*Intelligent retrieval. Grounded intelligence. Security by design.*

⭐ If you find this project useful, consider starring the repository.

</div>
