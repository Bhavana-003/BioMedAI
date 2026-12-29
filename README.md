
# 🧬 BioMedAI

### Intelligent Biomedical Research & Machine Learning Platform

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-orange)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![Tests](https://img.shields.io/badge/Tests-2_Passed-brightgreen)

## Overview

BioMedAI is an intelligent biomedical research platform
that integrates Retrieval-Augmented Generation (RAG),
Large Language Models (LLMs), Machine Learning and
Deep Learning into a unified research workspace.

The platform enables users to analyze scientific PDF
documents, perform semantic search, generate
document-grounded answers using a local LLM, and
evaluate classification models on public biomedical data.

## Key Features

### Biomedical Research Assistant

- Scientific PDF ingestion and text extraction
- Document chunking using LangChain
- Semantic embeddings using Sentence Transformers
- Vector storage and retrieval using ChromaDB
- Retrieval-Augmented Generation (RAG)
- Local Qwen 2.5 LLM through Ollama
- Source references with document page numbers
- Semantic retrieval without LLM generation

### Machine Learning Laboratory

- Wisconsin Diagnostic Breast Cancer dataset
- 569 samples and 30 numerical input features
- Data preprocessing and feature scaling
- Stratified 80/20 train-test split
- Logistic Regression classifier
- Random Forest classifier
- PyTorch Multi-Layer Perceptron (MLP)
- Interactive model performance comparison
- Educational classification predictions
- CSV export of evaluation metrics

### Application Features

- FastAPI REST backend
- Interactive Streamlit dashboard
- Backend connection monitoring
- Interactive performance visualizations
- System architecture visualization
- Swagger API documentation
- Automated ML tests using pytest
- Docker configuration

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| Data Processing | NumPy, Pandas |
| RAG Framework | LangChain |
| Vector Database | ChromaDB |
| Embeddings | Sentence Transformers |
| Language Model | Qwen 2.5 (1.5B) |
| LLM Runtime | Ollama |
| PDF Processing | PyPDF |
| Visualization | Altair |
| Testing | Pytest |
| Containerization | Docker |

## System Architecture

```mermaid
flowchart TD
    A[Streamlit Dashboard] --> B[FastAPI Backend]

    B --> C[Research Assistant]
    B --> D[ML Laboratory]

    C --> E[PDF Text Extraction]
    E --> F[LangChain Chunking]
    F --> G[Sentence Transformers]
    G --> H[ChromaDB Vector Store]

    C --> I[Research Query]
    I --> J[Semantic Retrieval]
    H --> J
    J --> K[Retrieved Context]
    K --> L[Ollama / Qwen 2.5]
    L --> M[Answer and Source References]

    D --> N[Wisconsin Dataset]
    N --> O[Data Preprocessing]
    O --> P[Logistic Regression]
    O --> Q[Random Forest]
    O --> R[PyTorch MLP]

    P --> S[Evaluation and Predictions]
    Q --> S
    R --> S

    M --> A
    S --> A
```

## Model Performance

The following results were observed during local testing.

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 96.49% | 97.50% | 92.86% | 95.12% |
| Random Forest | 97.37% | 100% | 92.86% | 96.30% |
| PyTorch MLP | 97.37% | 100% | 92.86% | 96.30% |

Random Forest and PyTorch MLP achieved the joint
highest observed accuracy of 97.37%.

Metrics are calculated at runtime. Results may vary
depending on training conditions.

These results are not evidence of clinical validity.

## REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Backend health status |
| GET | /metrics | Model training and evaluation |
| GET | /sample | Example dataset features |
| POST | /predict | Educational classification |
| POST | /documents | PDF document indexing |
| POST | /ask | Research question answering |

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
cd BioMedAI
```

### 2. Create a Virtual Environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

### 4. Configure Ollama

Install Ollama from:

https://ollama.com/download

Download the language model:

```powershell
ollama pull qwen2.5:1.5b
```

Keep Ollama running during LLM generation.

### 5. Start the FastAPI Backend

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

API documentation:

http://127.0.0.1:8000/docs

### 6. Start the Streamlit Dashboard

Open another terminal and activate the same
virtual environment.

```powershell
python -m streamlit run dashboard.py
```

Open:

http://localhost:8501

## Testing

Run automated tests:

```powershell
python -m pytest tests -v
```

Observed local test results:

- test_models: PASSED
- test_invalid: PASSED
- Total: 2 passed

The RAG pipeline and dashboard were also tested manually
using a scientific research PDF.

## Docker

Optional containerized setup:

```bash
docker compose up --build
```

Ollama must be accessible from the containers.
Host binding may require configuration.

Docker deployment has not yet been validated.

## Limitations

- Educational research prototype, not a medical device.
- No external clinical validation.
- Prediction scores are not clinically calibrated.
- Local single-user application without authentication.
- Do not upload patient or confidential records.
- Models are cached in memory rather than saved to disk.
- RAG retrieves the top four similar passages without
  a relevance threshold.
- Generated answers may contain inaccuracies.
- Scanned PDFs without extractable text are not supported.
- Verify generated answers against original sources.
- TensorFlow and Django are not part of this MVP.

## Future Enhancements

- PubMed research literature integration
- Biomedical-specific embedding models
- Hybrid keyword and semantic search
- RAG evaluation framework
- Persistent model storage
- User authentication
- Cloud deployment
- Continuous integration and automated API testing

## Author

**Bhavana Nagandla**

Computer Science and Engineering  
National Institute of Technology Andhra Pradesh

## Disclaimer

BioMedAI is intended exclusively for educational
and research demonstration purposes. It must not
be used for medical diagnosis or treatment decisions.

## Application Screenshots

### Main Dashboard
![Dashboard](screenshots/dashboard.png)

### Biomedical Research Assistant
![Research Assistant](screenshots/research-assistant.png)

### Machine Learning Model Evaluation
![Model Evaluation](screenshots/model-evaluation.png)

### Classification Input Interface
![Input Features](screenshots/prediction-input.png)

### Model Prediction Results
![Prediction Results](screenshots/prediction.png)

### System Architecture
![Architecture](screenshots/architecture.png)
