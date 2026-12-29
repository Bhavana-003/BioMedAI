
# 🧬 BioMedAI

### Intelligent Biomedical Research & Machine Learning Platform

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-orange)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![Django](https://img.shields.io/badge/Django-Research_Management-darkgreen)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Database-purple)
![Ollama](https://img.shields.io/badge/Ollama-Qwen_2.5-black)
![Tests](https://img.shields.io/badge/ML_Tests-2_Passed-brightgreen)

## 📌 Overview

BioMedAI is an intelligent biomedical research platform that integrates Retrieval-Augmented Generation (RAG), Large Language Models (LLMs), Machine Learning, Deep Learning, REST APIs and research metadata management into a unified research workspace.

The platform enables users to analyze scientific PDF documents, perform semantic search, generate document-grounded answers using a local LLM, evaluate classification models on public biomedical data and manage scientific research metadata through an authenticated Django administration portal.

BioMedAI demonstrates the practical application of modern AI/ML frameworks, backend engineering, database management and interactive data visualization.

![Main Dashboard](screenshots/dashboard.png)

## 🎯 Project Objectives

- Develop an AI-powered biomedical research assistant.
- Implement document-grounded question answering using RAG.
- Compare traditional machine learning and deep learning models.
- Integrate PyTorch and TensorFlow within a single ML platform.
- Develop REST APIs for model evaluation and inference.
- Implement research metadata management using Django.
- Provide an interactive and user-friendly research dashboard.
- Demonstrate responsible AI practices and model limitations.

## 🚀 Key Features

### 1. Biomedical Research Assistant

- Scientific PDF ingestion and text extraction using PyPDF.
- Document chunking using LangChain.
- Semantic embeddings using Sentence Transformers.
- Vector storage and retrieval using ChromaDB.
- Retrieval-Augmented Generation (RAG).
- Local Qwen 2.5 LLM through Ollama.
- Document-grounded research question answering.
- Retrieved source passages with document page references.
- Semantic retrieval without LLM generation.
- PDF indexing status and error handling.

![Research Assistant](screenshots/research-assistant.png)

### 2. Machine Learning Laboratory

The ML laboratory implements and compares four classification models:

1. Logistic Regression
2. Random Forest
3. PyTorch Multi-Layer Perceptron (MLP)
4. TensorFlow/Keras Multi-Layer Perceptron (MLP)

Features include:

- Wisconsin Diagnostic Breast Cancer dataset.
- 569 samples and 30 numerical input features.
- Data preprocessing and feature scaling.
- Stratified 80/20 train-test split.
- Model training and evaluation.
- Accuracy, precision, recall and F1-score.
- Interactive model performance comparison.
- Educational classification predictions.
- CSV export of evaluation metrics.
- Persistent TensorFlow model artifacts.

![Model Evaluation](screenshots/model-evaluation.png)

### 3. TensorFlow and PyTorch Deep Learning

BioMedAI demonstrates neural network implementation using two major deep learning frameworks.

#### PyTorch

- Fully connected neural network.
- ReLU activation.
- Binary classification.
- Adam optimizer.
- Training and inference through the FastAPI backend.

#### TensorFlow / Keras

- Sequential neural network architecture.
- Dense hidden layers.
- ReLU activation.
- Dropout regularization.
- Sigmoid output activation.
- Adam optimizer.
- Binary cross-entropy loss.
- Persistent Keras model storage.
- Saved feature preprocessing scaler.
- Integration with FastAPI through a configurable Python subprocess.

TensorFlow can run in a separate Python environment to isolate framework dependencies.

### 4. Educational Classification Predictions

Users can load an example dataset row, inspect its 30 numerical features and obtain classification scores from all four models.

The dashboard displays:

- Individual model prediction scores.
- Predicted benign or malignant class.
- Visual score indicators.
- Raw API response.
- Educational usage disclaimer.

The displayed scores are not clinically calibrated probabilities.

![Prediction Results](screenshots/prediction.png)

### 5. Django Research Management System

A separate Django administration module provides research paper metadata management.

Features include:

- Administrator authentication.
- User and group management.
- Research paper creation.
- Research record viewing and editing.
- Research record deletion.
- Search functionality.
- Category-based filtering.
- Publication-year filtering.
- Research paper metadata storage.
- Django ORM.
- SQLite database persistence.
- Navigation from the main Streamlit dashboard.

Research metadata is stored independently of the ChromaDB RAG index. Adding a Django research record does not automatically index a PDF.

![Research Management](screenshots/research-management.png)

![Django Administration](screenshots/django-portal.png)

### 6. Application Features

- FastAPI REST backend.
- Interactive Streamlit dashboard.
- Backend connection monitoring.
- Interactive performance visualizations.
- System architecture visualization.
- Swagger API documentation.
- Automated ML tests using Pytest.
- Separate Python environments for framework compatibility.
- Docker configuration for further deployment development.

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Artificial Intelligence | AI/ML, LLM, RAG |
| Backend API | FastAPI, Uvicorn |
| Research Administration | Django |
| Frontend | Streamlit |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch, TensorFlow, Keras |
| Data Processing | NumPy, Pandas |
| RAG Framework | LangChain |
| Vector Database | ChromaDB |
| Embeddings | Sentence Transformers |
| Language Model | Qwen 2.5 (1.5B) |
| LLM Runtime | Ollama |
| PDF Processing | PyPDF |
| Relational Database | SQLite |
| Object Relational Mapping | Django ORM |
| Visualization | Altair, Graphviz |
| Model Persistence | Keras, Joblib |
| Testing | Pytest |
| Containerization | Docker |
| Version Control | Git, GitHub |

## 🏗️ System Architecture

![System Architecture](screenshots/architecture.png)

```mermaid
flowchart TD
    A[Streamlit Dashboard] --> B[FastAPI Backend]
    A -. Navigation Link .-> DJ[Django Admin Portal]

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
    K --> M

    D --> N[Wisconsin Dataset]
    N --> O[Data Preprocessing]

    O --> P[Logistic Regression]
    O --> Q[Random Forest]
    O --> R[PyTorch MLP]
    O --> T[TensorFlow Keras MLP]

    T --> TA[Saved Model and Scaler]

    P --> S[Evaluation and Predictions]
    Q --> S
    R --> S
    TA --> S

    M --> A
    S --> A

    DJ --> ORM[Django ORM]
    ORM --> DB[SQLite Metadata Database]
```

### Application Services

| Service | Port | Responsibility |
|---|---:|---|
| Streamlit | 8501 | Interactive research dashboard |
| FastAPI | 8000 | ML inference and RAG APIs |
| Django | 8001 | Research metadata administration |
| Ollama | 11434 | Local LLM inference |

## 📊 Dataset and Methodology

The machine learning laboratory uses the Wisconsin Diagnostic Breast Cancer dataset available through Scikit-learn.

| Dataset Property | Value |
|---|---|
| Total Samples | 569 |
| Numerical Input Features | 30 |
| Classification Type | Binary Classification |
| Target Classes | Benign, Malignant |
| Training Split | 80% |
| Testing Split | 20% |
| Random Seed | 42 |
| Positive Class | Malignant |

### ML Workflow

1. Load the public biomedical dataset.
2. Prepare input features and target labels.
3. Perform stratified train-test splitting.
4. Fit feature scaling on training data only.
5. Train machine learning and deep learning models.
6. Evaluate models on the held-out test dataset.
7. Calculate performance metrics.
8. Display results through the Streamlit dashboard.
9. Generate educational classification predictions.

## 📈 Model Performance

The following results were observed during local testing.

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 96.49% | 97.50% | 92.86% | 95.12% |
| Random Forest | 97.37% | 100.00% | 92.86% | 96.30% |
| PyTorch MLP | 97.37% | 100.00% | 92.86% | 96.30% |
| TensorFlow MLP | 97.37% | 100.00% | 92.86% | 96.30% |

Random Forest, PyTorch MLP and TensorFlow MLP achieved the joint highest observed accuracy of 97.37%.

![Model Performance Comparison](screenshots/model-comparison.png)

### Evaluation Notes

- Results are based on a single stratified held-out test split.
- Feature scaling is fitted using training data only.
- Malignant samples are treated as the positive class.
- Scikit-learn and PyTorch models are trained and cached in memory.
- TensorFlow evaluation metrics are loaded from saved artifacts.
- Results may vary when models are retrained under different conditions.
- These results are not evidence of clinical effectiveness.

## 🤖 RAG Pipeline

The research assistant follows a Retrieval-Augmented Generation workflow:

1. Upload a scientific research PDF.
2. Extract text and page metadata using PyPDF.
3. Divide extracted text into manageable chunks.
4. Generate semantic embeddings using Sentence Transformers.
5. Store embeddings in ChromaDB.
6. Accept a natural-language research question.
7. Retrieve the four most similar document passages.
8. Provide retrieved context to the local Qwen LLM.
9. Generate a research response.
10. Display retrieved document references and page numbers.

Users can also perform semantic retrieval without generating an LLM response.

Generated answers should always be verified against the original scientific literature.

## 🔌 REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Backend health status |
| GET | `/metrics` | Model evaluation metrics |
| GET | `/sample` | Example dataset features |
| POST | `/predict` | Educational classification scores |
| POST | `/documents` | Scientific PDF indexing |
| POST | `/ask` | Research question answering |

### Interactive API Documentation

FastAPI Swagger UI:

http://127.0.0.1:8000/docs

### Example Health Response

```json
{
  "status": "ok"
}
```

## 📁 Project Structure

```text
BioMedAI/
├── app/
│   ├── main.py
│   ├── ml.py
│   ├── rag.py
│   ├── tensorflow_model.py
│   └── tensorflow_predict.py
│
├── model_artifacts/
│   ├── tensorflow_model.keras
│   ├── tensorflow_scaler.joblib
│   └── tensorflow_metrics.json
│
├── research_management/
│   ├── manage.py
│   ├── papers/
│   │   ├── migrations/
│   │   ├── admin.py
│   │   ├── apps.py
│   │   ├── models.py
│   │   ├── tests.py
│   │   └── views.py
│   └── research_portal/
│       ├── settings.py
│       ├── urls.py
│       ├── asgi.py
│       └── wsgi.py
│
├── screenshots/
│   ├── dashboard.png
│   ├── research-assistant.png
│   ├── model-evaluation.png
│   ├── model-comparison.png
│   ├── prediction.png
│   ├── research-management.png
│   ├── django-portal.png
│   └── architecture.png
│
├── tests/
│   └── test_ml.py
│
├── dashboard.py
├── requirements.txt
├── requirements-extra.txt
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Ollama
- Sufficient disk space for ML dependencies
- Internet connection for initial dependency and model downloads

The following setup instructions use Windows PowerShell.

### 1. Clone the Repository

```powershell
git clone https://github.com/Bhavana-003/BioMedAI.git
cd BioMedAI
```

### 2. Create the Main Virtual Environment

```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process RemoteSigned
& ".\.venv\Scripts\Activate.ps1"
```

### 3. Install Main Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

### 4. Create the TensorFlow and Django Environment

A separate Python environment is used to isolate TensorFlow and Django dependencies.

```powershell
py -3.11 -m venv .venv-extra
& ".\.venv-extra\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv-extra\Scripts\python.exe" -m pip install -r requirements-extra.txt
```

If disk space is limited, create the additional environment on another drive and adjust the interpreter path accordingly.

### 5. Configure Ollama

Download and install Ollama:

https://ollama.com/download

Download the Qwen language model:

```powershell
ollama pull qwen2.5:1.5b
```

Verify the installed model:

```powershell
ollama list
```

Ensure Ollama is running before generating research answers.

### 6. TensorFlow Model Artifacts

The repository includes the trained TensorFlow model, preprocessing scaler and evaluation metrics.

```text
model_artifacts/
├── tensorflow_model.keras
├── tensorflow_scaler.joblib
└── tensorflow_metrics.json
```

To regenerate these artifacts from the public dataset:

```powershell
& ".\.venv-extra\Scripts\python.exe" -m app.tensorflow_model
```

Only load model and Joblib artifacts from trusted sources.

## ▶️ Running the Application

Open three separate terminals in the project root.

Keep all three terminals running while using BioMedAI.

### Terminal 1 — FastAPI Backend

```powershell
& ".\.venv\Scripts\Activate.ps1"

$env:TF_PYTHON = (Resolve-Path ".\.venv-extra\Scripts\python.exe").Path

python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Backend health check:

http://127.0.0.1:8000/health

API documentation:

http://127.0.0.1:8000/docs

### Terminal 2 — Streamlit Dashboard

```powershell
& ".\.venv\Scripts\Activate.ps1"

python -m streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501
```

Open the dashboard:

http://127.0.0.1:8501

### Terminal 3 — Django Research Portal

```powershell
& ".\.venv-extra\Scripts\Activate.ps1"

cd research_management

python manage.py migrate
```

Create an administrator account during the initial setup:

```powershell
python manage.py createsuperuser
```

Start the Django development server:

```powershell
python manage.py runserver 127.0.0.1:8001
```

Open the research administration portal:

http://127.0.0.1:8001/admin/

The Django portal can also be opened through the Research Management tab in the Streamlit dashboard.

### Application URLs

| Application | URL |
|---|---|
| BioMedAI Dashboard | http://127.0.0.1:8501 |
| FastAPI Health Check | http://127.0.0.1:8000/health |
| Swagger API Documentation | http://127.0.0.1:8000/docs |
| Django Research Portal | http://127.0.0.1:8001/admin/ |

## 📖 How to Use BioMedAI

### Research Assistant

1. Open the Streamlit dashboard.
2. Select the Research Assistant tab.
3. Upload a scientific PDF.
4. Click Index Document.
5. Enter a research question.
6. Enable local Qwen answer generation if required.
7. Click Search Research.
8. Review the generated response and retrieved sources.

### Model Laboratory

1. Select the Model Laboratory tab.
2. Click Train and Evaluate Models.
3. Review the four model accuracy scores.
4. Compare precision, recall and F1-score.
5. Inspect the performance comparison chart.
6. Load an example dataset row.
7. Run an educational prediction.
8. Compare classification scores from all four models.

### Research Management

1. Select the Research Management tab.
2. Click Launch Django Research Portal.
3. Log in using your administrator account.
4. Open Research Papers.
5. Create, view or update research metadata.
6. Use the available search, filtering and deletion controls.

## 🧪 Testing and Validation

### Automated Machine Learning Tests

From the project root:

```powershell
& ".\.venv\Scripts\Activate.ps1"

$env:TF_PYTHON = (Resolve-Path ".\.venv-extra\Scripts\python.exe").Path

python -m pytest tests -v
```

### Observed Test Results

```text
tests/test_ml.py::test_models PASSED
tests/test_ml.py::test_invalid PASSED

2 passed in 43.46s
```

The automated tests validate:

- Availability of all four ML models.
- Accuracy, precision, recall and F1-score values.
- Valid numerical evaluation metrics.
- Prediction availability for all four models.
- Prediction score ranges.
- Invalid input handling.

### Django Validation

```powershell
& ".\.venv-extra\Scripts\Activate.ps1"

cd research_management

python manage.py check
```

Observed result:

```text
System check identified no issues (0 silenced).
```

### Manual Testing

| Functionality | Status |
|---|---|
| FastAPI Health Check | Passed |
| Streamlit Dashboard | Passed |
| Logistic Regression Evaluation | Passed |
| Random Forest Evaluation | Passed |
| PyTorch Evaluation | Passed |
| TensorFlow Evaluation | Passed |
| Four Model Predictions | Passed |
| Scientific PDF Indexing | Passed |
| Semantic Document Retrieval | Passed |
| Local Qwen Answer Generation | Passed |
| Retrieved Source References | Passed |
| Django Database Migrations | Passed |
| Django Administrator Login | Passed |
| Research Record Creation | Passed |
| Research Record Update | Passed |
| Streamlit-Django Navigation | Passed |
| Django Search, Filter and Delete | Further verification required |
| Automated ML Tests | 2 Passed |

## 🐳 Docker

The repository includes a Dockerfile and Docker Compose configuration from the original application.

The upgraded TensorFlow and Django multi-service container deployment has not yet been validated.

Ollama must be accessible from the relevant application containers when containerized LLM inference is configured.

For the current version, the three-terminal local setup is recommended.

## 🔐 Security and Responsible AI

- Django uses built-in administrator authentication.
- The local SQLite database is excluded from Git.
- Local environment files and virtual environments are excluded from Git.
- The Django secret key can be supplied through the DJANGO_SECRET_KEY environment variable.
- A temporary secret key is generated for local development when no environment variable is provided.
- FastAPI is intended for local development and does not implement production authentication.
- Do not upload confidential research documents or patient records.
- Only load trusted serialized model artifacts.
- Verify generated AI responses against original sources.

## ⚠️ Limitations

- Educational research prototype, not a medical device.
- No external clinical validation.
- Prediction scores are not clinically calibrated.
- Model evaluation uses a single held-out test split.
- RAG retrieves the top four similar passages without a relevance threshold.
- Generated LLM answers may contain inaccuracies.
- Scanned PDFs without extractable text are not supported.
- Django metadata and ChromaDB document storage are independent.
- Django and FastAPI do not share an authentication system.
- TensorFlow inference requires the configured environment and saved artifacts.
- TensorFlow inference may be slower because it uses a separate Python subprocess.
- Fresh-clone installation has not been independently verified.
- Upgraded Docker deployment has not been validated.
- Automated Django CRUD and end-to-end API tests remain future work.

## 🔮 Future Enhancements

- PubMed research literature integration.
- Biomedical-specific embedding models.
- Hybrid keyword and semantic search.
- Advanced RAG evaluation framework.
- Retrieval relevance thresholds.
- Research metadata and document index synchronization.
- Automated Django CRUD testing.
- Automated API integration testing.
- Cross-validation and hyperparameter optimization.
- Model calibration and explainable AI.
- Additional biomedical datasets.
- Production authentication and authorization.
- Unified model persistence.
- Continuous integration and deployment.
- Cloud deployment and scalable infrastructure.

## 📸 Application Screenshots

### Main Dashboard

![Dashboard](screenshots/dashboard.png)

### Biomedical Research Assistant

![Research Assistant](screenshots/research-assistant.png)

### Machine Learning Model Evaluation

![Model Evaluation](screenshots/model-evaluation.png)

### Model Performance Comparison

![Model Comparison](screenshots/model-comparison.png)

### Educational Classification Results

![Prediction Results](screenshots/prediction.png)

### Research Management Integration

![Research Management](screenshots/research-management.png)

### Django Research Administration

![Django Portal](screenshots/django-portal.png)

### System Architecture

![Architecture](screenshots/architecture.png)

## 📚 Resources

- Scikit-learn: https://scikit-learn.org/
- PyTorch: https://pytorch.org/
- TensorFlow: https://www.tensorflow.org/
- FastAPI: https://fastapi.tiangolo.com/
- Django: https://www.djangoproject.com/
- LangChain: https://www.langchain.com/
- ChromaDB: https://www.trychroma.com/
- Streamlit: https://streamlit.io/
- Ollama: https://ollama.com/

## 👩‍💻 Author

**Nagandla Bhavana**

B.Tech — Computer Science and Engineering

National Institute of Technology Andhra Pradesh

GitHub: https://github.com/Bhavana-003

Project Repository: https://github.com/Bhavana-003/BioMedAI

## Disclaimer

BioMedAI is developed exclusively for educational, research and software engineering demonstration purposes.

It is not a medical device, clinical decision support system or substitute for professional medical advice. It must not be used for medical diagnosis or treatment decisions.

