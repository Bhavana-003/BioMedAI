import os
import requests
import pandas as pd
import streamlit as st

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="BioMedAI | Research Platform",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_URL = os.getenv(
    "API_URL", "http://127.0.0.1:8000"
).rstrip("/")

DJANGO_URL = os.getenv(
    "DJANGO_URL", "http://127.0.0.1:8001/admin/"
)

# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: #e2e8f0;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stMetric"] {
    background-color: #111c30;
    border: 1px solid #263750;
    padding: 20px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: #38bdf8;
}

.stButton > button,
.stFormSubmitButton > button {
    background-color: #0369a1;
    color: white;
    border: 1px solid #0ea5e9;
    border-radius: 9px;
    padding: 10px 20px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #0284c7;
    color: white;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 20px;
}

.stTabs [data-baseweb="tab"] {
    font-size: 17px;
    font-weight: 600;
    padding: 12px;
}

.hero {
    background: linear-gradient(
        120deg, #10233f, #123b4a
    );
    border: 1px solid #284d65;
    padding: 30px;
    border-radius: 18px;
    margin-bottom: 25px;
}

.hero h1 {
    color: #f8fafc;
    font-size: 42px;
    margin-bottom: 8px;
}

.hero p {
    color: #bae6fd;
    font-size: 17px;
}

.section-label {
    color: #38bdf8;
    font-size: 13px;
    letter-spacing: 2px;
    font-weight: 700;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# API COMMUNICATION
# --------------------------------------------------

def api(method, path, **kwargs):
    timeout = kwargs.pop("timeout", 300)

    try:
        response = requests.request(
            method,
            BASE_URL + path,
            timeout=timeout,
            **kwargs
        )
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Cannot connect to FastAPI. "
            "Make sure the backend is running on port 8000."
        )
    except requests.exceptions.Timeout:
        raise RuntimeError(
            "The request timed out. "
            "Check the backend terminal before retrying."
        )

    if not response.ok:
        try:
            body = response.json()
            detail = body.get("detail", body) if isinstance(
                body, dict
            ) else body
        except ValueError:
            detail = response.text

        raise RuntimeError(
            f"HTTP {response.status_code}: {detail}"
        )

    return response.json()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.title("🧬 BioMedAI")
    st.caption("Intelligent Biomedical Research Platform")

    st.divider()

    st.subheader("System status")

    try:
        api("GET", "/health", timeout=5)
        st.success("FastAPI backend connected")
    except Exception:
        st.error("Backend unavailable")

    st.caption(f"API: {BASE_URL}")

    st.divider()

    st.subheader("Technology stack")

    st.markdown("""
    - Python & FastAPI
    - Scikit-learn
    - PyTorch
    - TensorFlow / Keras
    - Django & SQLite
    - LangChain
    - ChromaDB
    - Sentence Transformers
    - Ollama & Qwen 2.5
    - Streamlit
    """)

    st.divider()

    st.subheader("Research Management")
    st.write("Manage biomedical research paper metadata.")
    st.link_button(
        "Open Django Research Portal",
        DJANGO_URL,
        use_container_width=True
    )
    st.caption("Powered by Django ORM and SQLite")
    st.divider()

    st.subheader("About the platform")

    st.write(
        "BioMedAI combines document-grounded AI "
        "research with machine learning experiments "
        "on public biomedical datasets."
    )

    st.warning(
        "Educational research only. "
        "Not intended for clinical diagnosis."
    )

    st.link_button(
        "Open API documentation",
        BASE_URL + "/docs"
    )


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="section-label">
        BIOMEDICAL INTELLIGENCE PLATFORM
    </div>
    <h1>BioMedAI</h1>
    <p>
        Scientific Research Assistant · Retrieval-Augmented
        Generation · Machine Learning Laboratory
    </p>
</div>
""", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Configured ML Models", "4")
c2.metric("Dataset Samples", "569")
c3.metric("Input Features", "30")
c4.metric("Language Model", "Qwen 2.5")

st.divider()

research, ml, management, architecture = st.tabs([
    "📚 Research Assistant",
    "🧠 Model Laboratory",
    "🗂️ Research Management",
    "⚙️ Architecture"
])


# --------------------------------------------------
# RESEARCH ASSISTANT
# --------------------------------------------------

with research:

    st.header("Biomedical Research Assistant")

    st.caption(
        "Upload scientific literature and ask "
        "document-grounded research questions."
    )

    left, right = st.columns([1, 2])

    with left:

        st.subheader("Document workspace")

        file = st.file_uploader(
            "Upload scientific PDF",
            type=["pdf"]
        )

        if file is not None:

            st.caption(
                f"File size: "
                f"{len(file.getvalue()) / 1024:.1f} KB"
            )

        if st.button(
            "Index document",
            disabled=file is None,
            use_container_width=True
        ):
            try:
                with st.spinner(
                    "Extracting text and generating embeddings..."
                ):
                    result = api(
                        "POST",
                        "/documents",
                        files={
                            "file": (
                                file.name,
                                file.getvalue(),
                                "application/pdf"
                            )
                        }
                    )

                st.session_state["indexed_document"] = {
                    "name": file.name,
                    "chunks": result.get("chunks", 0)
                }

                st.session_state.pop(
                    "research_result", None
                )

            except Exception as e:
                st.error(str(e))

        if "indexed_document" in st.session_state:

            doc = st.session_state["indexed_document"]

            st.success("Document indexed successfully")

            st.write(doc["name"])

            st.metric(
                "Indexed chunks",
                doc["chunks"]
            )

        st.info(
            "Documents already indexed through the "
            "backend can also be searched."
        )

    with right:

        st.subheader("Ask a research question")

        q = st.text_area(
            "Research question",
            placeholder=(
                "Which machine learning algorithms "
                "are discussed in this paper?"
            ),
            height=100
        )

        gen = st.checkbox(
            "Generate answer with local Qwen",
            value=True
        )

        if st.button(
            "Search research",
            disabled=not q.strip(),
            use_container_width=True
        ):

            try:
                with st.spinner(
                    "Retrieving passages and preparing answer..."
                ):
                    result = api(
                        "POST",
                        "/ask",
                        json={
                            "question": q,
                            "generate": gen
                        }
                    )

                st.session_state["research_result"] = result
                st.session_state["answered_question"] = q

            except Exception as e:
                st.error(str(e))

        if "research_result" in st.session_state:

            result = st.session_state["research_result"]

            st.divider()

            st.subheader("Research response")

            st.caption(
                st.session_state.get(
                    "answered_question", ""
                )
            )

            st.write(
                result.get("answer", "No answer returned.")
            )

            sources = result.get("sources", [])

            st.subheader("Retrieved source references")

            st.caption(
                f"{len(sources)} relevant passages retrieved"
            )

            for source in sources:

                title = (
                    f"[{source.get('id', '?')}] "
                    f"{source.get('source', 'Document')} "
                    f"— Page {source.get('page', '?')}"
                )

                with st.expander(title):
                    st.write(source.get("text", ""))

            st.caption(
                "Verify generated claims against "
                "the original scientific literature."
            )


# --------------------------------------------------
# MACHINE LEARNING LABORATORY
# --------------------------------------------------

with ml:

    st.header("Machine Learning Laboratory")

    st.info(
        "Models classify public research dataset features, "
        "not patients. Scores are not clinically calibrated."
    )

    st.subheader("Model training and evaluation")

    if st.button("Train and evaluate models"):

        try:
            with st.spinner(
                "Training and evaluating classification models..."
            ):
                metrics = api("GET", "/metrics")

            st.session_state["model_metrics"] = metrics

        except Exception as e:
            st.error(str(e))

    if "model_metrics" in st.session_state:

        df = pd.DataFrame(
            st.session_state["model_metrics"]
        ).T

        cols = st.columns(len(df))

        for col, (name, row) in zip(cols, df.iterrows()):

            col.metric(
                label=name,
                value=f"{float(row['accuracy']):.2%}"
            )

        st.subheader("Evaluation metrics")

        st.dataframe(
            df.style.format("{:.2%}"),
            use_container_width=True
        )

        st.subheader("Model performance comparison")

        chart_df = (
            df.reset_index()
            .rename(columns={"index": "Model"})
            .melt(
                id_vars="Model",
                var_name="Metric",
                value_name="Score"
            )
        )

        chart_df["Score"] = chart_df["Score"] * 100

        import altair as alt

        chart = alt.Chart(chart_df).mark_bar(
            cornerRadiusTopLeft=4,
            cornerRadiusTopRight=4
        ).encode(
            x=alt.X("Model:N", title=None),
            xOffset="Metric:N",
            y=alt.Y(
                "Score:Q",
                title="Performance (%)",
                scale=alt.Scale(domain=[0, 100])
            ),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(
                    domain=[
                        "accuracy",
                        "precision",
                        "recall",
                        "f1"
                    ],
                    range=[
                        "#38bdf8",
                        "#34d399",
                        "#fbbf24",
                        "#a78bfa"
                    ]
                )
            ),
            tooltip=[
                "Model:N",
                "Metric:N",
                alt.Tooltip("Score:Q", format=".2f")
            ]
        ).properties(height=350)

        st.altair_chart(
            chart,
            use_container_width=True
        )

        st.download_button(
            "Download evaluation results",
            data=df.to_csv(),
            file_name="biomedai_model_metrics.csv",
            mime="text/csv"
        )

    st.divider()

    st.subheader("Educational prediction")

    st.caption(
        "Load an example row from the public "
        "Wisconsin Breast Cancer dataset."
    )

    if st.button("Load example dataset row"):

        try:
            st.session_state["sample"] = api(
                "GET", "/sample"
            )

            st.session_state.pop("prediction", None)

        except Exception as e:
            st.error(str(e))

    if "sample" in st.session_state:

        sample = st.session_state["sample"]

        st.success("30 research features loaded")

        with st.form("features"):

            cols = st.columns(3)

            values = [
                cols[i % 3].number_input(
                    name,
                    value=float(value),
                    format="%.6f",
                    key=f"feature_{i}"
                )
                for i, (name, value) in enumerate(
                    zip(
                        sample["names"],
                        sample["values"]
                    )
                )
            ]

            submitted = st.form_submit_button(
                "Run educational prediction",
                use_container_width=True
            )

        if submitted:

            try:
                with st.spinner(
                    "Running classification models..."
                ):
                    st.session_state["prediction"] = api(
                        "POST",
                        "/predict",
                        json={"values": values}
                    )

            except Exception as e:
                st.error(str(e))

    if "prediction" in st.session_state:

        prediction = st.session_state["prediction"]

        scores = prediction.get(
            "malignant_class_scores", {}
        )

        st.subheader("Prediction results")

        if scores:

            cols = st.columns(len(scores))

            for col, (name, score) in zip(
                cols, scores.items()
            ):

                score = float(score)

                with col:

                    st.metric(
                        name,
                        f"{score:.2%}"
                    )

                    st.progress(
                        min(1.0, max(0.0, score))
                    )

                    if score >= 0.5:
                        st.warning(
                            "Predicted class: Malignant"
                        )
                    else:
                        st.success(
                            "Predicted class: Benign"
                        )

            st.caption(
                "Displayed percentages represent "
                "uncalibrated malignant-class scores. "
                "Classification uses a 0.5 threshold."
            )

        st.warning(
            prediction.get(
                "notice",
                "Educational only; not a diagnosis."
            )
        )

        with st.expander("View raw API response"):
            st.json(prediction)


# --------------------------------------------------
# SYSTEM ARCHITECTURE
# --------------------------------------------------

with management:
    st.header("Biomedical Research Management")
    st.write(
        "Use the Django administration portal to create, view, "
        "edit, delete, search and filter research paper metadata."
    )
    st.link_button(
        "Launch Django Research Portal",
        DJANGO_URL,
        use_container_width=True
    )
    st.info(
        "The Django server must be running on port 8001 "
        "for the default local URL. Administrator login is required."
    )
    st.caption(
        "Research metadata is stored in SQLite independently of "
        "the ChromaDB RAG index. Adding a record does not index a PDF."
    )


with architecture:

    st.header("System Architecture")

    st.caption(
        "Overview of the BioMedAI application pipeline"
    )

    st.graphviz_chart("""
    digraph BioMedAI {

        rankdir=TB;

        node [
            shape=box,
            style="rounded,filled",
            fillcolor="#dbeafe",
            fontname="Arial"
        ];

        UI [label="Streamlit Dashboard"];
        API [label="FastAPI REST Backend"];

        PDF [label="Scientific PDF"];
        LC [label="PyPDF + LangChain"];
        EMB [label="Sentence Transformers"];
        DB [label="ChromaDB"];
        LLM [label="Ollama + Qwen 2.5"];

        DATA [label="Wisconsin Dataset"];
        PRE [label="Data Preprocessing"];
        SK [label="Scikit-learn Models"];
        PT [label="PyTorch MLP"];
        TF [label="TensorFlow / Keras MLP"];
        DJ [label="Django Admin Portal"];
        ORM [label="Django ORM / ResearchPaper"];
        SQL [label="SQLite Metadata Database"];
        MET [label="Metrics + Predictions"];

        UI -> API;
        UI -> DJ [label="Navigation link", style=dashed];
        DJ -> ORM;
        ORM -> SQL;

        API -> PDF;
        PDF -> LC;
        LC -> EMB;
        EMB -> DB;
        DB -> LLM;
        LLM -> API;

        API -> DATA;
        DATA -> PRE;
        PRE -> SK;
        PRE -> PT;
        PRE -> TF;
        SK -> MET;
        PT -> MET;
        TF -> MET;
        MET -> API;
    }
    """)

    st.caption("Django metadata storage is separate from the RAG index. TensorFlow predictions use saved model artifacts.")

    st.subheader("REST API endpoints")

    st.table(pd.DataFrame([
        ["GET", "/health", "Backend status"],
        ["GET", "/metrics", "Model evaluation"],
        ["GET", "/sample", "Example dataset row"],
        ["POST", "/predict", "ML classification"],
        ["POST", "/documents", "Document indexing"],
        ["POST", "/ask", "Research question answering"]
    ], columns=["Method", "Endpoint", "Purpose"]))


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "BioMedAI | Intelligent Biomedical Research & "
    "Machine Learning Platform | Educational Prototype"
)

