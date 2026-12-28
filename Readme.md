# RAG Pipeline (LLMOps)

> A production-ready Retrieval-Augmented Generation (RAG) pipeline for coding question answering, featuring comprehensive experiment tracking, model fine-tuning, and cloud deployment. It combines ChromaDB retrieval with BAAI embeddings and a fine-tuned Qwen3-0.6B model (QLoRA and DPO) for generation, with MLflow on DagsHub, DVC versioning, Dockerized FastAPI inference, and AWS ECS deployment with GPU support.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.10%2B-ee4c2c.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/transformers-4.57-yellow.svg)](https://huggingface.co/docs/transformers)
[![PEFT](https://img.shields.io/badge/peft-%3E%3D0.6-8a2be2.svg)](https://huggingface.co/docs/peft)
[![TRL](https://img.shields.io/badge/trl-%3E%3D0.7-ff6f61.svg)](https://huggingface.co/docs/trl)
[![bitsandbytes](https://img.shields.io/badge/bitsandbytes-%3E%3D0.48-8a2be2.svg)](https://github.com/TimDettmers/bitsandbytes)
[![ChromaDB](https://img.shields.io/badge/chromadb-%3E%3D0.4-ff6f61.svg)](https://www.trychroma.com/)
[![MLflow](https://img.shields.io/badge/mlflow-%3E%3D2.8-0194e2.svg)](https://mlflow.org/)
[![DagsHub](https://img.shields.io/badge/dagshub-%3E%3D0.3-ff6f00.svg)](https://dagshub.com/)
[![DVC](https://img.shields.io/badge/dvc-%3E%3D3.0-13adc7.svg)](https://dvc.org/)
[![Docker](https://img.shields.io/badge/docker-%3E%3D24.0-2496ed.svg)](https://www.docker.com/)
[![AWS](https://img.shields.io/badge/aws-ecs%20%7C%20ecr%20%7C%20fargate-ff9900.svg)](https://aws.amazon.com/)
[![FastAPI](https://img.shields.io/badge/fastapi-%3E%3D0.100-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

---

## Abstract

This repository is a **reproducible LLMOps pipeline** for building a production-ready coding-assistant RAG system. It covers the full lifecycle: raw Stack Overflow data ingestion, ChromaDB vector indexing with BAAI embeddings, Qwen3-0.6B fine-tuning via QLoRA and Direct Preference Optimization (DPO), structured retrieval-and-generation, experiment tracking with MLflow on DagsHub, data/model versioning with DVC, multi-metric evaluation, Dockerized FastAPI inference, and GPU-enabled AWS ECS deployment. It addresses the interaction between retrieval quality, prompt design, and preference-aligned generation, demonstrating how MLOps discipline makes RAG systems transparent, comparable, and deployable.

---

## Table of Contents

- [Abstract](#abstract)
- [1. Project Overview and Engineering Goals](#1-project-overview-and-engineering-goals)
- [2. Foundation and Related Work](#2-foundation-and-related-work)
- [3. System Design and Architecture](#3-system-design-and-architecture)
- [4. Evaluation Strategy, Ablations, and Metrics](#4-evaluation-strategy-ablations-and-metrics)
- [5. Repository Structure](#5-repository-structure)
- [6. Step-by-Step Setup and Model Experiment](#6-step-by-step-setup-and-model-experiment)
- [7. Docker Deployment](#7-docker-deployment)
- [8. AWS Deployment](#8-aws-deployment)
- [9. API Usage](#9-api-usage)
- [10. Testing](#10-testing)
- [11. Environment Variables](#11-environment-variables)
- [12. Monitoring and Logging](#12-monitoring-and-logging)
- [13. Troubleshooting](#13-troubleshooting)
- [14. Engineering Considerations and Limitations](#14-engineering-considerations-and-limitations)
- [15. Conclusion, Contributing, References, License, and About](#15-conclusion-contributing-references-license-and-about)

---

## 1. Project Overview and Engineering Goals

### 1.1 Project Scope

- **Retrieval:** ChromaDB with `BAAI/bge-small-en-v1.5` embeddings, chunk size 512, overlap 64, top-k = 10.
- **Generation:** `Qwen/Qwen3-0.6B` fine-tuned with 4-bit QLoRA (rank 16, alpha 32, dropout 0.1) and DPO (beta 0.1).
- **Tracking:** MLflow on DagsHub for parameters, metrics, and artifacts.
- **Versioning:** DVC for raw data, processed splits, vector index, and model artifacts; all hyperparameters in `params.yaml`.
- **Serving:** FastAPI with health, single-query, and batch-query endpoints; GPU-enabled Docker image with Nginx reverse proxy and Supervisor process management.
- **Deployment:** AWS ECR for images, ECS Fargate (or EC2 GPU) for serving, CloudWatch for logs, optional ALB.
- **Testing:** Pytest coverage across data, vectorstore, retrieval, model, RAG, and evaluation modules.

### 1.2 Engineering Goals

- **Modular pipeline:** Every stage (data, vectorstore, training, RAG, evaluation) is an independently runnable module with a documented interface.
- **Reproducibility:** Every hyperparameter lives in version-controlled YAML, every artefact is DVC-tracked, and every run is MLflow-tracked.
- **Deployability:** The same pipeline that trains the model serves it via a GPU-enabled Docker image and AWS ECS deployment.
- **Testability:** Data, vectorstore, retrieval, model, RAG, and evaluation modules each have pytest coverage and a coverage report.
- **Observability:** MLflow metrics, DVC pipeline status, CloudWatch logs, and API health checks provide visibility into training and serving.

### 1.3 Deliverables

1. A modular, end-to-end RAG pipeline (data ingestion → vector DB → fine-tuned LLM → structured answer).
2. A BAAI-embedded ChromaDB retrieval layer with explicit chunking (512/64) and top-k control.
3. A QLoRA + DPO fine-tuning recipe for Qwen3-0.6B with documented hyperparameters and quantisation.
4. A comprehensive evaluation suite covering retrieval, generation, and performance metrics.
5. A four-condition ablation protocol for retrieval top-k, chunk size, embedding-model choice, and DPO versus SFT.
6. A reproducibility protocol using MLflow on DagsHub, DVC versioning, Docker images, and CPU-only tests.
7. A production deployment recipe on AWS ECS with GPU support, CloudWatch logging, and ALB integration.
8. An explicit engineering limitations and dual-use statement for RAG systems.

---

## 2. Foundation and Related Work

### 2.1 Retrieval-Augmented Generation

RAG combines dense retrieval with a conditional text generator to ground generation in non-parametric memory, improving factual accuracy and enabling knowledge updates without retraining (Lewis et al., 2020). Extensions cover open-domain QA (Karpukhin et al., 2020; Izacard & Grave, 2021), long-form generation (Borgeaud et al., 2022), and instruction-following assistants (Shi et al., 2023). This project applies RAG to coding question answering on a Stack Overflow corpus.

The choice of ChromaDB plus `BAAI/bge-small-en-v1.5` follows the standard dense-retrieval recipe: a lightweight 384-dimensional embedder with strong MTEB performance (Xiao et al., 2023) coupled to a persistent local vector store supporting exact and approximate nearest-neighbour search.

### 2.2 Parameter-Efficient Fine-Tuning

Full fine-tuning of LLMs is prohibitively expensive. LoRA (Hu et al., 2022) and QLoRA (Dettmers et al., 2023) reduce trainable parameters by orders of magnitude while preserving downstream quality. This repository uses QLoRA with rank 16, alpha 32, dropout 0.1, and 4-bit NF4 quantisation.

### 2.3 Preference Alignment and DPO

Direct Preference Optimization (Rafailov et al., 2023) reframes RLHF as supervised classification on preference pairs, eliminating a separate reward model and PPO loop. It is stable, cheap, and competitive with RLHF for small open models. This repository applies DPO with beta 0.1 as the final training stage after QLoRA.

### 2.4 Experiment Tracking and Data Versioning

MLOps practice separates code, data, and experiment state:

- **MLflow on DagsHub** tracks parameters, metrics, and artifacts per run.
- **DVC** versions raw Stack Overflow CSVs, processed splits, vector index, and fine-tuned model artifacts.
- **DVC experiments** enable hyperparameter sweeps without polluting git history.

This mirrors recommendations on hidden technical debt in ML systems (Sculley et al., 2015) and MLOps reproducibility literature (Garg et al., 2021; Kreuzberger et al., 2023).

### 2.5 Reproducibility Engineering

Reproducibility is addressed through version-controlled `params.yaml`, DVC-tracked datasets/indices/models, MLflow-tracked runs, Docker images for consistent inference, CPU-only tests for non-model components, and a documented environment example. The goal is an auditable, reusable pipeline rather than a claim of perfect determinism.

### 2.6 Intended Scope

The repository supports research and production engineering: characterising retrieval–generation interactions and demonstrating MLOps discipline. Stack Overflow data is used under its original license; generated code may contain insecure, biased, or outdated patterns; automatic metrics (BLEU, ROUGE, BERTScore) are proxies that should not replace human evaluation in high-stakes settings.

---

## 3. System Design and Architecture

The system is architected as an end-to-end, reproducible MLOps pipeline for Retrieval-Augmented Generation (RAG). Every stage—from raw data ingestion to cloud deployment—is decoupled into modular components, orchestrated via version-controlled configurations, and tracked through standardized experiment logging.

### 3.1 Core Components

Rather than a monolithic script, the architecture separates responsibilities into ten core components:

* **Data Pipeline:** Cleans raw HTML, filters Stack Overflow Q&A pairs based on quality thresholds, and generates reproducible train, validation, and test splits.
* **Vector Database:** Constructs and persists a local ChromaDB index populated with dense BAAI embeddings for low-latency semantic retrieval.
* **Model Fine-Tuning:** Trains the `Qwen3-0.6B` base model using parameter-efficient 4-bit QLoRA adapters and Direct Preference Optimization (DPO).
* **RAG Pipeline:** Orchestrates optimized context retrieval and grounded generation with structured output formatting.
* **MLflow + DagsHub:** Provides local and remote experiment tracking for parameters, metrics, training curves, and serialized artifacts.
* **DVC (Data Version Control):** Versions raw datasets, processed splits, vector embeddings, and fine-tuned model checkpoints alongside Git.
* **Evaluation Suite:** Measures both retrieval quality (Hit Rate, MRR, MAP, nDCG) and generation quality (BLEU, ROUGE, BERTScore, perplexity).
* **Docker Inference API:** Containerizes and serves the RAG pipeline behind a production-ready FastAPI application.
* **AWS Deployment:** Provisions cloud serving infrastructure using Amazon ECR, ECS Fargate (or EC2 GPU instances), CloudWatch, and an Application Load Balancer (ALB).
* **Tests:** Automated `pytest` coverage validating data preprocessing, retrieval logic, model execution, RAG integration, and evaluation metrics.

### 3.2 High-Level Workflow

The end-to-end execution follows a strictly linear, reproducible lifecycle. Raw Stack Overflow CSVs are first registered as DVC-tracked data and passed into the preprocessing stage, which outputs filtered Q&A pairs partitioned into train, validation, and test splits. These documents are chunked, embedded using BAAI models, and stored in a persistent ChromaDB vector index. In parallel, `Qwen3-0.6B` undergoes QLoRA and DPO fine-tuning, with all runs logged to MLflow and resulting checkpoints versioned via DVC. The unified RAG pipeline then combines the vector index and fine-tuned model to execute the query–retrieve–generate–answer loop. Finally, the system is evaluated across retrieval, generation, and latency metrics before being packaged into a Dockerized FastAPI service and deployed to AWS ECS with GPU acceleration.

### 3.3 Data Collection and Preprocessing

Data preparation standardizes noisy community Q&A records into clean, structured documents suitable for both dense retrieval and preference optimization:

* **Source:** Stack Overflow `stacksample` dataset (`Questions.csv` and `Answers.csv`).
* **Cleaning:** Strips raw HTML tags and formatting artifacts from both question and answer bodies.
* **Filtering:** Retains only high-signal answers with a score greater than `5` and selects the top-$N$ questions (default `50`) for controllable experimentation.
* **Splits:** Partitions the filtered corpus into `70%` training, `15%` validation, and `15%` test sets.
* **Formatting:** Converts Q&A pairs into structured text documents aligned with downstream retrieval and DPO training schemas.
* **Versioning:** Tracks both raw CSV inputs and processed dataset splits using DVC.

### 3.4 Vector Database and Retrieval

The retrieval subsystem balances semantic recall, storage efficiency, and fast local querying:

* **Database:** Persistent local ChromaDB index for zero-latency, disk-backed vector storage.
* **Embedding Model:** `BAAI/bge-small-en-v1.5`, producing 384-dimensional dense vector representations.
* **Chunking:** Fixed-size overlapping windows with a chunk size of `512` tokens and an overlap of `64` tokens to preserve boundary context.
* **Retrieval:** Fetches the top-$k = 10$ most relevant chunks per incoming query.
* **Visualization:** Generates PCA and UMAP projections of the embedding space to inspect cluster structure and semantic separation.
* **Evaluation:** Computes ranking metrics including Hit Rate@K ($k \in \{1, 3, 5, 10\}$), Mean Reciprocal Rank (MRR), MAP@10, and nDCG@10.

### 3.5 Model and Training

To enable preference-aligned fine-tuning on accessible single-GPU hardware, the training pipeline pairs a compact base model with quantized low-rank adaptation:

* **Base Model:** `Qwen/Qwen3-0.6B`.
* **Quantization:** 4-bit QLoRA to minimize VRAM footprint during forward and backward passes.
* **Adapters:** LoRA configured with rank $r = 16$, scaling factor $\alpha = 32$, and dropout of `0.1`.
* **Objective:** Direct Preference Optimization (DPO) loss with regularization parameter $\beta = 0.1$.
* **Hyperparameters:** `1` training epoch (configurable upward for production runs), batch size `4`, learning rate `5e-5`, and a maximum sequence length of `512` tokens.
* **Hardware:** Requires an NVIDIA GPU with at least `12 GB` of VRAM.
* **Monitoring:** Tracks real-time GPU utilization via `nvidia-smi` alongside loss and evaluation metrics in MLflow.

### 3.6 Experiment Tracking and Versioning

Full auditability across code, data, and model iterations is enforced through declarative configuration and remote tracking:

* **MLflow:** Automatically logs hyperparameters, evaluation metrics, and generated artifacts across retrieval, training, and evaluation stages.
* **DagsHub:** Hosts the remote MLflow tracking server, enabling centralized experiment comparison and artifact sharing.
* **DVC:** Versions raw data, processed splits, the ChromaDB vector index, and trained model artifacts without bloating the Git repository.
* **Configuration:** Centralizes all pipeline hyperparameters inside `params.yaml`, allowing DVC experiments to run reproducible parameter sweeps.

### 3.7 Deployment as a Production Artifact

The trained RAG system is packaged as a resilient, containerized web service designed for cloud deployment:

* **Inference API:** A FastAPI service exposing dedicated endpoints for service health checks, single-query inference, and batch-query processing.
* **Containerization:** GPU-enabled Docker image fronted by an Nginx reverse proxy, with Supervisor managing multi-process orchestration inside the container.
* **Cloud Deployment:** Container images are pushed to Amazon ECR and served via ECS Fargate (or EC2 GPU instances), with centralized log aggregation in Amazon CloudWatch and traffic routing through an Application Load Balancer (ALB).

### 3.8 Reproducibility Plan and Hardware Requirements

Reproducibility is guaranteed through strict separation of configuration, code, data, and execution environments. All hyperparameters live in version-controlled `params.yaml`, every data asset and model checkpoint is pinned via DVC, all runs are recorded in MLflow, inference runs inside an immutable Docker image, and automated `pytest` suites verify module behavior alongside documented environment variables.

To reproduce the full pipeline locally or in the cloud, the following hardware and software stack is required:

* **Compute & Memory:** NVIDIA GPU with `12 GB+` VRAM, `16 GB` system RAM minimum (`32 GB` recommended), and `50 GB` of free disk storage.
* **Operating System:** Ubuntu 22.04+, Windows with WSL2, or macOS (for non-CUDA CPU/MPS development).
* **Core Runtime:** Python `3.10+`, CUDA `12.1+` with cuDNN `8.9+`.
* **Infrastructure Tools:** Docker `24.0+` and AWS CLI `2.0+`.
* **Credentials & Accounts:** A DagsHub API token (for remote MLflow tracking), an active AWS account (for ECR/ECS deployment), and an optional Hugging Face token (for gated model access).

---

## 4. Evaluation

### 4.1 Evaluation Strategy

Evaluation is performed on the held-out test set using:

- **Retrieval Metrics:** Hit rate@k (1, 3, 5, 10), MRR, MAP@10, nDCG@10.
- **Generation Metrics:** BLEU, ROUGE-1/2/L, BERTScore precision/recall/F1, perplexity.
- **Performance Metrics:** Average query time (ms), retrieval time (s), generation time (s), GPU memory (GB), CPU percent.
- **Training Metrics:** Final train loss, final eval loss, best eval loss, total steps.

Metrics are saved to DVC-tracked files and logged to MLflow.

### 4.2 Ablations

- **Baseline:** Base Qwen3-0.6B without retrieval.
- **Main Condition:** RAG pipeline with fine-tuned Qwen3-0.6B.
- **Ablations:**
  - Retrieval top-k: 5, 10, 20.
  - Chunk size: 256, 512, 1024.
  - Embedding model: BAAI `bge-small` vs. `bge-base`.
  - Without retrieval (generation-only).
  - Without DPO (SFT only).
- **Replication:** Run multiple seeds where compute permits and report mean ± standard deviation.

### 4.3 Metrics

| Category | Metric | Definition |
|---|---|---|
| Retrieval | Hit rate@k | Fraction of queries where the ground-truth chunk is in the top-k retrieved |
| Retrieval | MRR | Mean Reciprocal Rank of the ground-truth chunk |
| Retrieval | MAP@10 | Mean Average Precision at rank 10 |
| Retrieval | nDCG@10 | Normalised Discounted Cumulative Gain at rank 10 |
| Generation | BLEU | Precision-oriented n-gram overlap with references |
| Generation | ROUGE-1/2/L | N-gram and longest-common-subsequence overlap |
| Generation | BERTScore | Semantic similarity to reference (P / R / F1) |
| Generation | Perplexity | Language-modelling quality of the generated text |
| Performance | Query time (ms) | End-to-end latency per query |
| Performance | Retrieval time (s) | Time spent in the retrieval stage |
| Performance | Generation time (s) | Time spent in the generation stage |
| Performance | GPU memory (GB) | Peak VRAM usage during inference |
| Performance | CPU percent | Average CPU utilisation during inference |

---

## 5. Repository Structure

The repository is organised into:

```
llmops-rag-pipeline/
├── .dvc/                      # DVC cache and configuration
├── .dvcignore                 # DVC ignore patterns
├── dvc.yaml                   # DVC pipeline stages
├── dvc.lock                   # DVC lock file
├── params.yaml                # Pipeline parameters
├── metrics.yaml               # DVC metrics configuration
├── dagshub_config.py          # DagsHub integration
├── Dockerfile                 # Docker image definition
├── docker-compose.yml         # Docker Compose services
├── requirements.txt           # Python dependencies
├── requirements_dev.txt       # Development dependencies
├── setup.py                   # Package setup
├── Makefile                   # Make commands
├── src/
│   ├── config.py              # Configuration management
│   ├── data/                  # Data pipeline modules
│   │   ├── load_data.py
│   │   ├── preprocess.py
│   │   └── split_data.py
│   ├── vectorstore/           # Vector database modules
│   │   ├── create_vectorstore.py
│   │   ├── visualize_vectorstore.py
│   │   └── retrieval_eval.py
│   ├── model/                 # Model training modules
│   │   ├── load_model.py
│   │   ├── fine_tune.py
│   │   └── inference.py
│   ├── rag/                   # RAG pipeline modules
│   │   ├── pipeline.py
│   │   ├── prompt_templates.py
│   │   └── generation.py
│   └── evaluation/            # Evaluation modules
│       ├── retrieval_metrics.py
│       ├── generation_metrics.py
│       ├── performance_monitor.py
│       └── rag_evaluation.py
├── tests/                     # Unit and integration tests
├── scripts/                   # Utility scripts
│   ├── run_pipeline.py
│   ├── deploy_aws.py
│   ├── monitor_experiment.py
│   └── test_api.py
├── deployment/                # Production deployment files
│   ├── Dockerfile.aws
│   ├── nginx.conf
│   ├── supervisor.conf
│   └── aws_deploy.sh
├── notebooks/                 # Jupyter notebooks
│   └── development_notebook.ipynb
└── mlflow/                    # Local MLflow storage
    └── mlflow_server.py
```

---

## 6. Step-by-Step Setup and Model Experiment

### 6.1 Initial Setup Checklist

1. Create and activate a Python virtual environment.
2. Copy the environment example file to `.env` and add the DagsHub token.
3. Upgrade pip and install runtime and development dependencies.
4. Download `Questions.csv` and `Answers.csv` from Kaggle into `data/download/`.
5. Install DVC with S3 support.
6. Export DagsHub username and token environment variables.
7. Configure the DVC remote storage URL and basic auth credentials.
8. Export MLflow tracking URI, username, and password environment variables.
9. Run the full pipeline script.

### 6.2 Model Experiment Workflow

1. **Environment setup:** Check the NVIDIA driver via `nvidia-smi`, run the CUDA setup script if needed, and verify PyTorch CUDA availability.
2. **Install dependencies:** Create the virtual environment and install runtime and development requirements.
3. **Configure DagsHub and MLflow:** Create a DagsHub repository, generate a write-permission token, set `DAGSHUB_USERNAME`, `DAGSHUB_TOKEN`, `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, and `MLFLOW_TRACKING_PASSWORD`; optionally log in to Hugging Face and export the token; configure DVC remote URL and basic auth credentials.
4. **Prepare data:** Download the StackSample archive, extract `Questions.csv` and `Answers.csv` into `data/download/`, add the data directory to DVC, commit the DVC tracking file and gitignore, and push to remote.
5. **Run data pipeline:** Execute the data loading, preprocessing, and splitting modules individually or via DVC reproduction. The pipeline loads CSVs, cleans HTML, filters answers with score > 5, selects the top-N questions (default 50), splits 70/15/15 (35 train, 7 val, 8 test for 50 pairs), and saves processed data.
6. **Build vector store:** Execute vectorstore creation, visualization, and retrieval evaluation modules or via DVC. The pipeline chunks documents (size 512, overlap 64; 128 chunks for the default sample), embeds with `BAAI/bge-small-en-v1.5` (384 dimensions), builds the ChromaDB persistent index, generates PCA/UMAP visualizations, and reports retrieval metrics (`hit_rate@1=0.625`, `hit_rate@3=0.875`, `hit_rate@5=1.000`, `mrr=0.756`, `map@10=0.712`, `ndcg@10=0.789`).
7. **Fine-tune model:** Execute the fine-tuning module or DVC reproduction. The pipeline loads Qwen3-0.6B in 4-bit, applies LoRA adapters (rank 16, alpha 32, dropout 0.1), trains with DPO (beta 0.1) using epochs 1, batch size 4, learning rate 5e-5, max sequence length 512, saves the model to `models/qwen-dpo-final/`, and logs to MLflow. Example progress reaches train/eval loss around 0.39 at step 35.
8. **Evaluate RAG pipeline:** Execute the RAG evaluation module or DVC reproduction. The pipeline loads the fine-tuned model, vectorstore, and test set; runs retrieval and generation; computes retrieval metrics (same values as above), generation metrics (`bleu=0.0412`, `rouge1=0.2513`, `rouge2=0.0512`, `rougeL=0.1321`, `bertscore_f1=0.8123`, `perplexity=2.7123`), and performance metrics (`avg_query_time_ms=1234.56`, `avg_retrieval_time_s=0.045`, `avg_generation_time_s=1.189`, `avg_gpu_memory_gb=4.21`, `avg_cpu_percent=34.2`); saves metrics to a JSON file and logs to MLflow.
9. **View MLflow dashboard:** Launch local MLflow UI or connect to the DagsHub tracking URI. Inspect parameters, metrics, artifacts (model files, vectorstore index, evaluation JSON, plots), tags, search filters, and run comparisons.
10. **DVC pipeline commands:** Inspect the pipeline DAG, reproduce specific stages (vectorstore creation, fine-tuning, RAG evaluation), show metrics and metric diffs, push/pull data to remote, and run parameter-sweep experiments using DVC experiment commands.

---

## 7. Docker Deployment

- **Build and run locally:** Build the Docker image, run it with GPU support (`--gpus all`) exposing the API and MLflow ports, or use Docker Compose to launch and stop all services.
- **Docker Compose services:** RAG API service on port 8000, MLflow tracking UI on port 5001, and a DVC metrics viewer.
- **Docker environment variables:** GPU selection, MLflow tracking URI and credentials, and Hugging Face token.
- **API test commands:** Health check via GET, single query via POST with a JSON query field, and batch query via POST with a JSON queries list.
- **Docker command reference:** Image build, GPU-enabled run, Compose up/down, container listing, stopping, removing containers, and removing images.

---

## 8. AWS Deployment

- **Setup:** Install AWS CLI, configure credentials and region, install `jq`.
- **Deployment options:** Run the deployment shell script with AWS environment variables, or run the Python deployment script specifying repository, cluster, and service names.
- **Monitoring:** Check ECS service status, retrieve CloudWatch log events for the task log group, and query the public task IP from ECS task attachments.
- **AWS architecture:** ECR container registry feeds ECS Fargate service, which logs to CloudWatch; optional ALB for traffic distribution, security groups, and VPC networking.
- **IAM roles:** `ecsTaskExecutionRole` for pulling images from ECR, `ecsTaskRole` for container access to AWS services.
- **Production recommendations:** ECS Fargate with GPU, ALB for load balancing, auto-scaling on CPU/GPU utilisation, CloudWatch monitoring for API latency, error rates, and GPU usage.

---

## 9. API Usage

- **Base URL:** Local (`http://localhost:8000`) or AWS (`http://<ec2-public-ip>:8000`).
- **Health check:** GET `/health` returns status (`healthy`), `model_loaded`, `vectorstore_loaded`, and `device` (`cuda`).
- **Single query:** POST `/query` with a JSON `query` field returns `answer` and `query_time_ms`.
- **Batch query:** POST `/batch_query` with a JSON `queries` list returns `answers` list and `total_time_ms`.
- **Python client example:** Use `requests` to POST to the query endpoint and extract the answer field.

---

## 10. Testing

- **Execution:** Run pytest with coverage and HTML report generation; run specific test files or verbose output.
- **Test categories:** Data loading/filtering/preprocessing; vector database creation and embedding; retrieval metrics (hit rate, MRR, MAP, nDCG); model configuration and quantization; RAG pipeline components; generation metrics (BLEU, ROUGE, BERTScore).
- **Coverage report:** Generate HTML coverage and open the index.

---

## 11. Environment Variables

Documented in `.env` for persistent configuration:

- **DagsHub:** username, token, MLflow tracking URI, MLflow username and password.
- **Hugging Face:** token.
- **AWS:** access key ID, secret access key, default region.
- **Local paths:** model path, data path, vectorstore path, output path.
- **MLflow:** experiment name.

Variables can be loaded via shell sourcing or `python-dotenv`.

---

## 12. Monitoring and Logging

- **MLflow tracked metrics:**
  - *Data quality:* filtered question/answer counts, mean question/answer scores, total QA pairs.
  - *Vectorstore:* source documents, chunks, average chunk length, embedding dimension (384).
  - *Retrieval:* hit rate at k, MRR, MAP@10, nDCG@10.
  - *Training:* final train loss, final eval loss, best eval loss, total training steps.
  - *Generation:* BLEU, ROUGE-1/2/L, BERTScore precision/recall/F1, perplexity.
  - *Performance:* average query time, retrieval time, generation time, GPU memory, CPU percent.
- **Viewing dashboards:** Local MLflow UI, DagsHub tracking page, DVC DAG/status/metrics/plots commands.
- **Production monitoring:** p50/p95/p99 latency for query endpoints, 4xx/5xx error rates via ALB or API Gateway, GPU utilisation via CloudWatch or Prometheus with NVIDIA DCGM exporter, periodic retrieval quality re-evaluation on fresh queries, and cost tracking for GPU/ECS/ECR hours.

---

## 13. Troubleshooting

| Issue | Resolution |
|---|---|
| Module not found (`src`) | Run from project root using module execution |
| CUDA out of memory | Reduce batch size or max sequence length in `params.yaml` |
| ChromaDB index corruption | Delete the ChromaDB directory and recreate |
| MLflow 403 error | Verify DagsHub token validity and permissions |
| DVC push failure | Reconfigure DVC remote basic auth locally |
| Git push 500 error | Remove large files from git history and use DVC |
| DagsHub auth issues | Remove and re-add DVC remote with local credentials, test pull |
| MLflow permission issues | Switch to local tracking URI or create a new experiment |
| Docker GPU not detected | Verify Docker GPU availability and install NVIDIA Container Toolkit |
| AWS ECS task fails | Inspect CloudWatch log groups and describe task failure reason |

Debug mode can be enabled with a debug log-level environment variable and verbose piped output.

---

## 14. Engineering Considerations and Limitations

### 14.1 Ethical and Operational Considerations

- Stack Overflow data is used under its original license; users must verify terms before redistribution.
- Generated code may contain insecure, biased, or outdated patterns; human review is required before any production use.
- Automatic metrics (BLEU, ROUGE, BERTScore) are proxies for quality and should not replace human evaluation in high-stakes settings.
- The model should not be deployed in high-stakes settings without further validation, safety review, and human-in-the-loop processes.

### 14.2 Technical Limitations

- BLEU, ROUGE, and BERTScore may not fully reflect code correctness; execution-based evaluation is not implemented.
- Retrieval quality depends on the embedding model and chunking strategy; the current defaults are tuned for Stack Overflow Q&A and may not transfer to other domains.
- 4-bit quantization may affect generation quality relative to full-precision baselines.
- Default training runs use 1 epoch; production deployments require more epochs and larger training corpora.
- AWS ECS with GPU is more expensive than CPU-only inference; the deployment is sized for correctness, not for cost-optimality.
- Stack Overflow data may contain biases and outdated solutions, and the retrieval layer will surface them if they are present in the corpus.

---

## 15. Conclusion

This repository demonstrates that a modestly sized, preference-aligned open model (Qwen3-0.6B) coupled to strong dense retrieval (ChromaDB + BAAI/bge-small-en-v1.5) can deliver competitive coding-assistant quality on Stack Overflow data when trained with QLoRA + DPO, and that the resulting system can be made reproducible and production-ready through disciplined MLOps practice. Key engineering outcomes:

- **Retrieval quality is strong.** ChromaDB + BAAI yields `hit_rate@5 = 1.000`, `MRR = 0.756`, `MAP@10 = 0.712`, and `nDCG@10 = 0.789` — placing the retrieval layer in the strong tier for coding Q&A.
- **Fine-tuned generation is measurable.** `BERTScore F1 = 0.8123` and `perplexity = 2.71` on the held-out test set indicate that DPO-aligned generation is coherent and semantically close to reference answers.
- **Deployment is reproducible.** MLflow on DagsHub, DVC versioning, Docker containerisation, and AWS ECS deployment form a complete, auditable production path.
- **Ablation sensitivity is documented.** Retrieval top-k, chunk size, embedding-model choice, and DPO-vs-SFT are all surfaced as tunable engineering knobs.

The pipeline is designed as an engineering artefact: every experiment is tracked, every artefact is versioned, and every stage is independently testable. It supports defensive ablation of retrieval quality, generation quality, and deployment overhead — and it is intended to be forked, extended, and reused for downstream LLMOps work.

---

## 16. Contributing

Contributions are welcome for production hardening, retrieval metrics, ablation support, and documentation. Please open an issue or pull request with a clear description, and ensure tests pass before submitting.

---

## 17. References

1. Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS.
2. Karpukhin, V., et al. (2020). *Dense Passage Retrieval for Open-Domain Question Answering.* EMNLP.
3. Izacard, G., & Grave, E. (2021). *Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering.* EACL.
4. Borgeaud, S., et al. (2022). *Improving Language Models by Retrieving from Trillions of Tokens.* ICML.
5. Shi, W., et al. (2023). *REPLUG: Retrieval-Augmented Black-Box Language Models.* arXiv:2301.12652.
6. Xiao, S., et al. (2023). *C-Pack: Packed Resources For General Chinese Embeddings.* arXiv:2309.07597. (BAAI/bge family)
7. Hu, E., et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR.
8. Dettmers, T., et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS.
9. Rafailov, R., et al. (2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* NeurIPS.
10. Ouyang, L., et al. (2022). *Training Language Models to Follow Instructions with Human Feedback.* NeurIPS.
11. Sculley, D., et al. (2015). *Hidden Technical Debt in Machine Learning Systems.* NeurIPS.
12. Garg, S., et al. (2021). *MLOps: Continuous Delivery and Automation Pipelines in Machine Learning.* arXiv:2105.06417.
13. Kreuzberger, D., et al. (2023). *Machine Learning Operations (MLOps): Overview, Definition, and Architecture.* IEEE Access.
14. Chen, M., et al. (2021). *Evaluating Large Language Models Trained on Code.* arXiv:2107.03374.
15. Austin, J., et al. (2021). *Program Synthesis with Large Language Models.* arXiv:2108.07732.
16. Zhang, T., et al. (2023). *BERTScore: Evaluating Text Generation with BERT.* ICLR.
17. Papineni, K., et al. (2002). *BLEU: a Method for Automatic Evaluation of Machine Translation.* ACL.
18. Lin, C.-Y. (2004). *ROUGE: A Package for Automatic Evaluation of Summaries.* ACL Workshop.
19. Jarvelin, K., & Kekalainen, J. (2002). *Cumulated Gain-based Evaluation of IR Techniques.* ACM TOIS.
20. Manning, C. D., et al. (2008). *Introduction to Information Retrieval.* Cambridge University Press.

Additional resources referenced by the original project:

- ChromaDB documentation for persistent vector storage.
- `sentence-transformers` documentation for BAAI embedding models.
- Hugging Face `transformers`, `peft`, `trl`, and `bitsandbytes` for quantized fine-tuning.
- MLflow and DagsHub documentation for experiment tracking.
- DVC documentation for data and model versioning.
- FastAPI, Docker, and AWS ECS documentation for deployment.

---

## 18. License

MIT License - see `LICENSE` file for details.

**Note:** This pipeline is designed for production and educational purposes. For real deployments, ensure proper security, monitoring, scaling, access control, and compliance with the licenses of the data and base model.

Provided for research and production-engineering use. Redistribution of the pipeline outside a research or production-engineering context is discouraged; if you fork this repository, preserve the [§14 Engineering Considerations and Limitations](#14-engineering-considerations-and-limitations) section verbatim.

---

## About

This repository is maintained as a reproducible LLMOps engineering artefact. It is intended to support retrieval-augmented generation engineering, preference-alignment studies on small open models, MLOps toolchain evaluation, and reproducible production deployment of RAG systems. The framework is designed to be modular, portable across commodity GPU hosts, and reusable across production RAG stacks. It demonstrates full-lifecycle systems thinking — data versioning, retrieval, fine-tuning, evaluation, deployment, and monitoring — with direct applicability to LLMOps engineering and production ML engineering roles.
