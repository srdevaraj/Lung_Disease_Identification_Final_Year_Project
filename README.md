# A Multimodal Generative AI Framework for Chest X-ray Disease Classification, Abnormality Localization and Intelligent Radiology Report Generation

> **Clinical & Research Disclaimer:** Classifier outputs, Grad-CAM heatmaps, and AI-generated draft radiology reports are intended strictly as decision-support and model explainability tools for academic research. They are **not** confirmed medical diagnoses or precise anatomical segmentation boundaries, and must not replace review by a qualified radiologist or clinician.

## Overview

This repository contains the initial modular project structure for a full-stack Chest X-ray analysis platform combining pre-trained multi-label classification, visual model-attention explanations, and future multimodal generative AI reporting:

- **Chest X-ray Upload & Management:** Secure upload and validation of chest radiographs.
- **Multi-Label Disease Classification:** Pre-trained **Cura** Chest X-ray ensemble (`mjrq/cura-chest-xray`, 14 disease labels, CPU-ready).
- **Abnormality Visualization:** **Grad-CAM** attention heatmaps illustrating regions influencing model predictions (labeled as attention explanations, not exact segmentation masks).
- **Modular Generative AI Ready:** Placeholder service interfaces for future integration of **MedGemma** (`google/medgemma-2-E4B-it`) and **MAIRA-2** (`microsoft/maira-2`).
- **Draft Radiology Reports & History:** Structured draft report generation, downloadable exports, and user-scoped analysis history.
- **User Authentication & Dashboard:** Role-ready account authentication and analysis dashboard.

## Planned Technology Stack

### Backend
- **Language & Framework:** Python 3.11, FastAPI
- **Database & Migrations:** PostgreSQL, SQLAlchemy 2.0, Alembic
- **Validation & Security:** Pydantic v2, JWT authentication, environment-driven configuration
- **AI / ML & Explainability:** PyTorch (CPU), Hugging Face Hub / Transformers / timm, Grad-CAM, OpenCV, Pillow
- **Export & Testing:** ReportLab, Pytest, HTTPX

### Frontend
- **Library & Tooling:** React.js 18, Vite
- **Routing & HTTP:** React Router, Axios
- **Icons:** Lucide React

## Project Structure

- `backend/` — FastAPI application following `API Router → Service → Repository → Database`, modular AI services, Alembic migrations, scripts, and tests.
- `frontend/` — React.js single-page application organized by pages, reusable components, services, hooks, context, and routes.
- `docs/` — System architecture, API documentation, and model documentation.
- `research/` — Model evaluation records, dataset documentation, and experiment notes.

## Quick Start

Backend and frontend are independently runnable. See detailed instructions in:
- [backend/README.md](backend/README.md)
- [frontend/README.md](frontend/README.md)
- [docs/architecture.md](docs/architecture.md)
