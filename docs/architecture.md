# System Architecture

## 1. Architectural Principles

The system separates the React.js client from a modular FastAPI backend using a strict layered architecture:

- **API Layer (`app/api/v1/endpoints/`)**: HTTP request parsing, authentication dependencies, and Pydantic response serialization. No business logic or direct database queries.
- **Service Layer (`app/services/`)**: Business orchestration, validation coordination, AI pipeline execution, and report assembly.
- **Repository Layer (`app/repositories/`)**: Encapsulated SQLAlchemy 2.0 database queries and persistence operations.
- **Database Layer (`app/db/`, `app/models/`)**: PostgreSQL connection/session management, ORM models, and Alembic schema migrations (without `create_all()` in production).
- **Schema Layer (`app/schemas/`)**: Pydantic request and response contracts kept separate from SQLAlchemy ORM models.

## 2. Core Request & Processing Flows

### Standard CRUD / API Request Flow
```text
API Router → Service → Repository → Database (PostgreSQL)
```

### AI Prediction Flow
```text
X-ray API → X-ray Service → Prediction Service → Cura Classifier → Prediction Result
```
1. The client uploads a chest X-ray image to the X-ray endpoint.
2. `xray_service` validates and stores the uploaded image, creating an `XrayAnalysis` record via `xray_repository`.
3. `prediction_service` delegates inference to `cura_classifier` (loaded on CPU from `backend/models/cura`).
4. Multi-label scores across the 14 supported thoracic conditions are returned and persisted as `Prediction` records.

### Abnormality Visualization Flow
```text
Prediction Result → Grad-CAM Service → Heatmap Image
```
1. `localization_service` invokes `gradcam_service` using the Cura model's target convolutional layers and top predicted findings.
2. Output overlays are saved and served strictly as **model attention explanations**, not confirmed diagnostic segmentations or precise abnormality boundaries.

### Draft Report Generation Flow
```text
Prediction Result + Model Explanation → Report Service → Generated Draft Report
```
1. `report_service` aggregates structured classification scores and explanation context (and, in future phases, MedGemma / MAIRA-2 outputs).
2. A draft radiology report is generated, stored via `report_repository` in `GeneratedReport`, and exposed for review and download (`report_export.py`).

## 3. Modular AI Model Integration Design

All model integrations live under `app/services/ai/` behind clean service interfaces managed via `model_loader.py`:

| Component | Source / Reference | Status | Responsibility |
| --- | --- | --- | --- |
| **Cura Classifier** (`cura_classifier.py`) | `mjrq/cura-chest-xray` | Active (Phase 1 target) | Pre-trained ensemble multi-label classification (14 labels) running on CPU using local weights in `backend/models/cura/`. |
| **Grad-CAM Service** (`gradcam_service.py`) | Local PyTorch hooks / `grad-cam` | Active (Phase 1 target) | Generates class-specific attention heatmaps from the Cura classifier for visual interpretability. |
| **MedGemma Service** (`medgemma_service.py`) | `google/medgemma-2-E4B-it` | Interface stub (Future) | Multimodal medical image understanding and clinical reasoning integration. |
| **MAIRA-2 Service** (`maira_service.py`) | `microsoft/maira-2` | Interface stub (Future) | Radiology report generation and grounded abnormality localization. |

Model weights are stored locally under `backend/models/` and excluded from Git via `.gitignore`.

## 4. Planned Database Schema (PostgreSQL + SQLAlchemy 2.0 + Alembic)

- **User**: `id`, `full_name`, `email`, `hashed_password`, `created_at`
- **XrayAnalysis**: `id`, `user_id` (FK → `User.id`), `original_image_path`, `analysis_status`, `created_at`
- **Prediction**: `id`, `analysis_id` (FK → `XrayAnalysis.id`), `disease_name`, `prediction_score`, `created_at`
- **GeneratedReport**: `id`, `analysis_id` (FK → `XrayAnalysis.id`), `report_content`, `created_at`
