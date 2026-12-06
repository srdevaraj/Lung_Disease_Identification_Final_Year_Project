# Frontend — ChestXray GenAI

React.js + Vite frontend application for **ChestXray GenAI — AI-Powered Chest X-ray Analysis**: uploading chest X-rays, viewing 14-class classification probabilities (powered by the underlying Cura ensemble), inspecting Grad-CAM visual attention overlays, generating grounded preliminary draft radiology reports, and reviewing analysis history.

## Prerequisites

- Node.js 18+ (LTS recommended)
- npm

## Setup

1. Navigate to the frontend directory:
   ```bash
   cd chest-xray-genai/frontend
   ```

2. Install dependencies:
   ```bash
   npm install
   ```

3. Configure environment variables:
   ```bash
   cp .env.example .env
   ```
   Verify `VITE_API_BASE_URL` points to your running FastAPI backend.

## Running the Development Server

```bash
npm run dev
```

## Building for Production

```bash
npm run build
```
