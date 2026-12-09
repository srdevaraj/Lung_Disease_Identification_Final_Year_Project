import apiClient from "./api";

export async function analyzeXray({
  file,
  includeGradcam = true,
  gradcamArchitecture = "ensemble",
  gradcamDisease = "",
  operatingProfile = "official_baseline",
  signal,
}) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("include_gradcam", includeGradcam ? "true" : "false");
  formData.append("operating_profile", operatingProfile || "official_baseline");

  if (includeGradcam) {
    formData.append("gradcam_architecture", gradcamArchitecture || "ensemble");
    const trimmedDisease = (gradcamDisease || "").trim();
    if (trimmedDisease) {
      formData.append("gradcam_disease", trimmedDisease);
    }
  }

  const response = await apiClient.post("/xray/analyze", formData, {
    signal,
    timeout: 120000,
  });
  return response.data;
}

export async function fetchXrayHistory({ page = 1, pageSize = 10, signal } = {}) {
  const response = await apiClient.get("/xray/history", {
    params: { page, page_size: pageSize },
    signal,
  });
  return response.data;
}

export async function fetchXrayAnalysisById(analysisId, { signal } = {}) {
  const response = await apiClient.get(`/xray/${encodeURIComponent(analysisId)}`, {
    signal,
  });
  return response.data;
}

export async function fetchSystemHealth({ signal } = {}) {
  const response = await apiClient.get("/health", { signal });
  return response.data;
}
