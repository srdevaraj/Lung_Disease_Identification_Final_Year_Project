import axios from "axios";
import apiClient, { extractApiError } from "./api";

const REPORT_GENERATION_TIMEOUT_MS = 180000;
const REPORT_EXPORT_TIMEOUT_MS = 60000;

export function extractReportError(
  error,
  fallback = "Unable to complete the radiology report request."
) {
  if (axios.isCancel(error) || error?.name === "CanceledError") {
    return null;
  }

  const status = error?.response?.status;
  if (status === 422) {
    return (
      extractApiError(error, "") ||
      "Invalid report request parameters (422). Verify the analysis ID or export format."
    );
  }
  if (status === 500) {
    return (
      extractApiError(error, "") ||
      "The server encountered an internal error while processing the radiology report (500)."
    );
  }

  return extractApiError(error, fallback);
}

async function parseBlobError(error, fallback) {
  if (axios.isCancel(error) || error?.name === "CanceledError") {
    return null;
  }

  const blobData = error?.response?.data;
  if (blobData instanceof Blob) {
    try {
      const text = await blobData.text();
      if (text) {
        const parsed = JSON.parse(text);
        if (typeof parsed?.detail === "string" && parsed.detail.trim()) {
          return parsed.detail;
        }
      }
    } catch {
      // Fall back to standard status-based API error handling below.
    }
  }

  return extractReportError(error, fallback);
}

function parseFilenameFromHeader(contentDisposition, fallbackFilename) {
  if (typeof contentDisposition !== "string" || !contentDisposition.trim()) {
    return fallbackFilename;
  }

  const utfMatch = contentDisposition.match(/filename\*=UTF-8''([^;]+)/i);
  if (utfMatch && utfMatch[1]) {
    try {
      return decodeURIComponent(utfMatch[1].trim().replace(/^["']|["']$/g, ""));
    } catch {
      return utfMatch[1].trim().replace(/^["']|["']$/g, "");
    }
  }

  const basicMatch = contentDisposition.match(/filename="?([^";]+)"?/i);
  if (basicMatch && basicMatch[1]) {
    return basicMatch[1].trim();
  }

  return fallbackFilename;
}

function triggerBrowserBlobDownload(blob, filename) {
  const objectUrl = window.URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = objectUrl;
  link.download = filename;
  link.style.display = "none";
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.setTimeout(() => {
    window.URL.revokeObjectURL(objectUrl);
  }, 1500);
}

export async function generateReport(
  analysisId,
  { forceRegenerate = true, signal } = {}
) {
  const response = await apiClient.post(
    `/reports/generate/${encodeURIComponent(analysisId)}`,
    { force_regenerate: forceRegenerate },
    {
      signal,
      timeout: REPORT_GENERATION_TIMEOUT_MS,
    }
  );
  return response.data;
}

export async function fetchLatestReportForAnalysis(analysisId, { signal } = {}) {
  const response = await apiClient.get(
    `/reports/analysis/${encodeURIComponent(analysisId)}`,
    { signal }
  );
  return response.data;
}

export async function fetchReportHistoryForAnalysis(analysisId, { signal } = {}) {
  const response = await apiClient.get(
    `/reports/analysis/${encodeURIComponent(analysisId)}/history`,
    { signal }
  );
  return response.data;
}

export async function fetchReportById(reportId, { signal } = {}) {
  const response = await apiClient.get(
    `/reports/${encodeURIComponent(reportId)}`,
    { signal }
  );
  return response.data;
}

export async function downloadReportExport(
  reportId,
  { format = "pdf", signal } = {}
) {
  const normalizedFormat = format === "txt" ? "txt" : "pdf";
  const fallbackFilename = `radiology-draft-${reportId}.${normalizedFormat}`;

  try {
    const response = await apiClient.get(
      `/reports/${encodeURIComponent(reportId)}/export`,
      {
        params: { format: normalizedFormat },
        responseType: "blob",
        timeout: REPORT_EXPORT_TIMEOUT_MS,
        signal,
      }
    );

    const filename = parseFilenameFromHeader(
      response.headers?.["content-disposition"],
      fallbackFilename
    );
    const mimeType =
      response.headers?.["content-type"] ||
      (normalizedFormat === "txt"
        ? "text/plain; charset=utf-8"
        : "application/pdf");

    const blob =
      response.data instanceof Blob
        ? response.data
        : new Blob([response.data], { type: mimeType });

    triggerBrowserBlobDownload(blob, filename);
    return { filename, format: normalizedFormat, sizeBytes: blob.size };
  } catch (error) {
    const message = await parseBlobError(
      error,
      `Unable to download ${normalizedFormat.toUpperCase()} report export.`
    );
    if (message === null) {
      throw error;
    }
    const wrapped = new Error(message);
    wrapped.response = error?.response;
    wrapped.isParsedReportError = true;
    throw wrapped;
  }
}
