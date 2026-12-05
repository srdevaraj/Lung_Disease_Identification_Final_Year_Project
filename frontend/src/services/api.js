import axios from "axios";

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000/api/v1"
).replace(/\/+$/, "");

const TOKEN_STORAGE_KEY = "chest_xray_genai_access_token";

let inMemoryToken = null;
let unauthorizedHandler = null;

export function getStoredToken() {
  if (inMemoryToken) {
    return inMemoryToken;
  }
  try {
    const token = window.sessionStorage.getItem(TOKEN_STORAGE_KEY);
    inMemoryToken = token || null;
    return inMemoryToken;
  } catch {
    return null;
  }
}

export function setStoredToken(token) {
  inMemoryToken = token || null;
  try {
    if (token) {
      window.sessionStorage.setItem(TOKEN_STORAGE_KEY, token);
    } else {
      window.sessionStorage.removeItem(TOKEN_STORAGE_KEY);
    }
  } catch {
    // Ignore sessionStorage restriction and keep in-memory token for active tab.
  }
}

export function clearStoredToken() {
  setStoredToken(null);
}

export function registerUnauthorizedHandler(handler) {
  unauthorizedHandler = handler;
  return () => {
    if (unauthorizedHandler === handler) {
      unauthorizedHandler = null;
    }
  };
}

export function extractApiError(error, fallback = "An unexpected error occurred.") {
  if (axios.isCancel(error) || error?.name === "CanceledError") {
    return null;
  }

  if (!error?.response) {
    if (error?.code === "ECONNABORTED") {
      return "The request timed out while waiting for the server. Please try again.";
    }
    return "Unable to reach the analysis server. Verify that the backend service is running.";
  }

  const { status, data } = error.response;
  const detail = data?.detail;

  if (typeof detail === "string" && detail.trim()) {
    return detail;
  }

  if (Array.isArray(detail) && detail.length > 0) {
    const first = detail[0];
    if (typeof first?.msg === "string") {
      return first.msg.replace(/^Value error,\s*/i, "");
    }
  }

  if (status === 401) return "Your session is invalid or has expired. Please sign in again.";
  if (status === 404) return "The requested resource could not be found.";
  if (status === 413) return "Uploaded file exceeds the 10 MB maximum limit.";
  if (status === 415) return "Unsupported image format. Please upload PNG, JPG, or JPEG.";
  if (status === 503) return "A required backend service is temporarily unavailable.";

  return fallback;
}

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60000,
});

apiClient.interceptors.request.use((config) => {
  const token = getStoredToken();
  if (token) {
    config.headers = config.headers || {};
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    const status = error?.response?.status;
    const requestUrl = error?.config?.url || "";
    const isAuthCredentialRoute =
      requestUrl.includes("/auth/login") || requestUrl.includes("/auth/register");

    if (status === 401 && !isAuthCredentialRoute) {
      clearStoredToken();
      if (typeof unauthorizedHandler === "function") {
        unauthorizedHandler();
      }
    }
    return Promise.reject(error);
  }
);

export { API_BASE_URL };
export default apiClient;
