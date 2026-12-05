import apiClient from "./api";

export async function registerUser({ fullName, email, password }) {
  const response = await apiClient.post("/auth/register", {
    full_name: fullName,
    email,
    password,
  });
  return response.data;
}

export async function loginUser({ email, password }) {
  const response = await apiClient.post("/auth/login", {
    email,
    password,
  });
  return response.data;
}

export async function fetchCurrentUser({ signal } = {}) {
  const response = await apiClient.get("/auth/me", { signal });
  return response.data;
}
