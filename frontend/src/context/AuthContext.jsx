import { createContext, useCallback, useEffect, useMemo, useState } from "react";
import {
  clearStoredToken,
  getStoredToken,
  registerUnauthorizedHandler,
  setStoredToken,
} from "../services/api";
import { fetchCurrentUser, loginUser, registerUser } from "../services/authService";

export const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [isInitializing, setIsInitializing] = useState(() => Boolean(getStoredToken()));
  const [authNotice, setAuthNotice] = useState(null);

  const clearAuthNotice = useCallback(() => setAuthNotice(null), []);

  const logout = useCallback((notice = null) => {
    clearStoredToken();
    setUser(null);
    if (notice) {
      setAuthNotice(notice);
    }
  }, []);

  useEffect(() => {
    return registerUnauthorizedHandler(() => {
      setUser(null);
      setAuthNotice("Your session expired or is no longer valid. Please sign in again.");
    });
  }, []);

  useEffect(() => {
    const token = getStoredToken();
    if (!token) {
      setIsInitializing(false);
      return;
    }

    const controller = new AbortController();
    fetchCurrentUser({ signal: controller.signal })
      .then((profile) => {
        setUser(profile);
      })
      .catch((error) => {
        if (error?.name !== "CanceledError") {
          clearStoredToken();
          setUser(null);
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setIsInitializing(false);
        }
      });

    return () => controller.abort();
  }, []);

  const login = useCallback(async ({ email, password }) => {
    setAuthNotice(null);
    const tokenData = await loginUser({ email, password });
    setStoredToken(tokenData.access_token);
    try {
      const profile = await fetchCurrentUser();
      setUser(profile);
      return profile;
    } catch (err) {
      clearStoredToken();
      setUser(null);
      throw err;
    }
  }, []);

  const register = useCallback(async ({ fullName, email, password }) => {
    setAuthNotice(null);
    return registerUser({ fullName, email, password });
  }, []);

  const refreshUser = useCallback(async () => {
    const profile = await fetchCurrentUser();
    setUser(profile);
    return profile;
  }, []);

  const value = useMemo(
    () => ({
      user,
      isAuthenticated: Boolean(user),
      isInitializing,
      authNotice,
      clearAuthNotice,
      login,
      register,
      logout,
      refreshUser,
    }),
    [user, isInitializing, authNotice, clearAuthNotice, login, register, logout, refreshUser]
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}
