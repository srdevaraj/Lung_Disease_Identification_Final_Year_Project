import { useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { Activity, CheckCircle2, Eye, EyeOff, Loader2 } from "lucide-react";
import ErrorBanner from "../components/common/ErrorBanner";
import { useAuth } from "../hooks/useAuth";
import { extractApiError } from "../services/api";
import { validateLoginForm } from "../utils/validation";
import "./Auth.css";

export default function Login() {
  const { login, authNotice, clearAuthNotice } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [fieldErrors, setFieldErrors] = useState({});
  const [submitError, setSubmitError] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);

  const registrationMessage = location.state?.registeredEmail
    ? `Account created for ${location.state.registeredEmail}. Sign in to continue.`
    : null;
  const redirectTarget = location.state?.from?.pathname || "/dashboard";

  async function handleSubmit(event) {
    event.preventDefault();
    clearAuthNotice();
    setSubmitError("");

    const errors = validateLoginForm({ email, password });
    setFieldErrors(errors);
    if (Object.keys(errors).length > 0) {
      return;
    }

    setIsSubmitting(true);
    try {
      await login({ email: email.trim(), password });
      navigate(redirectTarget, { replace: true });
    } catch (error) {
      setSubmitError(
        extractApiError(error, "Unable to sign in. Please verify your credentials.")
      );
    } finally {
      setIsSubmitting(false);
    }
  }

  return (
    <div className="auth-layout">
      <aside className="auth-aside">
        <div className="auth-brand">
          <div className="auth-brand-mark" aria-hidden="true">
            <Activity size={20} />
          </div>
          <div>
            <div style={{ fontSize: "16px", fontWeight: 600, color: "#ffffff" }}>
              CuraRad AI
            </div>
            <div style={{ fontSize: "12px", color: "#9cb0c1" }}>
              Chest X-Ray Decision Support Platform
            </div>
          </div>
        </div>

        <div className="auth-aside-main">
          <h1 className="auth-aside-title">
            Structured thoracic screening and visual explainability.
          </h1>
          <p className="auth-aside-copy">
            Sign in to upload chest radiographs, review 14-class Cura ensemble probabilities
            against configured thresholds, and inspect Grad-CAM attention overlays.
          </p>
          <ul className="auth-feature-list">
            <li className="auth-feature-item">
              <CheckCircle2 size={16} style={{ color: "var(--color-accent)", flexShrink: 0, marginTop: "3px" }} />
              <span>Three-model Cura ensemble evaluation across 14 thoracic findings</span>
            </li>
            <li className="auth-feature-item">
              <CheckCircle2 size={16} style={{ color: "var(--color-accent)", flexShrink: 0, marginTop: "3px" }} />
              <span>Individual and averaged Grad-CAM model attention overlays</span>
            </li>
            <li className="auth-feature-item">
              <CheckCircle2 size={16} style={{ color: "var(--color-accent)", flexShrink: 0, marginTop: "3px" }} />
              <span>User-isolated analysis persistence and paginated clinical audit history</span>
            </li>
          </ul>
        </div>

        <div className="auth-aside-footer">
          For research and clinical decision-support only. Predictions and attention maps do
          not constitute confirmed medical diagnoses.
        </div>
      </aside>

      <main className="auth-form-stage">
        <div className="auth-card">
          <h2 className="auth-card-title">Sign in</h2>
          <p className="auth-card-subtitle">
            Access your chest X-ray analysis workspace.
          </p>

          <div style={{ marginTop: "16px", display: "flex", flexDirection: "column", gap: "10px" }}>
            {registrationMessage && (
              <div className="callout callout-success" role="status">
                {registrationMessage}
              </div>
            )}
            {authNotice && (
              <div className="callout callout-warning" role="status">
                {authNotice}
              </div>
            )}
            <ErrorBanner message={submitError} />
          </div>

          <form className="auth-form" onSubmit={handleSubmit} noValidate>
            <div className="form-field">
              <label className="form-label" htmlFor="login-email">
                Email address
              </label>
              <input
                id="login-email"
                type="email"
                autoComplete="email"
                className="form-input"
                placeholder="clinician@hospital.org"
                value={email}
                onChange={(e) => {
                  setEmail(e.target.value);
                  if (fieldErrors.email) setFieldErrors((p) => ({ ...p, email: undefined }));
                }}
                aria-invalid={Boolean(fieldErrors.email)}
                aria-describedby={fieldErrors.email ? "login-email-err" : undefined}
              />
              {fieldErrors.email && (
                <p id="login-email-err" className="form-error">
                  {fieldErrors.email}
                </p>
              )}
            </div>

            <div className="form-field">
              <label className="form-label" htmlFor="login-password">
                Password
              </label>
              <div className="password-input-wrap">
                <input
                  id="login-password"
                  type={showPassword ? "text" : "password"}
                  autoComplete="current-password"
                  className="form-input"
                  placeholder="Enter your password"
                  value={password}
                  onChange={(e) => {
                    setPassword(e.target.value);
                    if (fieldErrors.password)
                      setFieldErrors((p) => ({ ...p, password: undefined }));
                  }}
                  aria-invalid={Boolean(fieldErrors.password)}
                  aria-describedby={fieldErrors.password ? "login-password-err" : undefined}
                />
                <button
                  type="button"
                  className="password-toggle-btn"
                  onClick={() => setShowPassword((prev) => !prev)}
                  aria-label={showPassword ? "Hide password" : "Show password"}
                >
                  {showPassword ? <EyeOff size={16} /> : <Eye size={16} />}
                </button>
              </div>
              {fieldErrors.password && (
                <p id="login-password-err" className="form-error">
                  {fieldErrors.password}
                </p>
              )}
              <p className="form-hint">
                Session tokens are scoped to this browser session until sign-out or expiration.
              </p>
            </div>

            <button type="submit" className="btn btn-primary" disabled={isSubmitting}>
              {isSubmitting && <Loader2 size={16} className="spin" />}
              {isSubmitting ? "Signing in..." : "Sign in"}
            </button>
          </form>

          <div className="auth-switch">
            Need an account? <Link to="/register">Create a clinician account</Link>
          </div>
        </div>
      </main>
    </div>
  );
}
