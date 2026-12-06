import { useEffect, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { CheckCircle2, Eye, EyeOff, Loader2 } from "lucide-react";
import BrandLogo, { BRAND_DESCRIPTION, BRAND_NAME } from "../components/common/BrandLogo";
import ErrorBanner from "../components/common/ErrorBanner";
import { useAuth } from "../hooks/useAuth";
import { extractApiError } from "../services/api";
import { validateLoginForm } from "../utils/validation";
import "./Auth.css";

export default function Login() {
  const { login, authNotice, clearAuthNotice } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();

  useEffect(() => {
    document.title = `Sign In — ${BRAND_NAME}`;
  }, []);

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
        <BrandLogo size="lg" theme="dark" />

        <div className="auth-aside-main">
          <h1 className="auth-aside-title">
            AI-powered chest X-ray screening, visual explanations and report drafting.
          </h1>
          <p className="auth-aside-copy">{BRAND_DESCRIPTION}</p>
          <ul className="auth-feature-list">
            <li className="auth-feature-item">
              <CheckCircle2 size={16} style={{ color: "var(--color-accent)", flexShrink: 0, marginTop: "3px" }} />
              <span>14-class screening via the underlying Cura three-model ensemble</span>
            </li>
            <li className="auth-feature-item">
              <CheckCircle2 size={16} style={{ color: "var(--color-accent)", flexShrink: 0, marginTop: "3px" }} />
              <span>Individual and ensemble Grad-CAM visual attention overlays</span>
            </li>
            <li className="auth-feature-item">
              <CheckCircle2 size={16} style={{ color: "var(--color-accent)", flexShrink: 0, marginTop: "3px" }} />
              <span>Grounded local AI draft report generation with PDF and TXT export</span>
            </li>
          </ul>
        </div>

        <div className="auth-aside-footer">
          Research &amp; decision-support only. Not a standalone diagnostic device.
        </div>
      </aside>

      <main className="auth-form-stage">
        <div className="auth-card">
          <h2 className="auth-card-title">Sign in</h2>
          <p className="auth-card-subtitle">
            Access your {BRAND_NAME} workspace.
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
