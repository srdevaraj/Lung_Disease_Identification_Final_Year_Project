import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { Activity, Check, CheckCircle2, Eye, EyeOff, Loader2 } from "lucide-react";
import ErrorBanner from "../components/common/ErrorBanner";
import { useAuth } from "../hooks/useAuth";
import { extractApiError } from "../services/api";
import { validateRegistrationForm } from "../utils/validation";
import "./Auth.css";

export default function Register() {
  const { register } = useAuth();
  const navigate = useNavigate();

  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirm, setShowConfirm] = useState(false);
  const [fieldErrors, setFieldErrors] = useState({});
  const [submitError, setSubmitError] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);

  const hasMinLen = password.length >= 8;
  const hasLetter = /[a-zA-Z]/.test(password);
  const hasDigit = /\d/.test(password);

  async function handleSubmit(event) {
    event.preventDefault();
    setSubmitError("");

    const errors = validateRegistrationForm({ fullName, email, password, confirmPassword });
    setFieldErrors(errors);
    if (Object.keys(errors).length > 0) {
      return;
    }

    setIsSubmitting(true);
    try {
      const created = await register({
        fullName: fullName.trim().replace(/\s+/g, " "),
        email: email.trim().toLowerCase(),
        password,
      });
      navigate("/login", {
        replace: true,
        state: { registeredEmail: created.email },
      });
    } catch (error) {
      setSubmitError(
        extractApiError(error, "Unable to create account. Please verify your details.")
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
            Private, account-scoped chest radiograph analysis.
          </h1>
          <p className="auth-aside-copy">
            Create an account to associate uploaded chest X-ray analyses with your user
            profile and maintain a chronological audit history.
          </p>
          <ul className="auth-feature-list">
            <li className="auth-feature-item">
              <CheckCircle2 size={16} style={{ color: "var(--color-accent)", flexShrink: 0, marginTop: "3px" }} />
              <span>Argon2 password hashing and bearer-token session isolation</span>
            </li>
            <li className="auth-feature-item">
              <CheckCircle2 size={16} style={{ color: "var(--color-accent)", flexShrink: 0, marginTop: "3px" }} />
              <span>No raw uploaded image bytes stored permanently in PostgreSQL</span>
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
          <h2 className="auth-card-title">Create account</h2>
          <p className="auth-card-subtitle">
            Register to access the chest X-ray classification workspace.
          </p>

          <div style={{ marginTop: "16px" }}>
            <ErrorBanner message={submitError} />
          </div>

          <form className="auth-form" onSubmit={handleSubmit} noValidate>
            <div className="form-field">
              <label className="form-label" htmlFor="reg-name">
                Full name
              </label>
              <input
                id="reg-name"
                type="text"
                autoComplete="name"
                className="form-input"
                placeholder="Dr. Alex Morgan"
                value={fullName}
                onChange={(e) => {
                  setFullName(e.target.value);
                  if (fieldErrors.fullName) setFieldErrors((p) => ({ ...p, fullName: undefined }));
                }}
                aria-invalid={Boolean(fieldErrors.fullName)}
              />
              {fieldErrors.fullName && <p className="form-error">{fieldErrors.fullName}</p>}
            </div>

            <div className="form-field">
              <label className="form-label" htmlFor="reg-email">
                Email address
              </label>
              <input
                id="reg-email"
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
              />
              {fieldErrors.email && <p className="form-error">{fieldErrors.email}</p>}
            </div>

            <div className="form-field">
              <label className="form-label" htmlFor="reg-password">
                Password
              </label>
              <div className="password-input-wrap">
                <input
                  id="reg-password"
                  type={showPassword ? "text" : "password"}
                  autoComplete="new-password"
                  className="form-input"
                  placeholder="Create a strong password"
                  value={password}
                  onChange={(e) => {
                    setPassword(e.target.value);
                    if (fieldErrors.password) setFieldErrors((p) => ({ ...p, password: undefined }));
                  }}
                  aria-invalid={Boolean(fieldErrors.password)}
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
              {fieldErrors.password && <p className="form-error">{fieldErrors.password}</p>}

              <div className="pw-rules" aria-label="Password requirements">
                <span className={`pw-rule ${hasMinLen ? "met" : ""}`}>
                  <Check size={13} /> At least 8 characters
                </span>
                <span className={`pw-rule ${hasLetter ? "met" : ""}`}>
                  <Check size={13} /> Contains at least one letter
                </span>
                <span className={`pw-rule ${hasDigit ? "met" : ""}`}>
                  <Check size={13} /> Contains at least one digit
                </span>
              </div>
            </div>

            <div className="form-field">
              <label className="form-label" htmlFor="reg-confirm">
                Confirm password
              </label>
              <div className="password-input-wrap">
                <input
                  id="reg-confirm"
                  type={showConfirm ? "text" : "password"}
                  autoComplete="new-password"
                  className="form-input"
                  placeholder="Re-enter password"
                  value={confirmPassword}
                  onChange={(e) => {
                    setConfirmPassword(e.target.value);
                    if (fieldErrors.confirmPassword)
                      setFieldErrors((p) => ({ ...p, confirmPassword: undefined }));
                  }}
                  aria-invalid={Boolean(fieldErrors.confirmPassword)}
                />
                <button
                  type="button"
                  className="password-toggle-btn"
                  onClick={() => setShowConfirm((prev) => !prev)}
                  aria-label={showConfirm ? "Hide confirm password" : "Show confirm password"}
                >
                  {showConfirm ? <EyeOff size={16} /> : <Eye size={16} />}
                </button>
              </div>
              {fieldErrors.confirmPassword && (
                <p className="form-error">{fieldErrors.confirmPassword}</p>
              )}
            </div>

            <button type="submit" className="btn btn-primary" disabled={isSubmitting}>
              {isSubmitting && <Loader2 size={16} className="spin" />}
              {isSubmitting ? "Creating account..." : "Create account"}
            </button>
          </form>

          <div className="auth-switch">
            Already registered? <Link to="/login">Sign in</Link>
          </div>
        </div>
      </main>
    </div>
  );
}
