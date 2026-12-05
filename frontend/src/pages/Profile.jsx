import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { LogOut, RefreshCw, ShieldCheck } from "lucide-react";
import ErrorBanner from "../components/common/ErrorBanner";
import StatusBadge from "../components/common/StatusBadge";
import { useAuth } from "../hooks/useAuth";
import { extractApiError } from "../services/api";
import { formatDateTime } from "../utils/formatters";

export default function Profile() {
  const { user, refreshUser, logout } = useAuth();
  const navigate = useNavigate();

  const [isRefreshing, setIsRefreshing] = useState(false);
  const [error, setError] = useState("");

  async function handleRefresh() {
    setError("");
    setIsRefreshing(true);
    try {
      await refreshUser();
    } catch (err) {
      const msg = extractApiError(err, "Unable to refresh profile.");
      if (msg) setError(msg);
    } finally {
      setIsRefreshing(false);
    }
  }

  function handleLogout() {
    logout();
    navigate("/login", { replace: true });
  }

  return (
    <>
      <ErrorBanner message={error} />

      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="section-title">Account Profile</h2>
            <p className="section-subtitle">
              Authenticated account details retrieved from the backend identity service
            </p>
          </div>
          <div style={{ display: "flex", gap: "10px", flexWrap: "wrap" }}>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={handleRefresh}
              disabled={isRefreshing}
            >
              <RefreshCw size={14} className={isRefreshing ? "spin" : ""} />
              {isRefreshing ? "Refreshing..." : "Refresh Profile"}
            </button>
            <button type="button" className="btn btn-primary btn-sm" onClick={handleLogout}>
              <LogOut size={14} />
              Sign Out
            </button>
          </div>
        </div>

        <div className="panel-body">
          <dl
            style={{
              margin: 0,
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
              gap: "24px",
            }}
          >
            <div>
              <dt
                style={{
                  fontSize: "12px",
                  fontWeight: 600,
                  textTransform: "uppercase",
                  letterSpacing: "0.05em",
                  color: "var(--color-text-secondary)",
                }}
              >
                Full Name
              </dt>
              <dd style={{ margin: "6px 0 0", fontSize: "15px", fontWeight: 500 }}>
                {user?.full_name || "—"}
              </dd>
            </div>

            <div>
              <dt
                style={{
                  fontSize: "12px",
                  fontWeight: 600,
                  textTransform: "uppercase",
                  letterSpacing: "0.05em",
                  color: "var(--color-text-secondary)",
                }}
              >
                Email Address
              </dt>
              <dd style={{ margin: "6px 0 0", fontSize: "15px", fontWeight: 500 }}>
                {user?.email || "—"}
              </dd>
            </div>

            <div>
              <dt
                style={{
                  fontSize: "12px",
                  fontWeight: 600,
                  textTransform: "uppercase",
                  letterSpacing: "0.05em",
                  color: "var(--color-text-secondary)",
                }}
              >
                Account Status
              </dt>
              <dd style={{ margin: "6px 0 0" }}>
                <StatusBadge variant={user?.is_active ? "success" : "error"}>
                  {user?.is_active ? "Active" : "Inactive"}
                </StatusBadge>
              </dd>
            </div>

            <div>
              <dt
                style={{
                  fontSize: "12px",
                  fontWeight: 600,
                  textTransform: "uppercase",
                  letterSpacing: "0.05em",
                  color: "var(--color-text-secondary)",
                }}
              >
                Registered On
              </dt>
              <dd className="tabular" style={{ margin: "6px 0 0", fontSize: "14px" }}>
                {formatDateTime(user?.created_at)}
              </dd>
            </div>

            <div>
              <dt
                style={{
                  fontSize: "12px",
                  fontWeight: 600,
                  textTransform: "uppercase",
                  letterSpacing: "0.05em",
                  color: "var(--color-text-secondary)",
                }}
              >
                User Identifier
              </dt>
              <dd
                className="mono"
                style={{
                  margin: "6px 0 0",
                  fontSize: "12.5px",
                  color: "var(--color-text-secondary)",
                  wordBreak: "break-all",
                }}
              >
                {user?.id || "—"}
              </dd>
            </div>
          </dl>

          <div className="callout callout-info" style={{ marginTop: "28px" }}>
            <ShieldCheck size={17} style={{ flexShrink: 0, marginTop: "2px" }} />
            <div>
              Your analyses and history records are isolated to this account via JWT bearer
              authentication. Sign out when finishing on shared workstations.
            </div>
          </div>
        </div>
      </section>
    </>
  );
}
