import { AlertCircle, RefreshCw } from "lucide-react";

export default function ErrorBanner({ message, onRetry }) {
  if (!message) return null;

  return (
    <div className="callout callout-error" role="alert">
      <AlertCircle size={17} style={{ flexShrink: 0, marginTop: "2px" }} />
      <div style={{ flex: 1 }}>{message}</div>
      {typeof onRetry === "function" && (
        <button type="button" className="btn btn-secondary btn-sm" onClick={onRetry}>
          <RefreshCw size={14} />
          Retry
        </button>
      )}
    </div>
  );
}
