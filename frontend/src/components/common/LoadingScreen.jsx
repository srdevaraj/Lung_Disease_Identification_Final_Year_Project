import { Loader2 } from "lucide-react";

export default function LoadingScreen({ message = "Loading..." }) {
  return (
    <div
      role="status"
      aria-live="polite"
      style={{
        minHeight: "100vh",
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "center",
        gap: "12px",
        backgroundColor: "var(--color-bg)",
        color: "var(--color-text-secondary)",
        padding: "24px",
      }}
    >
      <Loader2 size={24} className="spin" style={{ color: "var(--color-accent)" }} />
      <span style={{ fontSize: "13.5px", fontWeight: 500 }}>{message}</span>
    </div>
  );
}
