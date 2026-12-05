export default function EmptyState({ icon: Icon, title, description, action }) {
  return (
    <div
      style={{
        padding: "48px 24px",
        textAlign: "center",
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: "10px",
      }}
    >
      {Icon && (
        <div
          style={{
            width: "44px",
            height: "44px",
            borderRadius: "8px",
            backgroundColor: "var(--color-primary-soft)",
            color: "var(--color-primary)",
            display: "inline-flex",
            alignItems: "center",
            justifyContent: "center",
            marginBottom: "4px",
          }}
        >
          <Icon size={20} />
        </div>
      )}
      <h3 style={{ margin: 0, fontSize: "15px", fontWeight: 600, color: "var(--color-primary)" }}>
        {title}
      </h3>
      {description && (
        <p
          style={{
            margin: 0,
            maxWidth: "420px",
            fontSize: "13.5px",
            color: "var(--color-text-secondary)",
          }}
        >
          {description}
        </p>
      )}
      {action && <div style={{ marginTop: "10px" }}>{action}</div>}
    </div>
  );
}
