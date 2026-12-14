export function Spinner({ label = "Loading..." }: { label?: string }) {
  return (
    <div
      className="flex items-center gap-2.5 text-xs font-mono text-[var(--text-secondary)]"
      role="status"
      aria-live="polite"
    >
      <span className="h-3.5 w-3.5 rounded-full border-2 border-[var(--border-strong)] border-t-[var(--accent-signal)] animate-spin motion-reduce:animate-none" />
      <span>{label}</span>
    </div>
  );
}

export function EmptyState({
  title,
  message,
  action,
}: {
  title: string;
  message: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="border border-dashed border-[var(--border-strong)] bg-[var(--bg-inset)] rounded-[var(--radius-sm)] px-6 py-8 text-center space-y-2.5">
      <p className="text-sm font-medium text-[var(--text-primary)]">{title}</p>
      <p className="text-xs text-[var(--text-secondary)] max-w-md mx-auto leading-relaxed">
        {message}
      </p>
      {action && <div className="pt-1">{action}</div>}
    </div>
  );
}

export function ErrorState({
  message,
  onRetry,
}: {
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div
      className="border border-[var(--accent-rose)]/40 bg-[var(--accent-rose)]/5 rounded-[var(--radius-sm)] px-4 py-3 text-xs space-y-2"
      role="alert"
    >
      <p className="font-semibold text-[#fb7185]">Request error</p>
      <p className="text-[var(--text-primary)]/90 leading-relaxed">{message}</p>
      {onRetry && (
        <button type="button" onClick={onRetry} className="btn-danger">
          Retry
        </button>
      )}
    </div>
  );
}
