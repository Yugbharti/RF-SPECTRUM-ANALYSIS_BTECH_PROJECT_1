export function Spinner({ label = "Loading..." }: { label?: string }) {
  return (
    <div
      className="flex items-center gap-2.5 text-sm text-[#8B949E]"
      role="status"
      aria-live="polite"
    >
      <span className="h-4 w-4 rounded-full border-2 border-[#1F2735] border-t-[#2DD4BF] animate-spin motion-reduce:animate-none" />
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
    <div className="border border-dashed border-[#1F2735] rounded-md p-8 text-center space-y-3">
      <p className="text-sm font-medium text-[#E6EDF3]">{title}</p>
      <p className="text-xs text-[#8B949E] max-w-md mx-auto">{message}</p>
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
      className="border border-[#FB7185]/40 bg-[#FB7185]/5 rounded-md p-4 text-sm space-y-2"
      role="alert"
    >
      <p className="font-medium text-[#FB7185]">Operation failed</p>
      <p className="text-xs text-[#E6EDF3]/90">{message}</p>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="px-3 py-1.5 text-xs font-medium rounded border border-[#FB7185]/50 text-[#FB7185] hover:bg-[#FB7185]/10 focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
        >
          Retry
        </button>
      )}
    </div>
  );
}
