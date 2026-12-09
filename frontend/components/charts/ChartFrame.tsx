import type { ReactNode } from "react";
import { Panel } from "@/components/common/Panel";
import { ErrorState, Spinner } from "@/components/common/States";

interface ChartFrameProps {
  title: string;
  subtitle?: string;
  action?: ReactNode;
  loading?: boolean;
  error?: string | null;
  onRetry?: () => void;
  ariaLabel: string;
  children: ReactNode;
}

export function ChartFrame({
  title,
  subtitle,
  action,
  loading = false,
  error = null,
  onRetry,
  ariaLabel,
  children,
}: ChartFrameProps) {
  return (
    <Panel title={title} subtitle={subtitle} action={action}>
      <div aria-label={ariaLabel} role="region">
        {loading ? (
          <div className="h-64 flex items-center justify-center bg-[#0B0E14] rounded border border-[#1F2735]">
            <Spinner label="Computing trace..." />
          </div>
        ) : error ? (
          <ErrorState message={error} onRetry={onRetry} />
        ) : (
          children
        )}
      </div>
    </Panel>
  );
}
