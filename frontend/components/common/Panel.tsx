import type { ReactNode } from "react";

interface PanelProps {
  title?: string;
  subtitle?: string;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
}

export function Panel({
  title,
  subtitle,
  action,
  children,
  className = "",
}: PanelProps) {
  return (
    <section
      className={`border border-[#1F2735] bg-[#121722] rounded-md ${className}`}
    >
      {(title || action) && (
        <header className="flex items-center justify-between gap-3 px-4 py-3 border-b border-[#1F2735]">
          <div>
            {title && (
              <h2 className="text-sm font-semibold tracking-tight text-[#E6EDF3]">
                {title}
              </h2>
            )}
            {subtitle && (
              <p className="text-xs text-[#8B949E] mt-0.5">{subtitle}</p>
            )}
          </div>
          {action && <div className="shrink-0">{action}</div>}
        </header>
      )}
      <div className="p-4">{children}</div>
    </section>
  );
}
