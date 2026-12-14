"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState, type ReactNode } from "react";
import { authClient } from "@/lib/auth/client";
import { BrandLogo } from "@/components/common/BrandLogo";
import { getHealth } from "@/services/api";
import type { HealthResponse } from "@/types/api";

const NAV_ITEMS = [
  { href: "/dashboard", label: "Dashboard" },
  { href: "/analyzer", label: "Analyzer" },
  { href: "/multi-signal", label: "Multi-Signal" },
  { href: "/classification", label: "Classification" },
  { href: "/anomalies", label: "Anomalies" },
  { href: "/history", label: "History" },
];

export function AppShell({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const { data: session } = authClient.useSession();
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    getHealth(controller.signal)
      .then((res) => {
        setHealth(res);
        setOffline(false);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setOffline(true);
      });
    return () => controller.abort();
  }, []);

  return (
    <div className="min-h-screen flex flex-col md:flex-row bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      <aside
        aria-label="Primary navigation"
        className="w-full md:w-56 shrink-0 border-b md:border-b-0 md:border-r border-[var(--border-subtle)] bg-[var(--bg-surface)] flex flex-col justify-between"
      >
        <div>
          <div className="px-4 py-3.5 border-b border-[var(--border-subtle)]">
            <Link
              href="/dashboard"
              className="flex items-center gap-2.5 focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent-signal)] rounded-[var(--radius-sm)]"
            >
              <BrandLogo className="h-6 w-auto shrink-0 text-[var(--accent-signal)]" />
              <div className="min-w-0">
                <span className="block text-[10px] font-mono tracking-wider text-[var(--text-muted)]">
                  RF WORKBENCH
                </span>
                <span className="block text-sm font-semibold text-[var(--text-primary)] leading-tight truncate">
                  Spectrum Intelligence
                </span>
              </div>
            </Link>
          </div>

          <nav className="p-2 flex md:flex-col gap-0.5 overflow-x-auto">
            {NAV_ITEMS.map((item) => {
              const active =
                pathname === item.href || pathname.startsWith(`${item.href}/`);
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  className={`px-3 py-2 text-[13px] font-medium whitespace-nowrap transition-colors rounded-[var(--radius-sm)] md:rounded-l-none md:border-l-2 focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent-signal)] ${
                    active
                      ? "bg-[var(--bg-elevated)] text-[var(--text-primary)] border-b-2 md:border-b-0 border-[var(--accent-signal)]"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-elevated)]/50 border-transparent"
                  }`}
                >
                  {item.label}
                </Link>
              );
            })}
          </nav>
        </div>

        <div className="hidden md:block p-3.5 border-t border-[var(--border-subtle)] space-y-2.5 text-xs">
          <div className="flex items-center justify-between">
            <span className="text-[var(--text-secondary)]">Engine</span>
            <span className="inline-flex items-center gap-1.5 font-mono text-[11px] tabular-nums">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  offline
                    ? "bg-[var(--accent-rose)]"
                    : health
                      ? "bg-[var(--accent-emerald)]"
                      : "bg-[var(--text-muted)]"
                }`}
              />
              <span
                className={
                  offline
                    ? "text-[#fb7185]"
                    : health
                      ? "text-[var(--text-primary)]"
                      : "text-[var(--text-muted)]"
                }
              >
                {offline ? "offline" : health ? "online" : "checking"}
              </span>
            </span>
          </div>
          {health && (
            <div className="font-mono text-[11px] text-[var(--text-muted)] space-y-0.5 tabular-nums">
              <div className="flex justify-between">
                <span>DB</span>
                <span className="text-[var(--text-secondary)]">
                  {health.database ?? "ok"}
                </span>
              </div>
              <div className="flex justify-between">
                <span>Store</span>
                <span className="text-[var(--text-secondary)]">
                  {health.object_storage ?? "disabled"}
                </span>
              </div>
              <div className="flex justify-between">
                <span>Models</span>
                <span className="text-[var(--text-secondary)]">
                  {[
                    health.models_loaded.random_forest ? "RF" : null,
                    health.models_loaded.svm ? "SVM" : null,
                    health.models_loaded.anomaly ? "IF" : null,
                  ]
                    .filter(Boolean)
                    .join(" · ") || "none"}
                </span>
              </div>
            </div>
          )}
          <div className="pt-2.5 border-t border-[var(--border-subtle)]">
            {session?.user ? (
              <div className="flex items-center justify-between gap-2">
                <span
                  className="truncate text-[var(--text-secondary)]"
                  title={session.user.email}
                >
                  {session.user.name || session.user.email}
                </span>
                <button
                  type="button"
                  onClick={async () => {
                    await authClient.signOut();
                    router.push("/auth/sign-in");
                    router.refresh();
                  }}
                  className="text-[#fb7185] hover:underline shrink-0 text-[11px]"
                >
                  Sign out
                </button>
              </div>
            ) : (
              <Link
                href="/auth/sign-in"
                className="text-[var(--accent-signal)] hover:underline"
              >
                Sign in
              </Link>
            )}
          </div>
        </div>
      </aside>

      <div className="flex-1 flex flex-col min-w-0">
        <main className="flex-1 px-4 py-5 md:px-7 md:py-6 max-w-[1440px] w-full mx-auto">
          {children}
        </main>
        <footer className="border-t border-[var(--border-subtle)] px-4 md:px-7 py-2.5 text-[11px] text-[var(--text-muted)] flex flex-wrap items-center justify-between gap-2">
          <span>
            DSP metrics are estimates on finite windows; classifiers trained on
            RadioML 2016.10A and synthetic IQ.
          </span>
          <span>
            Anomaly scores reflect statistical deviation from training data.
          </span>
        </footer>
      </div>
    </div>
  );
}
