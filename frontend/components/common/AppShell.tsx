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
    <div className="min-h-screen flex flex-col md:flex-row bg-[#0B0E14] text-[#E6EDF3]">
      <aside
        aria-label="Primary navigation"
        className="w-full md:w-56 shrink-0 border-b md:border-b-0 md:border-r border-[#1F2735] bg-[#121722] flex flex-col justify-between"
      >
        <div>
          <div className="px-4 py-4 border-b border-[#1F2735]">
            <Link
              href="/dashboard"
              className="flex items-center gap-2.5 focus:outline-none focus:ring-2 focus:ring-[#2DD4BF] rounded"
            >
              <BrandLogo className="h-7 w-auto shrink-0 text-[#2DD4BF]" />
              <div>
                <span className="text-[10px] font-mono uppercase tracking-widest text-[#2DD4BF]">
                  RF Workbench
                </span>
                <span className="block text-sm font-semibold text-[#E6EDF3] leading-tight">
                  Spectrum Intelligence
                </span>
              </div>
            </Link>
          </div>

          <nav className="p-2 flex md:flex-col gap-1 overflow-x-auto">
            {NAV_ITEMS.map((item) => {
              const active =
                pathname === item.href || pathname.startsWith(`${item.href}/`);
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  className={`px-3 py-2 rounded text-sm font-medium whitespace-nowrap transition-colors focus:outline-none focus:ring-2 focus:ring-[#2DD4BF] ${
                    active
                      ? "bg-[#2DD4BF]/10 text-[#2DD4BF] border border-[#2DD4BF]/30"
                      : "text-[#8B949E] hover:text-[#E6EDF3] hover:bg-[#1F2735]/40 border border-transparent"
                  }`}
                >
                  {item.label}
                </Link>
              );
            })}
          </nav>
        </div>

        <div className="hidden md:block p-4 border-t border-[#1F2735] space-y-2 text-xs">
          <div className="flex items-center justify-between">
            <span className="text-[#8B949E]">API Status</span>
            {offline ? (
              <span className="font-mono text-[#FB7185]">offline</span>
            ) : health ? (
              <span className="font-mono text-[#2DD4BF]">online</span>
            ) : (
              <span className="font-mono text-[#8B949E]">checking</span>
            )}
          </div>
          {health && (
            <div className="font-mono text-[11px] text-[#8B949E] space-y-0.5">
              <div>
                DB: {health.database ?? "ok"}
                {health.alembic_revision
                  ? ` (${health.alembic_revision.slice(0, 8)})`
                  : ""}
              </div>
              <div>Storage: {health.object_storage ?? "disabled"}</div>
              <div>
                RF: {health.models_loaded.random_forest ? "ready" : "missing"}
              </div>
              <div>SVM: {health.models_loaded.svm ? "ready" : "missing"}</div>
              <div>
                IForest: {health.models_loaded.anomaly ? "ready" : "missing"}
              </div>
            </div>
          )}
          <div className="pt-2 border-t border-[#1F2735]">
            {session?.user ? (
              <div className="flex items-center justify-between gap-2">
                <span className="truncate text-[#E6EDF3]" title={session.user.email}>
                  {session.user.name || session.user.email}
                </span>
                <button
                  type="button"
                  onClick={async () => {
                    await authClient.signOut();
                    router.push("/auth/sign-in");
                    router.refresh();
                  }}
                  className="text-[#FB7185] hover:underline shrink-0"
                >
                  Sign out
                </button>
              </div>
            ) : (
              <Link
                href="/auth/sign-in"
                className="text-[#2DD4BF] hover:underline"
              >
                Sign in
              </Link>
            )}
          </div>
        </div>
      </aside>

      <div className="flex-1 flex flex-col min-w-0">
        <main className="flex-1 p-4 md:p-6 max-w-[1440px] w-full mx-auto">
          {children}
        </main>
        <footer className="border-t border-[#1F2735] px-4 md:px-6 py-3 text-[11px] text-[#8B949E] flex flex-wrap items-center justify-between gap-2">
          <span>
            Estimates, not calibrated measurements · Models trained on synthetic
            IQ data
          </span>
          <span>
            Anomaly = statistically unusual vs. training data, not malicious
            activity
          </span>
        </footer>
      </div>
    </div>
  );
}
