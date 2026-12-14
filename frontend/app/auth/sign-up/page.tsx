"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState, type FormEvent } from "react";
import { BrandLogo } from "@/components/common/BrandLogo";
import { authClient } from "@/lib/auth/client";

export default function SignUpPage() {
  const router = useRouter();
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [googleLoading, setGoogleLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleGoogleSignUp() {
    setGoogleLoading(true);
    setError(null);
    try {
      const { error: authErr } = await authClient.signIn.social({
        provider: "google",
        callbackURL: "/welcome",
      });
      if (authErr) {
        setError(authErr.message ?? "Google sign up failed.");
        setGoogleLoading(false);
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Google sign up failed.");
      setGoogleLoading(false);
    }
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const { error: authErr } = await authClient.signUp.email({
        name,
        email,
        password,
      });
      if (authErr) {
        setError(authErr.message ?? "Sign up failed.");
        return;
      }
      router.push("/welcome");
      router.refresh();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Sign up failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="min-h-screen bg-[var(--bg-canvas)] text-[var(--text-primary)] flex items-center justify-center p-4">
      <div className="w-full max-w-sm instrument-panel p-6 space-y-5">
        <div className="flex items-center gap-3">
          <BrandLogo className="h-7 w-auto shrink-0 text-[var(--accent-signal)]" />
          <div>
            <span className="text-[10px] font-mono tracking-wider text-[var(--text-muted)]">
              RF WORKBENCH
            </span>
            <h1 className="text-lg font-semibold leading-tight">Create account</h1>
          </div>
        </div>
        <p className="text-xs text-[var(--text-secondary)]">
          Register to save captures, analyses, and reports.
        </p>

        <form onSubmit={handleSubmit} className="space-y-3.5">
          <label className="block space-y-1 text-xs">
            <span className="text-[var(--text-secondary)]">Name</span>
            <input
              type="text"
              required
              value={name}
              onChange={(e) => setName(e.target.value)}
              className="field-input"
            />
          </label>
          <label className="block space-y-1 text-xs">
            <span className="text-[var(--text-secondary)]">Email</span>
            <input
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="field-input"
            />
          </label>
          <label className="block space-y-1 text-xs">
            <span className="text-[var(--text-secondary)]">Password (min 8 chars)</span>
            <input
              type="password"
              required
              minLength={8}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="field-input"
            />
          </label>

          {error && (
            <p className="text-xs text-[#fb7185]" role="alert">
              {error}
            </p>
          )}

          <button
            type="submit"
            disabled={loading || googleLoading}
            className="btn-primary w-full py-2"
          >
            {loading ? "Creating account..." : "Create account"}
          </button>
        </form>

        <div className="relative flex items-center py-0.5">
          <div className="flex-grow border-t border-[var(--border-subtle)]" />
          <span className="shrink mx-3 text-[11px] text-[var(--text-muted)]">
            or
          </span>
          <div className="flex-grow border-t border-[var(--border-subtle)]" />
        </div>

        <button
          type="button"
          disabled={loading || googleLoading}
          onClick={handleGoogleSignUp}
          className="btn-secondary w-full py-2"
        >
          <svg className="h-4 w-4" viewBox="0 0 24 24" aria-hidden="true">
            <path
              fill="#4285F4"
              d="M23.745 12.27c0-.7-.06-1.4-.19-2.07H12v4.51h6.6c-.29 1.52-1.14 2.82-2.4 3.68v3.05h3.88c2.27-2.09 3.665-5.17 3.665-9.17Z"
            />
            <path
              fill="#34A853"
              d="M12 24c3.24 0 5.95-1.08 7.93-2.91l-3.88-3.05c-1.08.72-2.45 1.16-4.05 1.16-3.12 0-5.77-2.11-6.72-4.96H1.29v3.14C3.26 21.3 7.31 24 12 24Z"
            />
            <path
              fill="#FBBC05"
              d="M5.28 14.24c-.24-.72-.38-1.49-.38-2.24s.14-1.52.38-2.24V6.62H1.29C.47 8.24 0 10.06 0 12s.47 3.76 1.29 5.38l3.99-3.14Z"
            />
            <path
              fill="#EA4335"
              d="M12 4.75c1.77 0 3.35.61 4.6 1.8l3.42-3.42C17.95 1.19 15.24 0 12 0 7.31 0 3.26 2.7 1.29 6.62l3.99 3.14c.95-2.85 3.6-4.96 6.72-4.96Z"
            />
          </svg>
          <span>{googleLoading ? "Redirecting to Google..." : "Continue with Google"}</span>
        </button>

        <p className="text-xs text-[var(--text-secondary)] text-center">
          Already have an account?{" "}
          <Link href="/auth/sign-in" className="text-[var(--accent-signal)] hover:underline">
            Sign in
          </Link>
        </p>
      </div>
    </main>
  );
}
