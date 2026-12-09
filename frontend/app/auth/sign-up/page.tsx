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
    <main className="min-h-screen bg-[#0B0E14] text-[#E6EDF3] flex items-center justify-center p-4">
      <div className="w-full max-w-sm border border-[#1F2735] bg-[#121722] rounded-md p-6 space-y-5">
        <div className="flex items-center gap-3">
          <BrandLogo className="h-8 w-auto shrink-0 text-[#2DD4BF]" />
          <div>
            <span className="text-xs font-mono uppercase tracking-widest text-[#2DD4BF]">
              RF Workbench
            </span>
            <h1 className="text-xl font-semibold">Create account</h1>
          </div>
        </div>
        <p className="text-xs text-[#8B949E]">
          Register with Neon Managed Auth.
        </p>

        <form onSubmit={handleSubmit} className="space-y-4">
          <label className="block space-y-1.5 text-xs">
            <span className="text-[#8B949E]">Name</span>
            <input
              type="text"
              required
              value={name}
              onChange={(e) => setName(e.target.value)}
              className="w-full rounded bg-[#0B0E14] border border-[#1F2735] px-3 py-2 text-sm text-[#E6EDF3] focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
            />
          </label>
          <label className="block space-y-1.5 text-xs">
            <span className="text-[#8B949E]">Email</span>
            <input
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="w-full rounded bg-[#0B0E14] border border-[#1F2735] px-3 py-2 text-sm text-[#E6EDF3] focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
            />
          </label>
          <label className="block space-y-1.5 text-xs">
            <span className="text-[#8B949E]">Password (min 8 chars)</span>
            <input
              type="password"
              required
              minLength={8}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full rounded bg-[#0B0E14] border border-[#1F2735] px-3 py-2 text-sm text-[#E6EDF3] focus:outline-none focus:ring-2 focus:ring-[#2DD4BF]"
            />
          </label>

          {error && (
            <p className="text-xs text-[#FB7185]" role="alert">
              {error}
            </p>
          )}

          <button
            type="submit"
            disabled={loading || googleLoading}
            className="w-full py-2 rounded bg-[#2DD4BF] text-[#0B0E14] text-sm font-semibold hover:opacity-90 disabled:opacity-50"
          >
            {loading ? "Creating account..." : "Create account"}
          </button>
        </form>

        <div className="relative flex items-center py-1">
          <div className="flex-grow border-t border-[#1F2735]" />
          <span className="shrink mx-3 text-[11px] uppercase tracking-wider text-[#8B949E]">
            or
          </span>
          <div className="flex-grow border-t border-[#1F2735]" />
        </div>

        <button
          type="button"
          disabled={loading || googleLoading}
          onClick={handleGoogleSignUp}
          className="w-full py-2 px-3 rounded border border-[#1F2735] bg-[#0B0E14] text-sm font-medium text-[#E6EDF3] hover:border-[#2DD4BF] disabled:opacity-50 flex items-center justify-center gap-2.5 transition-colors"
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

        <p className="text-xs text-[#8B949E] text-center">
          Already have an account?{" "}
          <Link href="/auth/sign-in" className="text-[#2DD4BF] hover:underline">
            Sign in
          </Link>
        </p>
      </div>
    </main>
  );
}
