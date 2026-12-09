import assert from "node:assert/strict";
import test from "node:test";
import { ApiError, request } from "../services/api.ts";

test("request parses backend {detail, code} error payloads into ApiError", async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = (async () =>
    new Response(
      JSON.stringify({
        detail: "Signal has 256 samples; minimum required is 1024.",
        code: "signal_too_short",
      }),
      { status: 422, headers: { "Content-Type": "application/json" } },
    )) as typeof fetch;

  try {
    await assert.rejects(
      () => request("/api/signals/upload"),
      (err: unknown) => {
        assert.ok(err instanceof ApiError);
        assert.equal(err.status, 422);
        assert.equal(err.code, "signal_too_short");
        assert.match(err.message, /1024/);
        return true;
      },
    );
  } finally {
    globalThis.fetch = originalFetch;
  }
});
