import { NextRequest } from "next/server";
import { auth } from "@/lib/auth/server";

const BACKEND_ORIGIN =
  process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

async function proxyRequest(
  req: NextRequest,
  context: { params: Promise<{ path: string[] }> },
): Promise<Response> {
  const { data: session } = await auth.getSession();
  if (!session?.user?.id) {
    return Response.json(
      { detail: "Authentication required.", code: "unauthorized" },
      { status: 401 },
    );
  }

  const { path } = await context.params;
  const targetUrl = new URL(
    `${BACKEND_ORIGIN}/${path.join("/")}${req.nextUrl.search}`,
  );

  const headers = new Headers();
  const contentType = req.headers.get("content-type");
  if (contentType) {
    headers.set("content-type", contentType);
  }
  headers.set("X-User-Id", session.user.id);

  const hasBody = !["GET", "HEAD"].includes(req.method);
  const body = hasBody ? await req.arrayBuffer() : undefined;

  let upstream: Response;
  try {
    upstream = await fetch(targetUrl, {
      method: req.method,
      headers,
      body,
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : "Unknown upstream error";
    return Response.json(
      {
        detail: `Backend server unreachable at ${BACKEND_ORIGIN}: ${message}`,
        code: "bad_gateway",
      },
      { status: 502 },
    );
  }

  const respHeaders = new Headers();
  const upCt = upstream.headers.get("content-type");
  if (upCt) respHeaders.set("content-type", upCt);
  const upCd = upstream.headers.get("content-disposition");
  if (upCd) respHeaders.set("content-disposition", upCd);

  return new Response(upstream.body, {
    status: upstream.status,
    headers: respHeaders,
  });
}

export const GET = proxyRequest;
export const POST = proxyRequest;
export const PUT = proxyRequest;
export const DELETE = proxyRequest;
export const PATCH = proxyRequest;
