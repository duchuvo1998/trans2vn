/**
 * Trans2VN Endpoint Discovery Control Plane (Cloudflare Workers + KV).
 *
 * Returns JSON strictly matching `contracts/endpoints.schema.json` so Browser Extension,
 * iOS, and Desktop clients can perform ordered failover (< 3s):
 *   1. Local Sidecar (ws://127.0.0.1:8765)
 *   2. Home PC via Cloudflare Named Tunnel (wss://home.<domain>/ws)
 *   3. Oracle Cloud Always Free A1 (wss://oci.<domain>/ws)
 */

const KV_KEY = "endpoints_registry_v1";

export const DEFAULT_REGISTRY = {
  version: 1,
  ttlSec: 300,
  endpoints: [
    {
      id: "local",
      url: "ws://127.0.0.1:8765",
      priority: 1,
      lanes: ["nmt", "asr"],
      audioCodec: "pcm16",
      healthy: true,
    },
    {
      id: "home",
      url: "wss://home.example.com/ws",
      priority: 2,
      lanes: ["nmt", "asr"],
      audioCodec: "opus",
      healthy: true,
    },
    {
      id: "oci",
      url: "wss://oci.example.com/ws",
      priority: 3,
      lanes: ["nmt", "asr"],
      audioCodec: "opus",
      healthy: true,
    },
  ],
};

const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, PUT, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization",
};

function jsonResponse(payload, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...CORS_HEADERS,
      ...extraHeaders,
    },
  });
}

function isValidRegistry(data) {
  if (!data || typeof data !== "object" || Array.isArray(data)) return false;
  if (!Number.isInteger(data.version) || data.version < 1) return false;
  if (!Number.isInteger(data.ttlSec) || data.ttlSec < 10 || data.ttlSec > 3600) return false;
  if (!Array.isArray(data.endpoints) || data.endpoints.length < 1) return false;

  const allowedRoot = new Set(["version", "ttlSec", "endpoints"]);
  for (const key of Object.keys(data)) {
    if (!allowedRoot.has(key)) return false;
  }

  const allowedEp = new Set(["id", "url", "priority", "lanes", "audioCodec", "healthy"]);
  for (const ep of data.endpoints) {
    if (!ep || typeof ep !== "object" || Array.isArray(ep)) return false;
    for (const key of Object.keys(ep)) {
      if (!allowedEp.has(key)) return false;
    }
    if (typeof ep.id !== "string" || ep.id.length < 1) return false;
    if (typeof ep.url !== "string" || !/^wss?:\/\//.test(ep.url)) return false;
    if (!Number.isInteger(ep.priority) || ep.priority < 1) return false;
    if (
      !Array.isArray(ep.lanes) ||
      ep.lanes.length < 1 ||
      !ep.lanes.every((l) => l === "nmt" || l === "asr")
    ) {
      return false;
    }
    if (ep.audioCodec !== undefined && ep.audioCodec !== "pcm16" && ep.audioCodec !== "opus") {
      return false;
    }
    if (ep.healthy !== undefined && typeof ep.healthy !== "boolean") return false;
  }
  return true;
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    if (url.pathname === "/health" && request.method === "GET") {
      return jsonResponse({ status: "ok" }, 200, { "Cache-Control": "no-store" });
    }

    if (url.pathname === "/endpoints" && request.method === "GET") {
      let registry = DEFAULT_REGISTRY;
      if (env && env.ENDPOINTS_KV) {
        const stored = await env.ENDPOINTS_KV.get(KV_KEY, "json");
        if (isValidRegistry(stored)) {
          registry = stored;
        }
      }
      // Sort endpoints by ascending priority for deterministic failover
      const sorted = {
        version: registry.version,
        ttlSec: registry.ttlSec,
        endpoints: [...registry.endpoints].sort((a, b) => a.priority - b.priority),
      };
      return jsonResponse(sorted, 200, {
        "Cache-Control": `public, max-age=${Math.min(sorted.ttlSec, 300)}`,
      });
    }

    if (url.pathname === "/endpoints" && request.method === "PUT") {
      const expectedToken = env && env.ADMIN_TOKEN;
      const authHeader = request.headers.get("Authorization") || "";
      if (!expectedToken || authHeader !== `Bearer ${expectedToken}`) {
        return jsonResponse({ error: "unauthorized" }, 401);
      }

      let body;
      try {
        body = await request.json();
      } catch {
        return jsonResponse({ error: "invalid_json" }, 400);
      }

      if (!isValidRegistry(body)) {
        return jsonResponse({ error: "schema_validation_failed" }, 400);
      }

      if (env && env.ENDPOINTS_KV) {
        await env.ENDPOINTS_KV.put(KV_KEY, JSON.stringify(body));
      }
      return jsonResponse({ updated: true, version: body.version }, 200);
    }

    return jsonResponse({ error: "not_found" }, 404);
  },
};
