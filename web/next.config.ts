import type { NextConfig } from "next";
import { PHASE_DEVELOPMENT_SERVER } from "next/constants";

// Production is a static export that FastAPI serves from its own address, so the browser talks
// to one origin and the deployment needs no Node server. Only `next dev` proxies to the API.
const API_URL = process.env.API_URL ?? "http://localhost:8000";

export default function config(phase: string): NextConfig {
  if (phase !== PHASE_DEVELOPMENT_SERVER) return { output: "export" };
  return {
    rewrites: async () =>
      ["/ask/:path*", "/articles/:path*", "/feedback"].map((source) => ({
        source,
        destination: `${API_URL}${source}`,
      })),
  };
}
