import { vi } from "vitest";

/** A streamed API response whose bytes arrive in pieces of `size`, cutting letters in half. */
export function streamOf(events: object[], size = 7): Response {
  const bytes = new TextEncoder().encode(events.map((e) => `${JSON.stringify(e)}\n`).join(""));
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (let at = 0; at < bytes.length; at += size) controller.enqueue(bytes.slice(at, at + size));
      controller.close();
    },
  });
  return new Response(body);
}

export const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });

/** Replace fetch with one handler per path prefix. */
export function mockApi(handlers: Record<string, (init?: RequestInit) => Response | Promise<Response>>) {
  const mock = vi.fn(async (path: string, init?: RequestInit) => {
    const key = Object.keys(handlers).find((prefix) => path.startsWith(prefix));
    if (!key) throw new Error(`unexpected request: ${path}`);
    return handlers[key]!(init);
  });
  vi.stubGlobal("fetch", mock);
  return mock;
}

export const FINAL = {
  type: "final",
  answer: "İki yıldır (Kasko C.10).\n\nNot: Bu yanıt bilgilendirme amaçlıdır.",
  citations: [{ document: "Kasko", article_id: "C.10", title: "Zamanaşımı" }],
  grounded: true,
  refused: false,
  request_id: "a".repeat(32),
};
