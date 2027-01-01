/** Everything the page asks the InsuranceIQ API for. */

export type Citation = { document: string; article_id: string; title: string };

export type Answer = {
  answer: string;
  citations: Citation[];
  grounded: boolean;
  refused: boolean;
  request_id: string | null;
};

export type Article = { document: string; article_id: string; sections: string[] };

type StreamEvent =
  | { type: "draft"; text: string }
  | ({ type: "final" } & Answer)
  | { type: "error"; detail: string };

const UNREACHABLE = "Sunucuya ulaşılamıyor. Bağlantınızı kontrol edip tekrar deneyin.";
const UNEXPECTED = "Beklenmeyen bir yanıt alındı. Lütfen tekrar deneyin.";

/** A failed request, with a Turkish message that can be shown as it is. */
export class ApiError extends Error {}

async function request(path: string, init?: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch (error) {
    if (init?.signal?.aborted) throw error;
    throw new ApiError(UNREACHABLE);
  }
  if (response.ok) return response;
  const body = await response.json().catch(() => null);
  // FastAPI sends a list for validation errors; only plain strings are meant for readers.
  throw new ApiError(typeof body?.detail === "string" ? body.detail : UNEXPECTED);
}

function postJson(path: string, body: unknown, signal?: AbortSignal): Promise<Response> {
  return request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
}

/** Split a byte stream into lines; network chunks may end in the middle of a letter. */
async function* lines(stream: ReadableStream<Uint8Array>): AsyncGenerator<string> {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let rest = "";
  for (;;) {
    const { done, value } = await reader.read();
    rest += decoder.decode(value, { stream: !done });
    const parts = rest.split("\n");
    rest = parts.pop() ?? "";
    yield* parts;
    if (done) break;
  }
  if (rest) yield rest;
}

/**
 * Ask a question. `onDraft` receives the whole draft so far each time it grows; the draft has
 * not been checked against the sources, so the returned answer must replace it.
 */
export async function askQuestion(
  question: string,
  onDraft: (text: string) => void,
  signal?: AbortSignal,
): Promise<Answer> {
  const response = await postJson("/ask/stream", { question }, signal);
  if (!response.body) throw new ApiError(UNEXPECTED);
  let draft = "";
  try {
    for await (const line of lines(response.body)) {
      const event = JSON.parse(line) as StreamEvent;
      if (event.type === "draft") onDraft((draft += event.text));
      else if (event.type === "error") throw new ApiError(event.detail);
      else return event;
    }
  } catch (error) {
    if (error instanceof ApiError || signal?.aborted) throw error;
    throw new ApiError(UNREACHABLE);
  }
  // The connection closed before the checked answer came; a draft alone must not pass as one.
  throw new ApiError(UNEXPECTED);
}

export async function fetchArticle(citation: Citation, signal?: AbortSignal): Promise<Article> {
  const path = [citation.document, citation.article_id].map(encodeURIComponent).join("/");
  return (await request(`/articles/${path}`, { signal })).json();
}

export async function sendFeedback(requestId: string, helpful: boolean): Promise<void> {
  await postJson("/feedback", { request_id: requestId, helpful });
}
