import { afterEach, expect, test, vi } from "vitest";
import { ApiError, askQuestion, fetchArticle } from "@/lib/api";
import { FINAL, json, mockApi, streamOf } from "./helpers";

afterEach(() => vi.unstubAllGlobals());

test("drafts accumulate even if the network cuts letters in half", async () => {
  mockApi({
    "/ask/stream": () =>
      streamOf([{ type: "draft", text: "İki " }, { type: "draft", text: "yıldır ğüşöç" }, FINAL], 1),
  });
  const drafts: string[] = [];

  const answer = await askQuestion("Soru", (draft) => drafts.push(draft));

  expect(drafts).toEqual(["İki ", "İki yıldır ğüşöç"]);
  expect(answer.citations).toHaveLength(1);
});

test("a stream that ends before the checked answer is an error, not an answer", async () => {
  mockApi({ "/ask/stream": () => streamOf([{ type: "draft", text: "Yarım" }]) });

  await expect(askQuestion("Soru", () => {})).rejects.toBeInstanceOf(ApiError);
});

test.each([
  [() => json({ detail: "Soru sınırına ulaşıldı." }, 429), "Soru sınırına ulaşıldı."],
  [() => json({ detail: [{ msg: "field required" }] }, 422), "Beklenmeyen bir yanıt"],
  [() => new Response("<html>", { status: 502 }), "Beklenmeyen bir yanıt"],
  [() => streamOf([{ type: "error", detail: "Yanıt üretilemiyor." }]), "Yanıt üretilemiyor."],
  [() => Promise.reject(new TypeError("failed")), "Sunucuya ulaşılamıyor"],
])("failures become readable messages (%#)", async (respond, message) => {
  mockApi({ "/ask/stream": respond });

  await expect(askQuestion("Soru", () => {})).rejects.toThrow(message);
});

test("article names are escaped in the address", async () => {
  const fetch = mockApi({ "/articles/": () => json({ sections: [] }) });

  await fetchArticle({ document: "Sağlık", article_id: "Madde 2", title: "" });

  expect(fetch.mock.calls[0]![0]).toBe("/articles/Sa%C4%9Fl%C4%B1k/Madde%202");
});
