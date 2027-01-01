import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, test, vi } from "vitest";
import { Assistant } from "@/components/Assistant";
import { FINAL, json, mockApi, streamOf } from "./helpers";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

async function ask(question = "Zaman aşımı kaç yıl?") {
  const user = userEvent.setup();
  render(<Assistant />);
  await user.type(screen.getByLabelText("Sorunuz"), `${question}{Enter}`);
  return user;
}

test("the draft is labelled as unchecked and replaced by the checked answer", async () => {
  let send!: (event: object | null) => void;
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      send = (event) =>
        event
          ? controller.enqueue(new TextEncoder().encode(`${JSON.stringify(event)}\n`))
          : controller.close();
    },
  });
  mockApi({ "/ask/stream": () => new Response(body) });
  await ask();
  expect(screen.getByText("Belgeler aranıyor…")).toBeVisible();

  send({ type: "draft", text: "İki yıl (Kaynak 1)" });
  expect(await screen.findByText("İki yıl (Kaynak 1)")).toBeVisible();
  expect(screen.getByText(/kaynaklar henüz kontrol edilmedi/)).toBeVisible();

  send(FINAL);
  send(null);
  expect(await screen.findByText("Dayandığı maddeler")).toBeVisible();
  expect(screen.queryByText("İki yıl (Kaynak 1)")).not.toBeInTheDocument();
  expect(screen.queryByText(/henüz kontrol edilmedi/)).not.toBeInTheDocument();
});

test("a citation opens the official text; Escape closes it and returns the focus", async () => {
  mockApi({
    "/ask/stream": () => streamOf([FINAL]),
    "/articles/Kasko/C.10": () =>
      json({ document: "Kasko", article_id: "C.10", sections: ["C.10- Zamanaşımı\nİki yıl."] }),
  });
  const user = await ask();
  const reference = await screen.findByRole("button", { name: "Kasko C.10" });

  await user.click(reference);
  const panel = await screen.findByRole("complementary", { name: "Kasko C.10 madde metni" });
  await waitFor(() => expect(panel).toHaveTextContent("İki yıl."));
  expect(screen.getByRole("button", { name: "Kapat" })).toHaveFocus();

  await user.keyboard("{Escape}");
  expect(screen.queryByRole("complementary")).not.toBeInTheDocument();
  expect(reference).toHaveFocus();
});

test("a refusal shows no sources and no feedback buttons", async () => {
  const refusal = { ...FINAL, answer: "Bulunmamaktadır.", citations: [], grounded: false, refused: true };
  mockApi({ "/ask/stream": () => streamOf([refusal]) });
  await ask();

  expect(await screen.findByText("Bulunmamaktadır.")).toBeVisible();
  expect(screen.queryByText("Dayandığı maddeler")).not.toBeInTheDocument();
});

test("an answer without a verified source carries a warning", async () => {
  mockApi({ "/ask/stream": () => streamOf([{ ...FINAL, citations: [], grounded: false }]) });
  await ask();

  expect(await screen.findByText(/doğrulanmış bir kaynak bulunamadı/)).toBeVisible();
});

test("after a failure the same question can be sent again", async () => {
  let calls = 0;
  const fetch = mockApi({
    "/ask/stream": () => (calls++ ? streamOf([FINAL]) : json({ detail: "Sınıra ulaşıldı." }, 429)),
  });
  const user = await ask("Soru bir");
  expect(await screen.findByRole("alert")).toHaveTextContent("Sınıra ulaşıldı.");

  await user.click(screen.getByRole("button", { name: "Tekrar dene" }));

  expect(await screen.findByText("Dayandığı maddeler")).toBeVisible();
  expect(fetch.mock.calls.map((call) => call[1]?.body)).toEqual(
    Array(2).fill(JSON.stringify({ question: "Soru bir" })),
  );
});

test("a vote is sent once with the request id", async () => {
  const fetch = mockApi({
    "/ask/stream": () => streamOf([FINAL]),
    "/feedback": () => new Response(null, { status: 204 }),
  });
  const user = await ask();
  await user.click(await screen.findByRole("button", { name: "Yararlı" }));

  expect(await screen.findByText(/kaydedildi/)).toBeVisible();
  expect(screen.queryByRole("button", { name: "Yararsız" })).not.toBeInTheDocument();
  expect(fetch.mock.calls.at(-1)![1]!.body).toBe(
    JSON.stringify({ request_id: FINAL.request_id, helpful: true }),
  );
});

test("stopping returns to the start, and blank questions are never sent", async () => {
  const fetch = mockApi({
    "/ask/stream": (init) =>
      new Promise((_, reject) =>
        init!.signal!.addEventListener("abort", () => reject(new DOMException("", "AbortError"))),
      ),
  });
  const user = await ask();
  await user.click(screen.getByRole("button", { name: "Durdur" }));
  expect(screen.getByText("Örnek sorular")).toBeVisible();

  await user.clear(screen.getByLabelText("Sorunuz"));
  await user.type(screen.getByLabelText("Sorunuz"), "   {Enter}");
  expect(fetch).toHaveBeenCalledTimes(1);
});

test("the sentence around a reference reads exactly as the API sent it", async () => {
  mockApi({ "/ask/stream": () => streamOf([FINAL]) });
  await ask();

  const sentence = (await screen.findByRole("button", { name: "Kasko C.10" })).closest("p");
  expect(sentence).toHaveTextContent("İki yıldır (Kasko C.10).");
});
