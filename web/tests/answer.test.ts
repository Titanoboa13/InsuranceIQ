import { expect, test } from "vitest";
import { splitDisclaimer, toBlocks, toPieces } from "@/lib/answer";

const A1 = { document: "Kasko", article_id: "A.1", title: "Kapsam" };
const MADDE = { document: "Sağlık", article_id: "Madde 2", title: "" };

test("only cited articles become references, and A.10 is not A.1", () => {
  const pieces = toPieces("Evet (Kasko  A.1), ama Kasko A.10 ve Konut A.1 değil.", [A1]);

  expect(pieces.filter((p) => p.citation).map((p) => p.text)).toEqual(["Kasko  A.1"]);
  expect(pieces.map((p) => p.text).join("")).toBe(
    "Evet (Kasko  A.1), ama Kasko A.10 ve Konut A.1 değil.",
  );
});

test("bold text and several citations in one sentence", () => {
  expect(toPieces("**Hayır** (Sağlık Madde 2, Kasko A.1)", [A1, MADDE])).toEqual([
    { text: "Hayır", bold: true },
    { text: " (" },
    { text: "Sağlık Madde 2", citation: MADDE },
    { text: ", " },
    { text: "Kasko A.1", citation: A1 },
    { text: ")" },
  ]);
});

test("text without citations stays whole", () => {
  expect(toPieces("Düz metin.", [])).toEqual([{ text: "Düz metin." }]);
});

test("neighbouring bullets form one list", () => {
  const blocks = toBlocks("Şunlar:\n\n* bir\n- iki\nSon.", []);

  expect(blocks.map((b) => b.kind)).toEqual(["paragraph", "list", "paragraph"]);
  expect(blocks[1]).toEqual({ kind: "list", items: [[{ text: "bir" }], [{ text: "iki" }]] });
});

test("the legal note is separated from the answer", () => {
  expect(splitDisclaimer("Yanıt.\n\nNot: Bilgi amaçlıdır.")).toEqual([
    "Yanıt.",
    "Not: Bilgi amaçlıdır.",
  ]);
  expect(splitDisclaimer("Yanıt.")).toEqual(["Yanıt.", ""]);
});
