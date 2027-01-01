import { expect, test } from "vitest";
import { layoutSection } from "@/lib/article";

const words = (text: string) => text.replace(/\s+/g, "");

test("a heading glued to the text is separated and sub-items get their own line", () => {
  const section =
    "A.4. Ek Sözleşme Aşağıdaki haller: 4.1.Yurt dışı, 4.2. Grev, 4.3.A.5 maddesinin 9 uncu bendi, 2.5 katı zarar.";

  const { heading, lines } = layoutSection(section, "Ek Sözleşme");

  expect(heading).toBe("A.4. Ek Sözleşme");
  expect(lines).toEqual([
    "Aşağıdaki haller:",
    "4.1.Yurt dışı,",
    "4.2. Grev,",
    "4.3.A.5 maddesinin 9 uncu bendi, 2.5 katı zarar.",
  ]);
  expect(words(heading + lines.join(""))).toBe(words(section));
});

test("a clause keeps its first line as heading", () => {
  expect(layoutSection("Dahili Su Klozu\nSu hasarı.", "Özel Şartlar")).toEqual({
    heading: "Dahili Su Klozu",
    lines: ["Su hasarı."],
  });
});

test("an untitled article that is one long line is not all heading", () => {
  const text = "Madde 1- " + "Uzun metin ".repeat(30);

  expect(layoutSection(text, "").heading).toBe("");
  expect(words(layoutSection(text, "").lines.join(""))).toBe(words(text));
});
