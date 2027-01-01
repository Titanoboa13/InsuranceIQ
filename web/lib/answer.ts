/** Turn the answer text into pieces the page can render. */
import type { Citation } from "./api";

export type Piece = { text: string; bold?: boolean; citation?: Citation };
export type Block = { kind: "paragraph"; pieces: Piece[] } | { kind: "list"; items: Piece[][] };

const DISCLAIMER_START = "\n\nNot: ";

export const label = (c: Citation) => `${c.document} ${c.article_id}`;

/** Separate the legal note the API appends to every answer. */
export function splitDisclaimer(answer: string): [body: string, note: string] {
  const at = answer.lastIndexOf(DISCLAIMER_START);
  return at < 0 ? [answer, ""] : [answer.slice(0, at), answer.slice(at).trim()];
}

const escape = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** Mark bold text and every mention of a cited article. */
export function toPieces(text: string, citations: Citation[]): Piece[] {
  const names = citations.map((c) => label(c).split(/\s+/).map(escape).join("\\s+"));
  // The lookahead keeps "Kasko A.1" from matching inside "Kasko A.10".
  const pattern = [...names.map((name) => `${name}(?!\\d)`), "\\*\\*[^*]+\\*\\*"].join("|");
  return text
    .split(new RegExp(`(${pattern})`, "i"))
    .filter(Boolean)
    .map((part): Piece => {
      if (part.length > 4 && part.startsWith("**") && part.endsWith("**")) {
        return { text: part.slice(2, -2), bold: true };
      }
      const index = names.findIndex((name) => new RegExp(`^${name}$`, "i").test(part));
      return index < 0 ? { text: part } : { text: part, citation: citations[index] };
    });
}

/** Group lines into paragraphs and bullet lists, the only structure the model uses. */
export function toBlocks(text: string, citations: Citation[]): Block[] {
  const blocks: Block[] = [];
  for (const line of text.split("\n").map((l) => l.trim()).filter(Boolean)) {
    const bullet = /^[-*•]\s+(.*)$/.exec(line);
    if (!bullet) {
      blocks.push({ kind: "paragraph", pieces: toPieces(line, citations) });
      continue;
    }
    const item = toPieces(bullet[1] ?? "", citations);
    const last = blocks.at(-1);
    if (last?.kind === "list") last.items.push(item);
    else blocks.push({ kind: "list", items: [item] });
  }
  return blocks;
}
