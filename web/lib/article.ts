/** Lay out an official article for reading. Only line breaks are added; no word changes. */

// A sub-item such as "4.2.Grev" or "2.1- Hal" that follows the end of the previous one.
const SUB_ITEM = /(?<=[.,;:])\s+(?=\d+(?:\.\d+)+[.-]?\s?[A-ZÇĞİÖŞÜ])/;

/**
 * Split a section into its heading and its lines. Long articles reach the page with the
 * heading glued to the first paragraph, so it is found by the title the citation carries.
 */
export function layoutSection(section: string, title: string): { heading: string; lines: string[] } {
  const lineEnd = section.indexOf("\n") < 0 ? section.length : section.indexOf("\n");
  const at = title ? section.indexOf(title) : -1;
  const end = at >= 0 && at + title.length <= lineEnd ? at + title.length : lineEnd;
  const lines = section
    .slice(end)
    .split("\n")
    .flatMap((line) => line.split(SUB_ITEM))
    .map((line) => line.trim())
    .filter(Boolean);
  // Without a title the first line may simply be the article itself, not a heading.
  return end > 160 ? { heading: "", lines: [section.slice(0, end), ...lines] } : { heading: section.slice(0, end), lines };
}
