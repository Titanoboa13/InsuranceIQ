import { useEffect, useRef, useState } from "react";
import { label } from "@/lib/answer";
import { layoutSection } from "@/lib/article";
import { ApiError, type Article, type Citation, fetchArticle } from "@/lib/api";

type Props = { citation: Citation; onClose: () => void };

/** The official text of a cited article: beside the answer, or over it on a phone. */
export function ArticlePanel({ citation, onClose }: Props) {
  const [article, setArticle] = useState<Article | null>(null);
  const [error, setError] = useState("");
  const closeButton = useRef<HTMLButtonElement>(null);
  const opener = useRef<Element | null>(null);

  // Move keyboard focus into the panel, and back to where the reader was on closing.
  useEffect(() => {
    opener.current = document.activeElement;
    closeButton.current?.focus();
    return () => {
      if (opener.current instanceof HTMLElement) opener.current.focus();
    };
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    setArticle(null);
    setError("");
    fetchArticle(citation, controller.signal)
      .then(setArticle)
      .catch((reason) => {
        if (controller.signal.aborted) return;
        setError(reason instanceof ApiError ? reason.message : "Madde metni açılamadı.");
      });
    return () => controller.abort();
  }, [citation]);

  return (
    <aside
      className="article"
      aria-label={`${label(citation)} madde metni`}
      onKeyDown={(event) => event.key === "Escape" && onClose()}
    >
      <div className="article-head">
        <div>
          <p>Resmî metin</p>
          <h2>{label(citation)}</h2>
        </div>
        <button ref={closeButton} type="button" className="secondary" onClick={onClose}>
          Kapat
        </button>
      </div>
      {error && <p role="alert">{error}</p>}
      {!article && !error && <p role="status">Madde metni açılıyor…</p>}
      {article?.sections.map((section, index) => {
        const { heading, lines } = layoutSection(section, citation.title);
        return (
          <section key={index}>
            {heading && <h3>{heading}</h3>}
            {lines.map((line, i) => (
              <p key={i}>{line}</p>
            ))}
          </section>
        );
      })}
    </aside>
  );
}
