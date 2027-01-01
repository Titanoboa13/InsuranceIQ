import { useState } from "react";
import { label, type Piece, splitDisclaimer, toBlocks } from "@/lib/answer";
import { type Answer, ApiError, type Citation, sendFeedback } from "@/lib/api";

type Props = { answer: Answer; open: Citation | null; onOpen: (citation: Citation) => void };

export function AnswerView({ answer, open, onOpen }: Props) {
  if (answer.refused) {
    return (
      <div className="refusal" role="status">
        <p>{answer.answer}</p>
        <p className="hint">
          Yalnızca kasko, konut, sağlık, trafik ve hayat sigortasının genel şartlarına bakabiliyorum.
          Fiyat, şirket karşılaştırması ve size özel poliçe bilgileri bu metinlerde yer almaz.
        </p>
      </div>
    );
  }

  const [body, note] = splitDisclaimer(answer.answer);
  const isOpen = (c: Citation) => open !== null && label(open) === label(c);

  const render = (pieces: Piece[]) =>
    pieces.map(({ text, bold, citation }, index) => {
      if (citation) {
        // The bracket moves in with its reference, so a line break cannot separate them.
        const bracket = pieces[index - 1]?.text.endsWith("(") ? "(" : "";
        return (
          <span key={index} className="reference">
            {bracket}
            <button
              type="button"
              className="mark"
              aria-pressed={isOpen(citation)}
              onClick={() => onOpen(citation)}
            >
              {text}
            </button>
          </span>
        );
      }
      if (bold) return <strong key={index}>{text}</strong>;
      return pieces[index + 1]?.citation && text.endsWith("(") ? text.slice(0, -1) : text;
    });

  return (
    <>
      <div className="answer" role="status">
        {toBlocks(body, answer.citations).map((block, index) =>
          block.kind === "list" ? (
            <ul key={index}>
              {block.items.map((item, i) => (
                <li key={i}>{render(item)}</li>
              ))}
            </ul>
          ) : (
            <p key={index}>{render(block.pieces)}</p>
          ),
        )}
      </div>

      {answer.grounded ? (
        <div className="sources">
          <h3>Dayandığı maddeler</h3>
          <ul>
            {answer.citations.map((citation) => (
              <li key={label(citation)}>
                <button
                  type="button"
                  aria-pressed={isOpen(citation)}
                  onClick={() => onOpen(citation)}
                >
                  <strong>{label(citation)}</strong>
                  {citation.title && <span>{citation.title}</span>}
                </button>
              </li>
            ))}
          </ul>
        </div>
      ) : (
        <p className="warning">
          Bu yanıt için doğrulanmış bir kaynak bulunamadı; temkinli yaklaşın.
        </p>
      )}

      {note && <p className="note">{note}</p>}
      {answer.request_id && <Feedback requestId={answer.request_id} />}
    </>
  );
}

function Feedback({ requestId }: { requestId: string }) {
  const [message, setMessage] = useState("");
  const [sent, setSent] = useState(false);

  async function vote(helpful: boolean) {
    try {
      await sendFeedback(requestId, helpful);
      setSent(true);
      setMessage("Değerlendirmeniz kaydedildi, teşekkürler.");
    } catch (error) {
      setMessage(error instanceof ApiError ? error.message : "Değerlendirme kaydedilemedi.");
    }
  }

  return (
    <div className="feedback">
      {!sent && (
        <>
          <span>Bu yanıt yararlı oldu mu?</span>
          <button type="button" className="secondary" onClick={() => void vote(true)}>
            Yararlı
          </button>
          <button type="button" className="secondary" onClick={() => void vote(false)}>
            Yararsız
          </button>
        </>
      )}
      <span role="status">{message}</span>
    </div>
  );
}
