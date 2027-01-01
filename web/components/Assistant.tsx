"use client";

import { type FormEvent, useEffect, useRef, useState } from "react";
import { AnswerView } from "./AnswerView";
import { ArticlePanel } from "./ArticlePanel";
import { type Answer, ApiError, askQuestion, type Citation } from "@/lib/api";

// The same cap as MAX_QUERY_CHARS in pipeline/config.py: the API would cut the rest off.
const MAX_CHARS = 500;

const EXAMPLES = [
  "Kasko sigortasında zaman aşımı süresi kaç yıldır?",
  "Deprem hasarı kasko ile mi konut ile mi karşılanır?",
  "Dahili su klozu neleri kapsar?",
  "Hayat sigortasında lehtarı sonradan değiştirebilir miyim?",
];

type State =
  | { step: "idle" }
  | { step: "asking"; question: string; draft: string }
  | { step: "done"; question: string; answer: Answer }
  | { step: "failed"; question: string; message: string };

export function Assistant() {
  const [text, setText] = useState("");
  const [state, setState] = useState<State>({ step: "idle" });
  const [open, setOpen] = useState<Citation | null>(null);
  const running = useRef<AbortController | null>(null);

  useEffect(() => () => running.current?.abort(), []);

  async function ask(raw: string) {
    const question = raw.trim();
    if (!question) return;
    running.current?.abort();
    const controller = new AbortController();
    running.current = controller;
    setOpen(null);
    setState({ step: "asking", question, draft: "" });
    try {
      const answer = await askQuestion(
        question,
        (draft) => {
          if (!controller.signal.aborted) setState({ step: "asking", question, draft });
        },
        controller.signal,
      );
      if (!controller.signal.aborted) setState({ step: "done", question, answer });
    } catch (error) {
      if (controller.signal.aborted) return;
      const message = error instanceof ApiError ? error.message : "Beklenmeyen bir hata oluştu.";
      setState({ step: "failed", question, message });
    }
  }

  function stop() {
    running.current?.abort();
    setState({ step: "idle" });
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    void ask(text);
  }

  const asking = state.step === "asking";

  return (
    <div className={open ? "shell with-article" : "shell"}>
      <main>
        <header>
          <p className="brand">InsuranceIQ</p>
          <h1>Poliçenizin genel şartları ne diyor?</h1>
          <p className="lead">
            Kasko, konut, sağlık, trafik ve hayat sigortası sorularını yalnızca resmî Genel Şartlar
            metinlerinden yanıtlar. Metinde yoksa bunu söyler.
          </p>
        </header>

        <form onSubmit={submit}>
          <label htmlFor="question">Sorunuz</label>
          <textarea
            id="question"
            rows={3}
            maxLength={MAX_CHARS}
            value={text}
            placeholder="Örneğin: Arabamı satarsam kasko poliçem ne olur?"
            onChange={(event) => setText(event.target.value)}
            onKeyDown={(event) => {
              // Enter asks, as in a chat; isComposing protects people typing with an IME.
              if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault();
                if (!asking) void ask(text);
              }
            }}
          />
          <div className="form-row">
            <span className="count">
              {text.length} / {MAX_CHARS}
            </span>
            {asking ? (
              <button type="button" className="secondary" onClick={stop}>
                Durdur
              </button>
            ) : (
              <button type="submit" disabled={!text.trim()}>
                Sor
              </button>
            )}
          </div>
        </form>

        {state.step === "idle" ? (
          <section aria-label="Örnek sorular" className="examples">
            <h2>Örnek sorular</h2>
            <ul>
              {EXAMPLES.map((example) => (
                <li key={example}>
                  <button
                    type="button"
                    onClick={() => {
                      setText(example);
                      void ask(example);
                    }}
                  >
                    {example}
                  </button>
                </li>
              ))}
            </ul>
          </section>
        ) : (
          <section aria-label="Yanıt" className="result" aria-busy={asking}>
            <h2>{state.question}</h2>
            {state.step === "asking" && (
              <>
                <p className="status" role="status">
                  {state.draft ? "Taslak: kaynaklar henüz kontrol edilmedi" : "Belgeler aranıyor…"}
                </p>
                <p className="draft">{state.draft}</p>
              </>
            )}
            {state.step === "failed" && (
              <div className="error" role="alert">
                <p>{state.message}</p>
                <button type="button" className="secondary" onClick={() => void ask(state.question)}>
                  Tekrar dene
                </button>
              </div>
            )}
            {state.step === "done" && (
              <AnswerView
                key={state.answer.request_id}
                answer={state.answer}
                open={open}
                onOpen={setOpen}
              />
            )}
          </section>
        )}
      </main>
      {open && <ArticlePanel citation={open} onClose={() => setOpen(null)} />}
    </div>
  );
}
