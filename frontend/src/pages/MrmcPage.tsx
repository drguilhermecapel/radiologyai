import { useEffect, useRef, useState } from "react";
import type { FormEvent, ReactNode } from "react";

import { api, fetchBinary, unwrap, type Schemas } from "../api/client";
import { ErrorBox, Loading } from "../components/common";
import { useI18n } from "../i18n/i18n";
import type { MessageKey } from "../i18n/messages";
import { parseFrame, rgbToRgba, type Frame } from "../lib/frames";
import { useAsync } from "../lib/useAsync";
import { applyLut, autoWindow, buildLut, storedRange } from "../lib/windowLevel";
import { useSession } from "../session";

type Session = Schemas["SessionInfo"];
type CaseView = Schemas["CaseView"];

function Radiograph({ frame }: { frame: Frame }): ReactNode {
  const { t } = useI18n();
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const context = canvas.current?.getContext("2d");
    if (!context) return;
    const image = context.createImageData(frame.columns, frame.rows);
    if (frame.channels === 3 && frame.pixels instanceof Uint8Array) {
      rgbToRgba(frame.pixels, image.data);
    } else {
      const [minimum, maximum] = storedRange(frame.pixels);
      const { rescaleSlope: slope, rescaleIntercept: intercept } = frame;
      const window = autoWindow(frame.pixels, slope, intercept);
      applyLut(frame.pixels, buildLut(minimum, maximum, window, slope, intercept), image.data);
    }
    context.putImageData(image, 0, 0);
  }, [frame]);
  return <canvas ref={canvas} width={frame.columns} height={frame.rows} className="mrmc-image"
    role="img" aria-label={t("mrmc.radiograph")} />;
}

async function openCase(sessionId: string): Promise<{ view: CaseView; frame: Frame } | null> {
  const view = unwrap(await api.POST("/api/v1/mrmc/sessions/{session_id}/current", {
    params: { path: { session_id: sessionId } },
  }));
  if (!view) return null;
  const prefix = "/api/v1/mrmc/sessions";
  const response = await fetchBinary(`${prefix}/${sessionId}/cases/${view.case_id}/frame`);
  return { view, frame: parseFrame(response.headers, await response.arrayBuffer()) };
}

function ReadingSession({ session, onReturn }: { session: Session; onReturn: () => void }): ReactNode {
  const { t } = useI18n();
  const [active, setActive] = useState<Awaited<ReturnType<typeof openCase>>>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Error>();
  const [positive, setPositive] = useState<boolean>();
  const [confidence, setConfidence] = useState("");
  const running = useRef(false);

  async function run(step: () => Promise<void>): Promise<void> {
    if (running.current) return;
    running.current = true;
    setBusy(true);
    setError(undefined);
    try {
      await step();
    } catch (err: unknown) {
      setError(err instanceof Error ? err : new Error(String(err)));
    } finally {
      running.current = false;
      setBusy(false);
    }
  }

  async function submit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    if (!active || positive === undefined || confidence === "") return;
    const { view } = active;
    await run(async () => {
      unwrap(await api.PUT("/api/v1/mrmc/sessions/{session_id}/cases/{case_id}/responses/{phase}", {
        params: { path: { session_id: session.id, case_id: view.case_id, phase: view.phase } },
        body: { positive, confidence: Number(confidence) },
      }));
      setPositive(undefined);
      setConfidence("");
      setActive(view.phase === "final" && view.position === session.total_cases ? null : undefined);
      if (view.phase === "pre") setActive(await openCase(session.id));
    });
  }

  return (
    <section className="mrmc-panel">
      <button className="btn btn-small" type="button" disabled={busy} onClick={onReturn}>{t("mrmc.back")}</button>
      {error ? <ErrorBox error={error} /> : null}
      {active === null ? <p role="status">{t("mrmc.finished")}</p> : null}
      {active === undefined ? (
        <button className="btn" type="button" disabled={busy}
          onClick={() => void run(async () => setActive(await openCase(session.id)))}>
          {t("mrmc.open")}
        </button>
      ) : null}
      {active ? (
        <>
          <h2>{t("mrmc.case", { number: active.view.position, total: session.total_cases })}</h2>
          <div className="mrmc-layout">
            <Radiograph key={active.view.case_id} frame={active.frame} />
            <div>
              <p><strong>{active.view.condition_id}</strong></p>
              {active.view.assistance ? (
                <section aria-label={t("mrmc.assistance")}>
                  <h3>{t("mrmc.assistance")}</h3>
                  <p>{t(`decision.${active.view.assistance.decision}` as MessageKey)}</p>
                  {active.view.assistance.raw_score !== null ? (
                    <p>{t("mrmc.score", { score: active.view.assistance.raw_score.toFixed(4),
                      kind: active.view.assistance.score_kind ?? "" })}</p>
                  ) : null}
                </section>
              ) : null}
              <form onSubmit={(event) => void submit(event)}>
                <fieldset disabled={busy}>
                  <legend>{t("mrmc.question")}</legend>
                  <label><input type="radio" name="decision" required checked={positive === true}
                    onChange={() => setPositive(true)} /> {t("app.yes")}</label>
                  <label><input type="radio" name="decision" required checked={positive === false}
                    onChange={() => setPositive(false)} /> {t("app.no")}</label>
                  <label className="mrmc-confidence">{t("mrmc.confidence")}
                    <input type="number" min={0} max={100} step={1} required value={confidence}
                      onChange={(event) => setConfidence(event.target.value)} />
                  </label>
                  <button className="btn" type="submit">
                    {t(active.view.phase === "pre" ? "mrmc.savePre" : "mrmc.save")}
                  </button>
                </fieldset>
              </form>
            </div>
          </div>
        </>
      ) : null}
    </section>
  );
}

export function MrmcPage(): ReactNode {
  const { t } = useI18n();
  const { can } = useSession();
  const access = can("mrmc:read");
  const [selected, setSelected] = useState<Session>();
  const sessions = useAsync(async () => access ? unwrap(await api.GET("/api/v1/mrmc/sessions")) : [], [access]);
  if (!access) return <p>{t("app.notFound")}</p>;
  if (selected) return <ReadingSession key={selected.id} session={selected}
    onReturn={() => { setSelected(undefined); sessions.reload(); }} />;
  return (
    <section className="mrmc-panel">
      <h1>{t("nav.mrmc")}</h1>
      {sessions.error ? <ErrorBox error={sessions.error} onRetry={sessions.reload} /> : null}
      {sessions.loading ? <Loading /> : null}
      {!sessions.loading && !sessions.error && sessions.data?.length === 0 ? <p>{t("mrmc.empty")}</p> : null}
      <ul className="mrmc-sessions">
        {(sessions.error ? [] : sessions.data ?? []).map((session) => (
          <li key={session.id}>
            <span>{session.condition_id} · {t("mrmc.period", { number: session.period })} · {session.completed_cases}/{session.total_cases}</span>
            {session.completed_cases === session.total_cases ? <span>{t("mrmc.finished")}</span> : (
              <button type="button" className="btn" disabled={!session.available || sessions.loading}
                onClick={() => setSelected(session)}>{t("mrmc.openSession")}</button>
            )}
            {session.available_at && !session.available ? (
              <time dateTime={session.available_at}>{new Date(session.available_at).toLocaleString()}</time>
            ) : null}
          </li>
        ))}
      </ul>
    </section>
  );
}
