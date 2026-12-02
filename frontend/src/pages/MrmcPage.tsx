import { useEffect, useRef, useState } from "react";

import { api, fetchBinary, unwrap, type Schemas } from "../api/client";
import { useI18n } from "../i18n/i18n";
import { parseFrame, rgbToRgba } from "../lib/frames";
import { applyLut, autoWindow, buildLut, storedRange } from "../lib/windowLevel";

function Reading({ id }: { id: string }) {
  const { t } = useI18n();
  const [item, setItem] = useState<Schemas["CaseOut"] | null>();
  const [index, setIndex] = useState(0);
  const [positive, setPositive] = useState<boolean>();
  const [confidence, setConfidence] = useState("");
  const [ready, setReady] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const canvas = useRef<HTMLCanvasElement>(null);
  const paths = { assignment_id: id };

  useEffect(() => {
    const controller = new AbortController();
    void api.GET("/api/v1/mrmc/assignments/{assignment_id}/current", {
      params: { path: { assignment_id: id } },
      signal: controller.signal,
    }).then((response) => setItem(unwrap(response))).catch((reason: unknown) => {
      if (!controller.signal.aborted) setError(String(reason));
    });
    return () => controller.abort();
  }, [id]);

  useEffect(() => {
    if (!item) return;
    const controller = new AbortController();
    const url = `/api/v1/mrmc/assignments/${encodeURIComponent(id)}/cases/${encodeURIComponent(item.id)}/frames/${index}`;
    setReady(false);
    void fetchBinary(url, controller.signal).then(async (response) => {
      const tile = parseFrame(response.headers, await response.arrayBuffer());
      const node = canvas.current;
      if (!node || controller.signal.aborted) return;
      node.width = tile.columns;
      node.height = tile.rows;
      const ctx = node.getContext("2d");
      if (!ctx) throw new Error(t("mrmc.imageError"));
      const rgba = ctx.createImageData(tile.columns, tile.rows);
      if (tile.channels === 3 && tile.pixels instanceof Uint8Array) {
        rgbToRgba(tile.pixels, rgba.data);
      } else {
        const [lo, hi] = storedRange(tile.pixels);
        const window = autoWindow(tile.pixels, tile.rescaleSlope, tile.rescaleIntercept);
        applyLut(tile.pixels, buildLut(lo, hi, window, tile.rescaleSlope, tile.rescaleIntercept), rgba.data);
      }
      ctx.putImageData(rgba, 0, 0);
      setReady(true);
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setError(String(reason));
    });
    return () => controller.abort();
  }, [item, id, index, t]);

  async function submit() {
    if (!item || positive === undefined || confidence === "" || !ready || busy) return;
    setBusy(true);
    setError("");
    try {
      unwrap(await api.POST("/api/v1/mrmc/assignments/{assignment_id}/cases/{case_id}/answer", {
        params: { path: { ...paths, case_id: item.id } },
        body: { phase: item.phase, positive, confidence: Number(confidence) },
      }));
      setItem(undefined);
      setReady(false);
      setIndex(0);
      setPositive(undefined);
      setConfidence("");
      setItem(unwrap(await api.GET("/api/v1/mrmc/assignments/{assignment_id}/current", {
        params: { path: paths },
      })));
    } catch (reason: unknown) {
      setError(String(reason));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section>
      {error && <p role="alert">{error}</p>}
      {item === undefined && !error && <p role="status">{t("mrmc.loading")}</p>}
      {item === null && <p>{t("mrmc.complete")}</p>}
      {item && (
        <>
          <h2>{t("mrmc.case", { number: item.case_number, condition: item.condition_id })}</h2>
          <canvas ref={canvas} aria-label={t("mrmc.image")} style={{ maxWidth: "100%", maxHeight: "55vh" }} />
          {item.frames > 1 && (
            <label>
              {t("mrmc.frame")}
              <input type="range" min={0} max={item.frames - 1} value={index}
                onChange={(event) => { setReady(false); setIndex(Number(event.target.value)); }} />
            </label>
          )}
          {item.assist && (
            <p>
              {t("mrmc.assistance")}{" "}
              {item.assist.decision === "abstained"
                ? t("mrmc.abstained")
                : `${item.assist.raw_score?.toFixed(3) ?? "—"} (${item.assist.score_kind ?? "—"}, ${item.assist.evidence_level ?? "—"})`}
            </p>
          )}
          <form onSubmit={(event) => { event.preventDefault(); void submit(); }}>
            <fieldset disabled={busy || !ready}>
              <legend>{t("mrmc.response")}</legend>
              <label>
                <input type="radio" name="finding" checked={positive === true}
                  onChange={() => setPositive(true)} required />
                {t("mrmc.present")}
              </label>{" "}
              <label>
                <input type="radio" name="finding" checked={positive === false}
                  onChange={() => setPositive(false)} required />
                {t("mrmc.absent")}
              </label>{" "}
              <label>
                {t("mrmc.confidence", { max: item.confidence_max })}{" "}
                <input type="number" min={0} max={item.confidence_max} step={1} value={confidence}
                  onChange={(event) => setConfidence(event.target.value)} required />
              </label>{" "}
              <button type="submit" className="btn">{t("mrmc.submit")}</button>
            </fieldset>
          </form>
        </>
      )}
    </section>
  );
}

export function MrmcPage() {
  const { t } = useI18n();
  const [assignments, setAssignments] = useState<Schemas["AssignmentOut"][]>();
  const [selected, setSelected] = useState("");
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    void api.GET("/api/v1/mrmc/assignments", { signal: controller.signal })
      .then((response) => setAssignments(unwrap(response)))
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(String(reason));
      });
    return () => controller.abort();
  }, []);
  return (
    <section>
      <h1>{t("nav.mrmc")}</h1>
      {error && <p role="alert">{error}</p>}
      {!assignments && !error && <p role="status">{t("mrmc.loading")}</p>}
      {assignments?.length === 0 && <p>{t("mrmc.empty")}</p>}
      {!!assignments?.length && (
        <label>
          {t("mrmc.assignment")}{" "}
          <select value={selected} onChange={(event) => setSelected(event.target.value)}>
            <option value="">{t("mrmc.select")}</option>
            {assignments.map((assignment) => (
              <option key={assignment.id} value={assignment.id}>
                {assignment.condition_id} · {assignment.id.slice(0, 8)}
              </option>
            ))}
          </select>
        </label>
      )}
      {selected && <Reading key={selected} id={selected} />}
    </section>
  );
}
