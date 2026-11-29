import { useState } from "react";
import type { FormEvent, ReactNode } from "react";

import { useI18n } from "../i18n/i18n";
import { passwordFormError } from "../lib/password";
import { useSession } from "../session";

/** Troca obrigatória da senha de uso único definida pelo administrador (REQ-200). */
export function ChangePasswordPage(): ReactNode {
  const { t } = useI18n();
  const { changePassword, logout } = useSession();
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [confirm, setConfirm] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (e: FormEvent): Promise<void> => {
    e.preventDefault();
    const local = passwordFormError(current, next, confirm);
    if (local) {
      setError(t(local));
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await changePassword(current, next);
    } catch (err) {
      setError(t("password.failed", { detail: err instanceof Error ? err.message : String(err) }));
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="login card" aria-labelledby="password-title">
      <h1 id="password-title">{t("password.title")}</h1>
      <p>{t("password.required")}</p>
      <form onSubmit={(e) => void submit(e)}>
        <label className="field">
          <span>{t("password.current")}</span>
          <input
            name="current-password"
            type="password"
            autoComplete="current-password"
            required
            value={current}
            onChange={(e) => setCurrent(e.target.value)}
          />
        </label>
        <label className="field">
          <span>{t("password.new")}</span>
          <input
            name="new-password"
            type="password"
            autoComplete="new-password"
            required
            value={next}
            onChange={(e) => setNext(e.target.value)}
          />
        </label>
        <label className="field">
          <span>{t("password.confirm")}</span>
          <input
            name="confirm-password"
            type="password"
            autoComplete="new-password"
            required
            value={confirm}
            onChange={(e) => setConfirm(e.target.value)}
          />
        </label>
        {error ? (
          <p className="error-box" role="alert">
            {error}
          </p>
        ) : null}
        <button type="submit" className="btn btn-primary" disabled={busy}>
          {busy ? t("password.busy") : t("password.submit")}
        </button>{" "}
        <button type="button" className="btn" onClick={() => void logout()}>
          {t("nav.logout")}
        </button>
      </form>
    </section>
  );
}
