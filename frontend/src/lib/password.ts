/**
 * Troca de senha obrigatória (REQ-200): senha definida pelo administrador é de uso único.
 * A API recusa toda rota com permissão (403 ``password_change_required``) até a troca.
 */
import type { MessageKey } from "../i18n/messages";

/** O usuário precisa trocar a senha antes de qualquer outra ação? */
export function mustChangePassword(user: { must_change_password?: boolean } | null): boolean {
  return user?.must_change_password === true;
}

/** Erro local do formulário (antes de enviar), ou ``null``. A política mínima é do servidor. */
export function passwordFormError(current: string, next: string, confirm: string): MessageKey | null {
  if (next !== confirm) return "password.mismatch";
  if (next === current) return "password.same";
  return null;
}
