import { describe, expect, it } from "vitest";

import { mustChangePassword, passwordFormError } from "./password";

describe("troca de senha obrigatória (REQ-200)", () => {
  it("só a marca explícita do servidor exige a troca", () => {
    expect(mustChangePassword(null)).toBe(false);
    expect(mustChangePassword({})).toBe(false);
    expect(mustChangePassword({ must_change_password: false })).toBe(false);
    expect(mustChangePassword({ must_change_password: true })).toBe(true);
  });
  it("confirmação e senha igual à atual são conferidas antes de enviar", () => {
    expect(passwordFormError("a", "b", "c")).toBe("password.mismatch");
    expect(passwordFormError("a", "a", "a")).toBe("password.same");
    expect(passwordFormError("a", "b", "b")).toBeNull();
  });
});
