import { describe, expect, it } from "vitest";
import { isTransportFailure, logDetail, ProviderError } from "./errorClass";

describe("logDetail", () => {
  it("drops model reasoning, account ids and key-shaped tokens, and caps the line", () => {
    const body = JSON.stringify({
      error: { message: "Rate limit reached for organization `org_01m8dgbtmje3n8vv38nf654pcb` key gsk_abcdefghijklmnop" },
      choices: [{ message: { content: null, reasoning_content: "Here's a thinking process:\n1. **Analyze**" } }],
    });
    const out = logDetail(body, 400);
    expect(out).not.toContain("thinking process");
    expect(out).not.toContain("org_01m8");
    expect(out).not.toContain("gsk_abcdef");
    expect(out).toContain("org_…");
    expect(out).toContain('"reasoning_content":"[redacted]"');
    expect(logDetail("x".repeat(500)).length).toBe(160);
    expect(logDetail("a\n  b")).toBe("a b");
  });
});

describe("isTransportFailure", () => {
  it("is a request that never got an answer, not a provider's own error", () => {
    expect(isTransportFailure(new Error("Network request to generativelanguage.googleapis.com failed: Request canceled"))).toBe(true);
    expect(isTransportFailure(new Error("timed out after 30000ms"))).toBe(true);
    expect(isTransportFailure(new ProviderError("Gemini 503", { status: 503, detail: "high demand" }))).toBe(false);
    expect(isTransportFailure(new DOMException("Aborted", "AbortError"))).toBe(false);
  });
});
