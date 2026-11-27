import { afterEach, describe, expect, it, vi } from "vitest";
import { isNoiseTranscript, normalizeAutoStopSec, transcribe } from "./stt";

describe("isNoiseTranscript", () => {
  it("screens an echo of the Whisper prompt", () => {
    expect(isNoiseTranscript("A voice command for a phone assistant.")).toBe(true);
    expect(isNoiseTranscript("open YouTube")).toBe(false);
  });
});

afterEach(() => vi.unstubAllGlobals());

it("transcribes with the first of several pasted Groq keys", async () => {
  const auth: string[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (_url: string, init?: RequestInit) => {
      auth.push((init?.headers as Record<string, string>).Authorization);
      return new Response(JSON.stringify({ text: "open youtube" }));
    }),
  );
  expect(await transcribe(new Blob(["x"]), { groqKey: "gsk_first\ngsk_second" })).toBe(
    "open youtube",
  );
  expect(auth).toEqual(["Bearer gsk_first"]);
});

it("omits language and uses Romanized prompt in hinglish mode", async () => {
  let captured: FormData | undefined;
  vi.stubGlobal(
    "fetch",
    vi.fn(async (_url: string, init?: RequestInit) => {
      captured = init?.body as FormData;
      return new Response(JSON.stringify({ text: "mera alarm 7 baje set karo" }));
    }),
  );
  const text = await transcribe(new Blob(["x"]), {
    groqKey: "gsk_test",
    language: "hinglish",
  });
  expect(text).toBe("mera alarm 7 baje set karo");
  expect(captured?.get("language")).toBeNull();
  expect(String(captured?.get("prompt"))).toContain("mera alarm set karo");
  expect(isNoiseTranscript("open WhatsApp, mera alarm set karo, aaj ka weather kaisa hai.")).toBe(
    true,
  );
});

it("sends language=hi in hindi mode", async () => {
  let captured: FormData | undefined;
  vi.stubGlobal(
    "fetch",
    vi.fn(async (_url: string, init?: RequestInit) => {
      captured = init?.body as FormData;
      return new Response(JSON.stringify({ text: "नमस्ते" }));
    }),
  );
  await transcribe(new Blob(["x"]), { groqKey: "gsk_test", language: "hi" });
  expect(captured?.get("language")).toBe("hi");
});

it("clamps and rounds tap-to-talk auto-stop silence seconds", () => {
  expect(normalizeAutoStopSec(undefined)).toBe(2);
  expect(normalizeAutoStopSec(0)).toBe(0);
  expect(normalizeAutoStopSec(2.3)).toBe(2.5);
  expect(normalizeAutoStopSec(9)).toBe(5);
  expect(normalizeAutoStopSec(-1)).toBe(0);
});
