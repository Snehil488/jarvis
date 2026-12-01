import { describe, it, expect, vi } from "vitest";

let body: unknown = null;
let status = 200;
let sent: { url: string; init: { body?: string; headers?: Record<string, string> } } | null = null;
vi.mock("../tools/httpClient", () => ({
  platformFetch: () => async (url: string, init: { body?: string; headers?: Record<string, string> }) => {
    sent = { url, init };
    return new Response(typeof body === "string" ? body : JSON.stringify(body), { status });
  },
}));

import { OpenAICompatProvider, atCapacity } from "./openaiCompat";
import { isRetryable, ProviderError } from "../errorClass";
import type { BrainConfig } from "../config";

const cfg = { keys: { openrouter: ["k"] } } as unknown as BrainConfig;
const ask = () =>
  new OpenAICompatProvider(cfg, "openrouter").chat([{ role: "user", content: "hi" }], [], {
    model: "some/model:free",
  });

describe("OpenAICompatProvider — empty replies", () => {
  it("refuses tool images rather than silently dropping their pixels", async () => {
    await expect(new OpenAICompatProvider(cfg, "openrouter").chat([
      { role: "tool", content: "Screen", images: ["PIXELS"] },
    ], [], { model: "some/model:free" })).rejects.toThrow(/cannot send images/);
  });
  it("preserves malformed tool arguments as an error for the execution boundary", async () => {
    body = { choices: [{ message: { content: null, tool_calls: [
      { id: "x", function: { name: "set_alarm", arguments: "{not-json" } },
    ] } }] };
    const reply = await ask();
    expect(reply.toolCalls[0]).toMatchObject({ name: "set_alarm", args: {} });
    expect(reply.toolCalls[0]!.argumentError).toBeTruthy();
  });
  it("treats a 200 with no text and no tool calls as a retryable failure", async () => {
    // Seen live 2026-09-23: OpenRouter's free nemotron answered 200 with nothing in it.
    body = { choices: [{ message: { role: "assistant", content: null }, finish_reason: "stop" }] };
    const err = await ask().catch((e) => e);
    expect(err).toBeInstanceOf(ProviderError);
    expect(isRetryable(err)).toBe(true);
  });

  it("reports why a reply was empty without carrying the model's reasoning", async () => {
    // Live 2026-12-01: NVIDIA's reasoning models returned null content and the whole body,
    // chain of thought included, was logged.
    body = { choices: [{ message: { content: null, reasoning_content: "SECRET THINKING" }, finish_reason: "length" }] };
    const err = (await ask().catch((e) => e)) as ProviderError;
    expect(err.detail).toBe("empty reply (finish_reason=length, reasoning_chars=15)");
    expect(err.detail).not.toContain("SECRET");
  });

  it("still returns a real answer", async () => {
    body = { choices: [{ message: { role: "assistant", content: " Hello. " } }] };
    await expect(ask()).resolves.toEqual({ text: "Hello.", toolCalls: [] });
  });
});

describe("Cloudflare Workers AI and Z.ai", () => {
  const ACCOUNT = "0123456789abcdef0123456789abcdef";
  const both = {
    keys: { cloudflare: [`${ACCOUNT}:cfut_token`], zai: ["zai-key"] },
  } as unknown as BrainConfig;
  const hi = [{ role: "user" as const, content: "hi" }];

  it("builds the Cloudflare URL and token from accountId:apiToken, thinking off for glm", async () => {
    status = 200;
    body = { choices: [{ message: { content: "ok" } }] };
    await new OpenAICompatProvider(both, "cloudflare").chat(hi, [], { model: "@cf/zai-org/glm-4.7-flash" });
    expect(sent!.url).toBe(
      `https://api.cloudflare.com/client/v4/accounts/${ACCOUNT}/ai/v1/chat/completions`,
    );
    expect(sent!.init.headers!.Authorization).toBe("Bearer cfut_token");
    expect(JSON.parse(sent!.init.body!).chat_template_kwargs).toEqual({ enable_thinking: false });
  });

  it("sends no thinking switch to a Cloudflare model that has none", async () => {
    status = 200;
    body = { choices: [{ message: { content: "ok" } }] };
    await new OpenAICompatProvider(both, "cloudflare").chat(hi, [], {
      model: "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
    });
    expect(JSON.parse(sent!.init.body!).chat_template_kwargs).toBeUndefined();
  });

  it("rejects a Cloudflare key that is not accountId:apiToken", async () => {
    const bad = { keys: { cloudflare: ["just-a-token"] } } as unknown as BrainConfig;
    await expect(
      new OpenAICompatProvider(bad, "cloudflare").chat(hi, [], { model: "@cf/zai-org/glm-4.7-flash" }),
    ).rejects.toThrow(/accountId:apiToken/);
  });

  it("hands the native operator the Cloudflare URL and the thinking switch", async () => {
    const w = await new OpenAICompatProvider(both, "cloudflare").wire({
      model: "@cf/zai-org/glm-4.7-flash",
      keyIndex: 0,
    });
    expect(w.url).toContain(`/accounts/${ACCOUNT}/ai/v1/chat/completions`);
    expect(w.extraBody).toEqual({ chat_template_kwargs: { enable_thinking: false } });
  });

  it("disables Z.ai thinking", async () => {
    status = 200;
    body = { choices: [{ message: { content: "ok" } }] };
    await new OpenAICompatProvider(both, "zai").chat(hi, [], { model: "glm-4.7-flash" });
    expect(sent!.url).toBe("https://api.z.ai/api/paas/v4/chat/completions");
    expect(JSON.parse(sent!.init.body!).thinking).toEqual({ type: "disabled" });
  });

  it("reports Z.ai's 429 'overloaded' as a 503, but a real balance 429 stays a 429", async () => {
    status = 429;
    body = '{"error":{"code":"1305","message":"The service may be temporarily overloaded"}}';
    const busy = await new OpenAICompatProvider(both, "zai")
      .chat(hi, [], { model: "glm-4.7-flash" })
      .catch((e) => e);
    expect((busy as ProviderError).status).toBe(503);
    body = '{"error":{"code":"1113","message":"Insufficient balance or no resource package."}}';
    const broke = await new OpenAICompatProvider(both, "zai")
      .chat(hi, [], { model: "glm-4.7-flash" })
      .catch((e) => e);
    expect((broke as ProviderError).status).toBe(429);
    status = 200;
  });

  it("holds Z.ai to one request at a time", async () => {
    status = 200;
    body = { choices: [{ message: { content: "ok" } }] };
    expect(atCapacity("zai")).toBe(false);
    const first = new OpenAICompatProvider(both, "zai").chat(hi, [], { model: "glm-4.7-flash" });
    expect(atCapacity("zai")).toBe(true);
    await first;
    expect(atCapacity("zai")).toBe(false);
    expect(atCapacity("groq")).toBe(false);
  });
});
