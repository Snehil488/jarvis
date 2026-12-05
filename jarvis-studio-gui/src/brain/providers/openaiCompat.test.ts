import { describe, it, expect, vi } from "vitest";

let body: unknown = null;
let status = 200;
let sent: Record<string, unknown> = {};
let sentReq: { url: string; init: { body?: string; headers?: Record<string, string> } } | null =
  null;
vi.mock("../tools/httpClient", () => ({
  platformFetch: () => async (url: string, init: { body?: string; headers?: Record<string, string> }) => {
    sentReq = { url, init };
    sent = init.body ? (JSON.parse(init.body) as Record<string, unknown>) : {};
    return new Response(typeof body === "string" ? body : JSON.stringify(body), { status });
  },
}));

import {
  OpenAICompatProvider,
  atCapacity,
  leadingSystem,
  toOpenAIMessages,
  wordsInsteadOfCall,
} from "./openaiCompat";
import { isRetryable, ProviderError } from "../errorClass";
import type { BrainConfig } from "../config";
import type { ChatMessage } from "../types";

const cfg = { keys: { openrouter: ["k"] } } as unknown as BrainConfig;
const ask = () =>
  new OpenAICompatProvider(cfg, "openrouter").chat([{ role: "user", content: "hi" }], [], {
    model: "some/model:free",
  });

describe("OpenAICompatProvider — empty replies", () => {
  it("refuses tool images rather than silently dropping their pixels", async () => {
    await expect(
      new OpenAICompatProvider(cfg, "openrouter").chat(
        [{ role: "tool", content: "Screen", images: ["PIXELS"] }],
        [],
        { model: "some/model:free" },
      ),
    ).rejects.toThrow(/cannot send images/);
  });
  it("preserves malformed tool arguments as an error for the execution boundary", async () => {
    body = {
      choices: [
        {
          message: {
            content: null,
            tool_calls: [{ id: "x", function: { name: "set_alarm", arguments: "{not-json" } }],
          },
        },
      ],
    };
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

  it("requires a tool call only where the provider documents how (tool_choice)", async () => {
    body = { choices: [{ message: { role: "assistant", content: "ok" } }] };
    const tools = [{ name: "reply", description: "answer" }];
    const keys = { groq: ["k"], mistral: ["k"], nvidia: ["k"], openrouter: ["k"] };
    const choice = async (id: "groq" | "mistral" | "nvidia" | "openrouter", forceTool: boolean) => {
      await new OpenAICompatProvider({ keys } as unknown as BrainConfig, id).chat(
        [{ role: "user", content: "hi" }],
        tools,
        { model: "m", forceTool },
      );
      return sent.tool_choice;
    };
    expect(await choice("groq", true)).toBe("required");
    expect(await choice("openrouter", true)).toBe("required");
    expect(await choice("mistral", true)).toBe("any");
    expect(await choice("nvidia", true)).toBe("auto");
    expect(await choice("groq", false)).toBe("auto");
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

  it("marks a reply that stopped at the output limit as cut off", async () => {
    body = {
      choices: [{ message: { content: "<!DOCTYPE html><html><bo" }, finish_reason: "length" }],
    };
    await expect(ask()).resolves.toMatchObject({ text: "<!DOCTYPE html><html><bo", cutOff: true });
  });
});

describe("a forced call answered in words (Groq 400 tool_use_failed)", () => {
  const failed = (failed_generation: string) => ({
    error: {
      message: "Tool choice is required, but model did not call a tool",
      type: "invalid_request_error",
      code: "tool_use_failed",
      failed_generation,
    },
  });
  const forced = (forceTool: boolean) =>
    new OpenAICompatProvider({ keys: { groq: ["k"] } } as unknown as BrainConfig, "groq").chat(
      [{ role: "user", content: "capital of France?" }],
      [{ name: "reply", description: "answer" }],
      { model: "m", forceTool },
    );

  it("takes the words as the answer instead of failing over to another model", async () => {
    body = failed("The capital of France is Paris.");
    status = 400;
    try {
      expect(await forced(true)).toEqual({
        text: "The capital of France is Paris.",
        toolCalls: [],
      });
      // unforced, a 400 is still the error it always was
      expect(await forced(false).catch((e) => e)).toBeInstanceOf(ProviderError);
    } finally {
      status = 200;
    }
  });

  it("keeps a malformed call, or any other 400, an error", () => {
    expect(
      wordsInsteadOfCall(JSON.stringify(failed('<function=device_control{"action":"x"}>'))),
    ).toBe("");
    expect(wordsInsteadOfCall(JSON.stringify(failed('{"name":"reply"}')))).toBe("");
    expect(wordsInsteadOfCall(JSON.stringify({ error: { code: "model_not_found" } }))).toBe("");
    expect(wordsInsteadOfCall("not json")).toBe("");
  });
});

describe("OpenAICompatProvider — reasoning effort", () => {
  const groq = { keys: { groq: ["k"] } } as unknown as BrainConfig;
  const effort = async (model: string, opts: Record<string, unknown>) => {
    body = { choices: [{ message: { role: "assistant", content: "ok" } }] };
    status = 200;
    await new OpenAICompatProvider(groq, "groq").chat([{ role: "user", content: "hi" }], [], {
      model,
      ...opts,
    });
    return sent.reasoning_effort;
  };

  it("turns reasoning down only in the values each Groq model documents", async () => {
    expect(await effort("openai/gpt-oss-120b", { thinking: "low" })).toBe("low");
    expect(await effort("openai/gpt-oss-120b", {})).toBeUndefined();
    // Qwen 3: none (instruct mode) for a greeting; low only on a point release that takes it
    // (qwen3-32b knows none|default). A plain llama 400s on the field.
    expect(await effort("qwen/qwen3-32b", { thinking: "minimal" })).toBe("none");
    expect(await effort("qwen/qwen3-32b", { thinking: "low" })).toBeUndefined();
    expect(await effort("qwen/qwen3.8-27b", { thinking: "low" })).toBe("low");
    expect(await effort("llama-3.3-70b-versatile", { thinking: "minimal" })).toBeUndefined();
    // Thinking off (mechanical callers): Qwen 3's real off, gpt-oss's least.
    expect(await effort("qwen/qwen3-32b", { disableThinking: true })).toBe("none");
    expect(await effort("openai/gpt-oss-20b", { disableThinking: true })).toBe("low");
  });

  // The native operator sends what wire() hands it (NativeOperator.kt): it used to get "low"
  // for Qwen 3, which Groq documents as none|default.
  it("hands the native operator each model's furthest-down value", async () => {
    const wire = (model: string) =>
      new OpenAICompatProvider(groq, "groq").wire({ model, keyIndex: 0 });
    expect((await wire("qwen/qwen3.8-27b")).reasoningEffort).toBe("none");
    expect((await wire("openai/gpt-oss-120b")).reasoningEffort).toBe("low");
    expect(await wire("llama-3.3-70b-versatile")).not.toHaveProperty("reasoningEffort");
  });
});

describe("OpenAICompatProvider — a request's late system note", () => {
  const convo = [
    { role: "system" as const, content: "PROMPT" },
    { role: "user" as const, content: "earlier" },
    { role: "assistant" as const, content: "reply" },
    { role: "system" as const, content: "NOTE" },
    { role: "user" as const, content: "now" },
  ];
  const sentRoles = async (id: "groq" | "openrouter") => {
    body = { choices: [{ message: { role: "assistant", content: "ok" } }] };
    status = 200;
    const keyed = { keys: { [id]: ["k"] } } as unknown as BrainConfig;
    await new OpenAICompatProvider(keyed, id).chat(convo, [], { model: "m" });
    return (sent.messages as Array<{ role: string; content: string }>).map(
      (m) => `${m.role}:${m.content}`,
    );
  };

  it("stays after the history on Groq, so the prompt and history are one cached prefix", async () => {
    expect(await sentRoles("groq")).toEqual([
      "system:PROMPT",
      "user:earlier",
      "assistant:reply",
      "system:NOTE",
      "user:now",
    ]);
  });

  it("is folded into the leading prompt where a late system message may be refused", async () => {
    expect(await sentRoles("openrouter")).toEqual([
      "system:PROMPT\n\nNOTE",
      "user:earlier",
      "assistant:reply",
      "user:now",
    ]);
    // Nothing to fold: the same array back.
    const plain = [convo[0]!, convo[4]!];
    expect(leadingSystem(plain)).toBe(plain);
  });
});

describe("OpenAICompatProvider — tool-call ids in a chained request", () => {
  const keys = { keys: { groq: ["k"], mistral: ["k"] } } as unknown as BrainConfig;
  const result = (toolCallId: string): ChatMessage => ({
    role: "tool",
    toolCallId,
    toolName: "get_time",
    content: '{"ok":true}',
  });
  const call = (id: string) => ({ id, name: "get_time", args: {} });
  // A request's rounds as different routes answered them: a replayed history call, a round
  // with a Gemini and a Groq id, and a round that reused a Gemini number (as each once did).
  const convo: ChatMessage[] = [
    { role: "user", content: "what time is it" },
    { role: "assistant", content: "", toolCalls: [call("h1_0")] },
    result("h1_0"),
    { role: "assistant", content: "It's noon." },
    { role: "user", content: "and now?" },
    { role: "assistant", content: "", toolCalls: [call("gemini-0"), call("call_k3jx8")] },
    result("gemini-0"),
    result("call_k3jx8"),
    { role: "assistant", content: "", toolCalls: [call("gemini-0")] },
    result("gemini-0"),
  ];
  const ids = (messages: Array<Record<string, unknown>>) =>
    messages.flatMap((m) =>
      m.role === "tool"
        ? [`result:${m.tool_call_id as string}`]
        : ((m.tool_calls as Array<{ id: string }> | undefined) ?? []).map((c) => `call:${c.id}`),
    );

  it("gives Mistral nine letters and digits: a call and its result alike, each call its own", async () => {
    const renamed = ids(toOpenAIMessages(convo, true));
    expect(renamed).toEqual([
      "call:call00000",
      "result:call00000",
      "call:call00001",
      "call:call00002",
      "result:call00001",
      "result:call00002",
      "call:call00003",
      "result:call00003",
    ]);
    expect(renamed.every((s) => /^[a-zA-Z0-9]{9}$/.test(s.split(":")[1]!))).toBe(true);
    // The same names every time the conversation is sent.
    expect(ids(toOpenAIMessages(convo, true))).toEqual(renamed);
    // Only Mistral's preset renames them.
    body = { choices: [{ message: { content: "ok" } }] };
    status = 200;
    await new OpenAICompatProvider(keys, "mistral").chat(convo, [], {
      model: "mistral-small-latest",
    });
    expect(ids(sent.messages as Array<Record<string, unknown>>)).toEqual(renamed);
    await new OpenAICompatProvider(keys, "groq").chat(convo, [], { model: "m" });
    expect(ids(sent.messages as Array<Record<string, unknown>>)).toContain("call:h1_0");
  });

  it("names a call sent back with no id (or an empty one) uniquely, and empty arguments as none", async () => {
    body = {
      choices: [
        {
          message: {
            tool_calls: [
              { id: "", function: { name: "get_time", arguments: "" } },
              { function: { name: "get_weather", arguments: " " } },
            ],
          },
        },
      ],
    };
    status = 200;
    const reply = () =>
      new OpenAICompatProvider(keys, "mistral").chat([{ role: "user", content: "time?" }], [], {
        model: "mistral-small-latest",
      });
    const calls = [...(await reply()).toolCalls, ...(await reply()).toolCalls];
    expect(calls.every((c) => c.id.startsWith("mistral-"))).toBe(true);
    expect(new Set(calls.map((c) => c.id)).size).toBe(4);
    expect(calls[0]).toEqual({
      id: calls[0]!.id,
      name: "get_time",
      args: {},
      model: "mistral-small-latest",
    });
    expect(calls[1]!.argumentError).toBeUndefined();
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
    expect(sentReq!.url).toBe(
      `https://api.cloudflare.com/client/v4/accounts/${ACCOUNT}/ai/v1/chat/completions`,
    );
    expect(sentReq!.init.headers!.Authorization).toBe("Bearer cfut_token");
    expect(JSON.parse(sentReq!.init.body!).chat_template_kwargs).toEqual({ enable_thinking: false });
  });

  it("sends no thinking switch to a Cloudflare model that has none", async () => {
    status = 200;
    body = { choices: [{ message: { content: "ok" } }] };
    await new OpenAICompatProvider(both, "cloudflare").chat(hi, [], {
      model: "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
    });
    expect(JSON.parse(sentReq!.init.body!).chat_template_kwargs).toBeUndefined();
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
    expect(sentReq!.url).toBe("https://api.z.ai/api/paas/v4/chat/completions");
    expect(JSON.parse(sentReq!.init.body!).thinking).toEqual({ type: "disabled" });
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
