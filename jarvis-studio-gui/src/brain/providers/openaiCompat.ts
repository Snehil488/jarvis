/**
 * OpenAI-compatible providers — Groq, OpenRouter, Mistral and NVIDIA NIM share one
 * chat-completions wire shape, so they share this one class, parameterised by preset.
 *
 * Why more than Groq: the user runs on free tiers only, and every free tier has a
 * small per-minute and per-day ceiling. Pooling several providers' free quota — each
 * behind the same quota.ts pacing — is the only zero-cost way to more headroom.
 * Their model ids are DISCOVERED (providers/catalog.ts), never pinned: OpenRouter's
 * free catalog in particular turns over within weeks.
 */

import type { BrainConfig } from "../config";
import type { ChatMessage, ToolCall, ToolDeclaration } from "../types";
import { parseToolArguments } from "../tools/validation";
import { toOpenAITools } from "../tools/registry";
import { platformFetch } from "../tools/httpClient";
import { GROQ_DEFAULT } from "../resolveConfig";
import { ProviderError, retryAfterMsFrom } from "../errorClass";
import * as quota from "../quota";
import type { ChatOpts, LLMProvider, LLMReply, ProviderWire } from "./index";

export interface CompatPreset {
  label: string;
  chatUrl: string;
  modelsUrl: string;
  /** Groq takes `max_completion_tokens`; Mistral, OpenRouter and NVIDIA take `max_tokens`. */
  maxTokensField: "max_completion_tokens" | "max_tokens";
  /** Groq accepts `reasoning_effort` on gpt-oss/qwen; elsewhere it is left out. */
  reasoningEffort?: boolean;
  /** Extra request-body fields for a model: switching a reasoning model's thinking off,
   *  which is a large per-call latency win and is spelled differently per provider. */
  extraBody?: (model: string) => Record<string, unknown> | undefined;
  /** Credentials that carry more than a token. Cloudflare's URL holds the account id, so
   *  its key is stored as "accountId:apiToken"; this turns one into the URL and token. */
  endpoint?: (rawKey: string) => { url: string; token: string };
  /** Models to route through, when the provider has no usable /models listing. */
  staticModels?: string[];
  /** Most requests allowed in flight at once. A hedge never targets a provider at its cap. */
  maxConcurrent?: number;
  /** A failure body that means "busy right now", not "out of quota" — benched briefly. */
  busyBody?: RegExp;
}

export const OPENAI_COMPAT = {
  groq: {
    label: "Groq",
    chatUrl: "https://api.groq.com/openai/v1/chat/completions",
    modelsUrl: "https://api.groq.com/openai/v1/models",
    maxTokensField: "max_completion_tokens",
    reasoningEffort: true,
  },
  openrouter: {
    label: "OpenRouter",
    chatUrl: "https://openrouter.ai/api/v1/chat/completions",
    modelsUrl: "https://openrouter.ai/api/v1/models",
    maxTokensField: "max_tokens",
  },
  mistral: {
    label: "Mistral",
    chatUrl: "https://api.mistral.ai/v1/chat/completions",
    modelsUrl: "https://api.mistral.ai/v1/models",
    maxTokensField: "max_tokens",
  },
  nvidia: {
    label: "NVIDIA NIM",
    chatUrl: "https://integrate.api.nvidia.com/v1/chat/completions",
    modelsUrl: "https://integrate.api.nvidia.com/v1/models",
    maxTokensField: "max_tokens",
  },
  // Workers AI. Measured on the S20 FE 2026-11-30: glm-4.7-flash ~0.8s with tool calls
  // correct; llama-3.3-70b-fast ~1.1-1.9s. The key is "accountId:apiToken".
  cloudflare: {
    label: "Cloudflare Workers AI",
    chatUrl: "",
    modelsUrl: "",
    maxTokensField: "max_tokens",
    endpoint: (raw) => {
      const i = raw.indexOf(":");
      const account = i > 0 ? raw.slice(0, i).trim() : "";
      const token = i > 0 ? raw.slice(i + 1).trim() : "";
      if (!/^[0-9a-f]{32}$/i.test(account) || !token) {
        throw new Error("Cloudflare key must be accountId:apiToken");
      }
      return {
        url: `https://api.cloudflare.com/client/v4/accounts/${account}/ai/v1/chat/completions`,
        token,
      };
    },
    extraBody: (model) =>
      /glm|qwen/i.test(model) ? { chat_template_kwargs: { enable_thinking: false } } : undefined,
    staticModels: ["@cf/zai-org/glm-4.7-flash", "@cf/meta/llama-3.3-70b-instruct-fp8-fast"],
    busyBody: /capacity temporarily exceeded/i,
  },
  // Free tier is glm-4.7-flash / glm-4.5-flash only (the paid ones answer "Insufficient
  // balance"). Measured 2026-11-30: 0.8-1.4s, but 2 of 8 calls were 429 code 1305
  // "temporarily overloaded" and one stalled 24s — a last resort, one request at a time.
  zai: {
    label: "Z.ai",
    chatUrl: "https://api.z.ai/api/paas/v4/chat/completions",
    modelsUrl: "",
    maxTokensField: "max_tokens",
    extraBody: () => ({ thinking: { type: "disabled" } }),
    staticModels: ["glm-4.7-flash", "glm-4.5-flash"],
    maxConcurrent: 1,
    busyBody: /"code"\s*:\s*"?1305\b|temporarily overloaded/i,
  },
} satisfies Record<string, CompatPreset>;

export type CompatId = keyof typeof OPENAI_COMPAT;

/** The pooled free providers, in the order the ladder tries them after Gemini/Groq.
 *  Mistral last: its free tier trains on what it's sent. */
export const EXTRA_PROVIDERS = ["openrouter", "nvidia", "cloudflare", "zai", "mistral"] as const;
export type ExtraProviderId = (typeof EXTRA_PROVIDERS)[number];

const inFlight = new Map<string, number>();

/** True while [provider] has as many requests running as its preset allows. */
export function atCapacity(provider: string): boolean {
  const cap = (OPENAI_COMPAT as Record<string, CompatPreset>)[provider]?.maxConcurrent;
  return cap != null && (inFlight.get(provider) ?? 0) >= cap;
}

export function isCompatProvider(id: string): id is CompatId {
  return Object.prototype.hasOwnProperty.call(OPENAI_COMPAT, id);
}

export class OpenAICompatProvider implements LLMProvider {
  readonly name: CompatId;
  private readonly preset: CompatPreset;
  constructor(
    private cfg: BrainConfig,
    id: CompatId = "groq",
  ) {
    this.name = id;
    this.preset = OPENAI_COMPAT[id];
  }

  private key(keyIndex: number): string {
    const key = this.cfg.keys[this.name]?.[keyIndex];
    if (!key) throw new Error(`${this.preset.label} API key missing`);
    return key;
  }

  /** Only Groq has a sensible default to swap a Gemini id for; the pooled providers'
   *  routes always carry a discovered model id of their own. */
  private model(requested: string): string {
    return this.name === "groq" && /^(gemini|gemma)/i.test(requested) ? GROQ_DEFAULT : requested;
  }

  /** The URL and bearer token for one key — a preset with an `endpoint` derives both
   *  from the stored credential, the rest use their fixed URL and the key as the token. */
  private target(keyIndex: number): { url: string; token: string } {
    const raw = this.key(keyIndex);
    return this.preset.endpoint ? this.preset.endpoint(raw) : { url: this.preset.chatUrl, token: raw };
  }

  /** Where and how the native phone operator should POST for this route. */
  async wire(route: { model: string; keyIndex: number }): Promise<ProviderWire> {
    const model = this.model(route.model);
    const { url, token } = this.target(route.keyIndex);
    const extraBody = this.preset.extraBody?.(model);
    return {
      url,
      headers: { Authorization: `Bearer ${token}` },
      model,
      format: "openai",
      maxTokensField: this.preset.maxTokensField,
      ...(this.preset.reasoningEffort && /gpt-oss|qwen/i.test(model)
        ? { reasoningEffort: "low" }
        : {}),
      ...(extraBody ? { extraBody } : {}),
    };
  }

  async chat(
    messages: ChatMessage[],
    tools: ToolDeclaration[],
    opts?: ChatOpts,
  ): Promise<LLMReply> {
    inFlight.set(this.name, (inFlight.get(this.name) ?? 0) + 1);
    try {
      return await this.chatOnce(messages, tools, opts);
    } finally {
      inFlight.set(this.name, Math.max(0, (inFlight.get(this.name) ?? 1) - 1));
    }
  }

  private async chatOnce(
    messages: ChatMessage[],
    tools: ToolDeclaration[],
    opts?: ChatOpts,
  ): Promise<LLMReply> {
    if (messages.some((message) => message.images?.length))
      throw new Error("This provider client cannot send images. Choose an image-capable route.");
    const keyIndex = opts?.keyIndex ?? 0;
    const { url, token } = this.target(keyIndex);
    const model = this.model(opts?.model ?? this.cfg.model);

    const body = {
      model,
      ...this.preset.extraBody?.(model),
      messages: toOpenAIMessages(messages),
      ...(tools.length ? { tools: toOpenAITools(tools), tool_choice: "auto" as const } : {}),
      // Cap generation for mechanical callers. Turn reasoning down too, but ONLY
      // where the field is accepted — a plain llama 400s on an unknown param.
      ...(opts?.maxOutputTokens ? { [this.preset.maxTokensField]: opts.maxOutputTokens } : {}),
      ...(opts?.disableThinking && this.preset.reasoningEffort && /gpt-oss|qwen/i.test(model)
        ? { reasoning_effort: "low" as const }
        : {}),
    };

    const res = await platformFetch(opts?.timeoutMs)(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify(body),
      signal: opts?.signal,
    });

    // Groq (and others that send x-ratelimit-* headers) report remaining quota on
    // EVERY response, 200 included — that's what lets the next turn skip a spent
    // route instead of spending a 429 to rediscover it.
    const route: quota.Route = { provider: this.name, model, keyIndex };
    quota.noteResponse(route, res.status, res.headers);

    if (!res.ok) {
      const detail = await res.text();
      // "Busy right now" arrives as a 429 on some providers (Z.ai code 1305, Cloudflare
      // "capacity temporarily exceeded"). Read as quota it climbs the day-long ladder, so
      // it is reported as the 503 it is and gets the short overloaded bench instead.
      const busy = res.status === 429 && this.preset.busyBody?.test(detail);
      throw new ProviderError(`${this.preset.label} ${busy ? 503 : res.status}`, {
        status: busy ? 503 : res.status,
        retryAfterMs: retryAfterMsFrom(res.headers, detail),
        // Long enough for errorClass.limitWindow to see which quota window hit.
        detail: detail.slice(0, 2_000),
      });
    }
    const json = (await res.json()) as {
      choices?: Array<{
        message?: {
          content?: string | null;
          tool_calls?: Array<{ id?: string; function?: { name?: string; arguments?: string } }>;
        };
      }>;
    } | null;
    const msg = json?.choices?.[0]?.message ?? {};
    const toolCalls: ToolCall[] = (msg.tool_calls ?? []).map((tc, i) => ({
      id: tc.id ?? `${this.name}-${i}`,
      name: tc.function?.name ?? "",
      ...parseToolArguments(tc.function?.arguments),
    }));
    const text = (msg.content ?? "").trim();
    // A 200 with nothing in it is a failed call, not an answer: OpenRouter's free
    // nemotron did this 3× in a row on 2026-09-23 and the reply would have been
    // blank. As a 5xx the ladder benches the route briefly and tries the next one.
    if (!text && !toolCalls.length) {
      // Say why it was empty, not what the model wrote: the body can carry its reasoning.
      const choice = json?.choices?.[0] as { finish_reason?: string; message?: { reasoning_content?: string } } | undefined;
      throw new ProviderError(`${this.preset.label} returned an empty reply`, {
        status: 502,
        detail: `empty reply (finish_reason=${choice?.finish_reason ?? "none"}, reasoning_chars=${choice?.message?.reasoning_content?.length ?? 0})`,
      });
    }
    quota.onSuccess(route);
    return { text, toolCalls };
  }
}

function toOpenAIMessages(messages: ChatMessage[]) {
  const out: Array<Record<string, unknown>> = [];
  for (const m of messages) {
    if (m.role === "system") {
      out.push({ role: "system", content: m.content });
      continue;
    }
    if (m.role === "tool") {
      out.push({
        role: "tool",
        tool_call_id: m.toolCallId ?? "call_0",
        content: m.content,
      });
      continue;
    }
    if (m.role === "assistant" && m.toolCalls?.length) {
      out.push({
        role: "assistant",
        content: m.content || null,
        tool_calls: m.toolCalls.map((tc, i) => ({
          id: tc.id ?? `call_${i}`,
          type: "function",
          function: { name: tc.name, arguments: JSON.stringify(tc.args ?? {}) },
        })),
      });
      continue;
    }
    out.push({
      role: m.role === "assistant" ? "assistant" : "user",
      content: m.content,
    });
  }
  return out;
}
