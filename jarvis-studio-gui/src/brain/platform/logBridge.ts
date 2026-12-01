/**
 * Mirrors the app's diagnostic console lines into Android logcat.
 *
 * Why: the WebView's console never reaches logcat, so everything the TS brain logs about
 * routing and timing ("[route] groq/… answered in 640ms", "[perf] stt 910ms") was invisible
 * over ADB — a slow turn could not be diagnosed from a device log. Only lines that START with
 * a known tag are forwarded, so chat text and keys can't leak; the rest stay in the console.
 *
 * Cost: one fire-and-forget invoke per tagged line (never awaited), rate-limited, and a
 * no-op outside Tauri. Never log from a polling loop through a tagged line.
 */

import { invoke } from "@tauri-apps/api/core";
import { inTauri } from "../tools/httpClient";

const TAGGED = /^\[(?:route|perf|turn|ranker|catalog|quota|operator|tts|stt|wake)\]/i;
const MAX_CHARS = 600;
/** Lines forwarded per second at most; a runaway logger must not become IPC traffic. */
const PER_SECOND = 30;

type Level = "info" | "warn" | "error";
const LEVELS: Level[] = ["info", "warn", "error"];

let originals: Partial<Record<Level, (...args: unknown[]) => void>> | null = null;
let windowStart = 0;
let sent = 0;

const text = (v: unknown): string => {
  if (typeof v === "string") return v;
  if (v instanceof Error) return v.message;
  try {
    return JSON.stringify(v) ?? String(v);
  } catch {
    return String(v);
  }
};

/** Forward one console call if it is a tagged diagnostic line. */
export function forwardLine(level: Level, args: unknown[], now = Date.now()): boolean {
  const first = args[0];
  if (typeof first !== "string" || !TAGGED.test(first)) return false;
  if (now - windowStart >= 1000) {
    windowStart = now;
    sent = 0;
  }
  if (sent >= PER_SECOND) return false;
  sent++;
  const message = args.map(text).join(" ").slice(0, MAX_CHARS);
  void Promise.resolve()
    .then(() => invoke("plugin:phone|log_line", { level, message }))
    .catch(() => {});
  return true;
}

/** Start mirroring tagged console.info/warn/error lines. Safe to call more than once. */
export function installLogBridge(): void {
  if (originals || !inTauri()) return;
  originals = {};
  for (const level of LEVELS) {
    const original = console[level].bind(console) as (...args: unknown[]) => void;
    originals[level] = console[level] as (...args: unknown[]) => void;
    console[level] = (...args: unknown[]) => {
      original(...args);
      forwardLine(level, args);
    };
  }
}

/** Put the console back (tests). */
export function uninstallLogBridge(): void {
  windowStart = 0;
  sent = 0;
  if (!originals) return;
  for (const level of LEVELS) {
    const o = originals[level];
    if (o) console[level] = o;
  }
  originals = null;
}
