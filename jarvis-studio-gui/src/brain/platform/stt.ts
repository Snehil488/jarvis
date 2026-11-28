/* Speech-to-text — ANDROID FORK.
 *
 * Captures microphone audio in the WebView via MediaRecorder, then transcribes it
 * with Groq's Whisper Large v3 Turbo endpoint. Requires a Groq API key (free tier).
 */

import { platformFetch, withRetry } from "../tools/httpClient";
import { bytesToBase64 } from "../tools/base64";
import { splitKeys } from "../resolveConfig";
import type { SpeechLanguage } from "../config";

const GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions";
// Full v3, not turbo: Groq lists 10.3% vs 12% WER, and both return a few-second
// command in well under a second, so the accuracy is nearly free.
const WHISPER_MODEL = "whisper-large-v3";
// Biases spelling/vocabulary toward assistant commands. Whisper can echo its prompt
// on near-silence, so isNoiseTranscript() screens an exact echo.
const WHISPER_PROMPTS: Record<SpeechLanguage, string> = {
  en: "Hey JARVIS, a voice command for a phone assistant.",
  hinglish: "Hey JARVIS, open WhatsApp, mera alarm set karo, aaj ka weather kaisa hai.",
  hi: "Hey JARVIS, आज का मौसम कैसा है, अलार्म सेट करो।",
};

export function normalizeSpeechLanguage(lang: unknown): SpeechLanguage {
  return lang === "hinglish" || lang === "hi" ? lang : "en";
}

export const DEFAULT_AUTO_STOP_SEC = 2;

export function normalizeAutoStopSec(val: unknown): number {
  return typeof val === "number" && Number.isFinite(val)
    ? Math.max(0, Math.min(5, Math.round(val * 2) / 2))
    : DEFAULT_AUTO_STOP_SEC;
}

/** The first recording container the WebView supports (Whisper accepts all). */
function pickRecordMime(): string {
  if (typeof MediaRecorder === "undefined" || typeof MediaRecorder.isTypeSupported !== "function") {
    return "";
  }
  for (const m of [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/mp4",
    "audio/ogg;codecs=opus",
    "audio/3gpp",
  ]) {
    if (MediaRecorder.isTypeSupported(m)) return m;
  }
  return "";
}

/** Records a single push-to-talk turn from the microphone. */
export class MicRecorder {
  private recorder: MediaRecorder | null = null;
  private stream: MediaStream | null = null;
  private chunks: Blob[] = [];
  private audioCtx: AudioContext | null = null;
  private vadTimer: ReturnType<typeof setInterval> | null = null;

  get recording(): boolean {
    return this.recorder?.state === "recording";
  }

  /** Begin capturing. Throws if mic permission is denied / unavailable. */
  async start(opts?: { silenceMs?: number; onAutoStop?: () => void }): Promise<void> {
    if (this.recording) return;
    // Echo cancellation / noise suppression make Chromium open the mic as
    // VOICE_COMMUNICATION, which flips the phone into call mode and reroutes the next
    // reply to the earpiece (live 2026-11-28: "speaking" HUD, no audible sound).
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false },
    });
    this.chunks = [];
    const mime = pickRecordMime();
    this.recorder = mime
      ? new MediaRecorder(this.stream, { mimeType: mime })
      : new MediaRecorder(this.stream);
    this.recorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) this.chunks.push(e.data);
    };
    this.recorder.start(250);

    const silenceMs = opts?.silenceMs ?? 0;
    if (silenceMs > 0 && opts?.onAutoStop) {
      this.startSilenceMonitor(silenceMs, opts.onAutoStop);
    }
  }

  private startSilenceMonitor(silenceMs: number, onAutoStop: () => void): void {
    const Ctx =
      typeof window !== "undefined"
        ? window.AudioContext ||
          (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
        : undefined;
    if (!Ctx || !this.stream) return;
    try {
      const ctx = new Ctx();
      this.audioCtx = ctx;
      const src = ctx.createMediaStreamSource(this.stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 512;
      src.connect(analyser);
      const buf = new Float32Array(analyser.fftSize);

      let ticks = 0;
      let noiseSum = 0;
      let noiseFloor = 0.01;
      let heardSpeech = false;
      let lastSpeechAt = Date.now();

      this.vadTimer = setInterval(() => {
        if (!this.recording) return;
        analyser.getFloatTimeDomainData(buf);
        let sumSq = 0;
        for (let i = 0; i < buf.length; i += 1) sumSq += buf[i]! * buf[i]!;
        const rms = Math.sqrt(sumSq / buf.length);

        ticks += 1;
        if (ticks <= 4) {
          noiseSum += rms;
          noiseFloor = noiseSum / ticks;
          return;
        }

        const threshold = Math.max(0.025, noiseFloor * 2.5);
        const now = Date.now();
        if (rms > threshold) {
          heardSpeech = true;
          lastSpeechAt = now;
        } else if (heardSpeech && now - lastSpeechAt >= silenceMs) {
          this.stopSilenceMonitor();
          onAutoStop();
        }
      }, 100);
    } catch {
      this.stopSilenceMonitor();
    }
  }

  private stopSilenceMonitor(): void {
    if (this.vadTimer !== null) {
      clearInterval(this.vadTimer);
      this.vadTimer = null;
    }
    if (this.audioCtx) {
      void this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }
  }

  /** Stop and return the recorded audio (or null if nothing captured). */
  stop(): Promise<Blob | null> {
    return new Promise((resolve) => {
      const mr = this.recorder;
      if (!mr || mr.state === "inactive") {
        this.cleanup();
        resolve(null);
        return;
      }
      mr.onstop = () => {
        const type = mr.mimeType || "audio/webm";
        const blob = this.chunks.length ? new Blob(this.chunks, { type }) : null;
        this.cleanup();
        resolve(blob);
      };
      try {
        mr.stop();
      } catch {
        this.cleanup();
        resolve(null);
      }
    });
  }

  cancel(): void {
    try {
      this.recorder?.stop();
    } catch {
      /* ignore */
    }
    this.cleanup();
  }

  private cleanup(): void {
    this.stopSilenceMonitor();
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.recorder = null;
    this.chunks = [];
  }
}

/** Transcribe a recorded audio blob to text via Groq Whisper Large v3. `prompt: ""`
 *  sends none — the wake check needs Whisper unbiased toward writing "Hey JARVIS". */
export async function transcribeWithGroq(
  blob: Blob,
  groqKey: string,
  prompt?: string,
  language: SpeechLanguage = "en",
): Promise<string> {
  const lang = normalizeSpeechLanguage(language);
  const effectivePrompt = prompt === undefined ? WHISPER_PROMPTS[lang] : prompt;
  const type = blob.type || "";
  const ext = type.includes("wav") ? "wav" : type.includes("mp4") ? "m4a" : "webm";
  const form = new FormData();
  form.append("file", blob, `speech.${ext}`);
  form.append("model", WHISPER_MODEL);
  form.append("response_format", "json");
  // Omit "language" in Hinglish mode so Whisper auto-detects English vs. Hindi/Hinglish
  // while the Romanized prompt biases code-switched Hindi words toward Latin script.
  if (lang === "en" || lang === "hi") {
    form.append("language", lang);
  }
  form.append("temperature", "0");
  if (effectivePrompt) form.append("prompt", effectivePrompt);

  const res = await withRetry(() =>
    platformFetch()(GROQ_STT_URL, {
      method: "POST",
      headers: { Authorization: `Bearer ${groqKey}` },
      body: form,
    }),
  );
  if (!res.ok) {
    throw new Error(`Groq STT ${res.status}: ${await res.text()}`);
  }
  const json = (await res.json()) as { text?: string } | null;
  return (json?.text || "").trim();
}

const VERTEX_LANGUAGE_CODES: Record<SpeechLanguage, string[]> = {
  en: ["en-US"],
  hinglish: ["en-IN", "hi-IN"],
  hi: ["hi-IN"],
};

/** Transcribe via Google Cloud Speech-to-Text v2 (Chirp model) using Vertex AI credentials. */
export async function transcribeWithVertex(
  blob: Blob,
  saJson: string,
  region = "us-central1",
  language: SpeechLanguage = "en",
): Promise<string> {
  // Import dynamically to avoid circular deps at module load time
  const { getAccessToken, extractProjectId } = await import("../providers/vertexAuth");
  const project = extractProjectId(saJson);
  const token = await getAccessToken(saJson);

  // Convert blob to base64
  const buf = await blob.arrayBuffer();
  const audioBase64 = bytesToBase64(new Uint8Array(buf));

  const body = JSON.stringify({
    config: {
      autoDecodingConfig: {},
      model: "chirp_2",
      languageCodes: VERTEX_LANGUAGE_CODES[normalizeSpeechLanguage(language)],
      features: { enableAutomaticPunctuation: true },
    },
    content: audioBase64,
  });

  const url = `https://${region}-speech.googleapis.com/v2/projects/${encodeURIComponent(project)}/locations/${encodeURIComponent(region)}:recognize`;

  const res = await withRetry(() =>
    platformFetch()(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${token}`,
      },
      body,
    }),
  );

  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`Cloud STT ${res.status}: ${detail.slice(0, 200)}`);
  }

  const json = (await res.json()) as {
    results?: Array<{ alternatives?: Array<{ transcript?: string }> }>;
  } | null;
  const results = json?.results ?? [];
  const transcript = results
    .map((r) => r?.alternatives?.[0]?.transcript ?? "")
    .join(" ")
    .trim();
  return transcript;
}

/**
 * Transcribe via the best available backend, falling back to the other one.
 *
 * Groq Whisper Large v3 is tried first: it is markedly faster than Chirp,
 * which matters most right after the wake word. (The old docstring claimed
 * "Vertex Chirp > Groq Whisper" while the code did the opposite — the code's order
 * is the one that was actually wanted, so the comment is what was wrong.)
 *
 * The real bug was the missing FALLBACK: whichever backend was chosen, a failure
 * threw straight out even when working credentials for the other one were sitting
 * right there, so a Groq rate-limit took voice input down completely for a user who
 * also had a Vertex service account.
 */
export async function transcribe(
  blob: Blob,
  keys: { groqKey?: string; vertexSaJson?: string; prompt?: string; language?: SpeechLanguage },
): Promise<string> {
  // The Groq field may hold several keys, one per line; the whole string in the
  // Bearer header broke voice for anyone who pasted more than one.
  const [groqKey] = splitKeys(keys.groqKey);
  const saJson = (keys.vertexSaJson || "").trim();
  const language = normalizeSpeechLanguage(keys.language);
  if (!groqKey && !saJson) {
    throw new Error(
      "Voice needs either a Vertex AI service account (recommended) or a Groq API key. Add one in Settings.",
    );
  }
  if (groqKey) {
    try {
      return await transcribeWithGroq(blob, groqKey, keys.prompt, language);
    } catch (err) {
      if (!saJson) throw err;
      console.warn("Groq STT failed, falling back to Vertex Chirp:", err);
    }
  }
  return transcribeWithVertex(blob, saJson, "us-central1", language);
}

/**
 * Whisper (and Chirp) reliably "hallucinate" a short stock phrase when handed near-
 * silence or unintelligible noise — most often "Thank you." / "Thanks for watching!" /
 * "you" / "Bye." — because those dominate its training data's trailing frames. After
 * the wake word, an empty command window would otherwise fire one of these as a real
 * command (JARVIS replying to a phantom "thank you"). This screens them out. Kept to
 * whole-utterance matches so it never eats a genuine short command like "call mom".
 */
const HALLUCINATION_PHRASES = new Set([
  "thank you",
  "thank you.",
  "thanks",
  "thanks.",
  "thank you very much",
  "thanks for watching",
  "thanks for watching!",
  "thank you for watching",
  "thank you for watching.",
  "please subscribe",
  "you",
  "bye",
  "bye.",
  "bye bye",
  "goodbye",
  "so",
  "okay",
  "ok",
  "the",
  "i'm sorry",
  "silence",
  "[silence]",
  "[ silence ]",
  "music",
  "[music]",
  "[ music ]",
  "applause",
  "[applause]",
  "you're welcome",
  "see you next time",
]);

// The wake word may already be stripped, so match each prompt's tail.
const PROMPT_ECHO =
  /^(?:hey jarvis )?(?:a voice command for a phone assistant|open whatsapp mera alarm set karo aaj ka weather kaisa hai|आज का मौसम कैसा है अलार्म सेट करो)$/;

export function isNoiseTranscript(text: string): boolean {
  const norm = (text || "")
    .toLowerCase()
    .replace(/[.!?,;:"'”“]/g, "")
    .replace(/\s+/g, " ")
    .trim();
  if (!norm) return true;
  return HALLUCINATION_PHRASES.has(norm) || PROMPT_ECHO.test(norm);
}

/** True when this WebView can capture microphone audio. */
export function micAvailable(): boolean {
  return (
    typeof navigator !== "undefined" &&
    !!navigator.mediaDevices &&
    typeof navigator.mediaDevices.getUserMedia === "function" &&
    typeof window !== "undefined" &&
    "MediaRecorder" in window
  );
}
