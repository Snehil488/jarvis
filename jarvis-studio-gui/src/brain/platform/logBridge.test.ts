import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const invokeMock = vi.fn(async (_cmd: string, _args?: unknown) => ({ ok: true }));
let tauri = true;
vi.mock("@tauri-apps/api/core", () => ({
  invoke: (cmd: string, args?: unknown) => invokeMock(cmd, args),
}));
vi.mock("../tools/httpClient", () => ({ inTauri: () => tauri }));

import { forwardLine, installLogBridge, uninstallLogBridge } from "./logBridge";

const flush = () => new Promise((r) => setTimeout(r, 0));

describe("logBridge", () => {
  beforeEach(() => {
    invokeMock.mockClear();
    invokeMock.mockImplementation(async () => ({ ok: true }));
    tauri = true;
    uninstallLogBridge();
  });
  afterEach(() => uninstallLogBridge());

  it("forwards tagged lines to logcat with their level", async () => {
    expect(forwardLine("info", ["[route] groq/gpt-oss-120b answered (smart) in 640ms"])).toBe(true);
    expect(forwardLine("warn", ["[route] x benched", { status: 503 }])).toBe(true);
    await flush();
    expect(invokeMock).toHaveBeenCalledWith("plugin:phone|log_line", {
      level: "info",
      message: "[route] groq/gpt-oss-120b answered (smart) in 640ms",
    });
    expect(invokeMock).toHaveBeenCalledWith("plugin:phone|log_line", {
      level: "warn",
      message: '[route] x benched {"status":503}',
    });
  });

  it("never forwards untagged lines, so chat text and keys stay out of logcat", async () => {
    expect(forwardLine("info", ["user said: open spotify"])).toBe(false);
    expect(forwardLine("info", [{ route: 1 }])).toBe(false);
    expect(forwardLine("error", ["Authorization: Bearer abc"])).toBe(false);
    await flush();
    expect(invokeMock).not.toHaveBeenCalled();
  });

  it("caps the line length and the rate", async () => {
    forwardLine("info", ["[perf] " + "x".repeat(2000)], 5_000);
    await flush();
    expect((invokeMock.mock.calls[0]![1] as { message: string }).message).toHaveLength(600);
    invokeMock.mockClear();
    let forwarded = 0;
    for (let i = 0; i < 100; i++) if (forwardLine("info", ["[perf] n"], 9_000)) forwarded++;
    expect(forwarded).toBe(30);
    expect(forwardLine("info", ["[perf] later"], 10_500)).toBe(true);
  });

  it("swallows a failing bridge", async () => {
    invokeMock.mockImplementation(async () => {
      throw new Error("no plugin");
    });
    expect(() => forwardLine("info", ["[turn] ok"])).not.toThrow();
    await flush();
  });

  it("mirrors console calls once installed, and restores them on uninstall", async () => {
    const info = console.info;
    installLogBridge();
    installLogBridge(); // second call is a no-op
    const spy = vi.spyOn(console, "info");
    console.info("[route] hello");
    console.info("plain line");
    await flush();
    expect(invokeMock).toHaveBeenCalledTimes(1);
    spy.mockRestore();
    uninstallLogBridge();
    expect(console.info).toBe(info);
  });

  it("does nothing outside Tauri", () => {
    tauri = false;
    const info = console.info;
    installLogBridge();
    expect(console.info).toBe(info);
  });
});
