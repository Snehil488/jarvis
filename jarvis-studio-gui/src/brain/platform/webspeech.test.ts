import { describe, expect, it } from "vitest";
import { endsWithQuestion } from "./webspeech";

describe("endsWithQuestion", () => {
  it("listens for an answer only when the reply ends by asking one", () => {
    expect(endsWithQuestion("Which one, the blue or the red?")).toBe(true);
    expect(endsWithQuestion("Shall I send it? ")).toBe(true);
    expect(endsWithQuestion('Did you mean "Alba?"')).toBe(true);
    expect(endsWithQuestion("**Want me to open it?**")).toBe(true);
    expect(endsWithQuestion("Kya main ise open karu? 😊")).toBe(true);
    expect(endsWithQuestion("क्या मैं इसे खोल दूँ?")).toBe(true);
    expect(endsWithQuestion("Want it louder? Done, volume is at 60%.")).toBe(false);
    expect(endsWithQuestion("Timer set for five minutes.")).toBe(false);
    expect(endsWithQuestion("")).toBe(false);
  });
});
