import { describe, expect, it } from "vitest";
import { ENVIRONMENT_IDS } from "../../electron/game";
import { ENVIRONMENT_LABELS_EN } from "./en";

describe("backgrounds", () => {
  it("are the same in the main process as in the app", () => {
    expect(["auto", ...ENVIRONMENT_IDS]).toEqual(Object.keys(ENVIRONMENT_LABELS_EN));
  });
});
