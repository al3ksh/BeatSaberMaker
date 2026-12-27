import { defineConfig } from "@playwright/test";

// The hosted Windows runner has no GPU: the 3D viewer is drawn by the CPU at 1-3 fps there, and two
// apps at once starve each other (viewer test 16 s alone, 46 s next to another app on one core).
// So CI runs one app at a time and waits longer; a local run keeps the strict limits.
const ci = Boolean(process.env.CI);

export default defineConfig({
  testDir: "./e2e",
  timeout: ci ? 180000 : 60000,
  expect: { timeout: ci ? 15000 : 5000 },
  workers: ci ? 1 : undefined,
  retries: ci ? 1 : 0,
  use: {
    trace: "retain-on-failure",
  },
});
