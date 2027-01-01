import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { _electron as electron, expect, test } from "@playwright/test";

const APP_DIR = path.resolve(__dirname, "..");
const FAKE_ENGINE = path.resolve(__dirname, "fake-engine.mjs");
// eslint-disable-next-line @typescript-eslint/no-require-imports
const electronExe = require("electron") as string;

async function launchApp(extraEnv: Record<string, string>) {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "bsm-e2e-"));
  const userData = path.join(tmp, "userData");
  fs.mkdirSync(userData, { recursive: true });

  const electronApp = await electron.launch({
    executablePath: electronExe,
    args: [APP_DIR],
    env: {
      ...process.env,
      BSM_USER_DATA_DIR: userData,
      BSM_SKIP_ENGINE_PACK: "1",
      BSM_DISABLE_UPDATER: "1",
      BSM_MUTE_AUDIO: "1",
      BSM_BSMANAGER_INSTANCES: path.join(tmp, "no-bsmanager"),
      BSM_ENGINE_CMD: process.execPath,
      BSM_ENGINE_ARGS: JSON.stringify([FAKE_ENGINE]),
      ...extraEnv,
    },
  });
  const page = await electronApp.firstWindow();
  return { tmp, userData, electronApp, page };
}

test.describe("BeatSaberMaker Electron E2E", () => {
  test("1. New Map asks for the game folder, and a detected one is used without asking", async () => {
    const tmp1 = fs.mkdtempSync(path.join(os.tmpdir(), "bsm-e2e-fr-"));
    const bsRoot = path.join(tmp1, "Beat Saber");
    fs.mkdirSync(path.join(bsRoot, "Beat Saber_Data"), { recursive: true });

    const { electronApp, page } = await launchApp({ BSM_FAKE_DETECTED_CL: "" });
    try {
      await expect(page.getByPlaceholder(/spotify link/i)).toBeVisible();
      await expect(page.getByRole("heading", { name: "Where is Beat Saber?" })).toBeVisible();

      await electronApp.evaluate(async ({ dialog }, picked) => {
        dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [picked] });
      }, bsRoot);

      await page.getByRole("button", { name: "Choose the folder" }).click();
      await expect(page.getByRole("heading", { name: "Where is Beat Saber?" })).toHaveCount(0);
      await expect(page.getByRole("heading", { name: "Your first map starts with a song" })).toBeVisible();
    } finally {
      await electronApp.close();
      fs.rmSync(tmp1, { recursive: true, force: true });
    }

    // A detected folder leaves nothing to ask.
    const tmp2 = fs.mkdtempSync(path.join(os.tmpdir(), "bsm-e2e-auto-"));
    const detectedCl = path.join(tmp2, "CustomLevels");
    fs.mkdirSync(detectedCl, { recursive: true });
    const app2 = await launchApp({ BSM_FAKE_DETECTED_CL: detectedCl });
    try {
      await expect(app2.page.getByPlaceholder(/spotify link/i)).toBeVisible();
      await expect(app2.page.getByRole("heading", { name: "Where is Beat Saber?" })).toHaveCount(0);
    } finally {
      await app2.electronApp.close();
      fs.rmSync(tmp2, { recursive: true, force: true });
    }
  });

  test("2. happy path, ZIP export, regenerate collision (2) + trash old, and library delete", async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "bsm-e2e-happy-"));
    const cl = path.join(tmp, "CustomLevels");
    const exportZip = path.join(tmp, "exports", "GHOST.zip");
    fs.mkdirSync(cl, { recursive: true });

    const { electronApp, page } = await launchApp({
      BSM_FAKE_DETECTED_CL: cl,
      BSM_TEST_EXPORT_PATH: exportZip,
    });

    try {
      const searchBox = page.getByPlaceholder(/spotify link/i);
      await searchBox.fill("Ghost");
      await searchBox.press("Enter");
      await page.getByText("Camellia - GHOST").click();

      // Adding a map opens the queue; the finished one is shown beside the panel
      await page.getByRole("button", { name: "Generate" }).click();
      const finishedSection = page.getByTestId("queue-section-finished");
      await expect(page.getByText(/layer models/i)).toBeVisible();
      // Default pack has three difficulties, each with its own walls/bombs
      const levelsTable = page.getByTestId("done-levels-table");
      await expect(levelsTable.locator("tbody tr")).toHaveCount(3);
      await expect(levelsTable.locator("tbody tr").nth(2)).toContainText("31");

      const firstFolders = fs.readdirSync(cl);
      expect(firstFolders).toHaveLength(1);
      const firstFolderPath = path.join(cl, firstFolders[0]);

      // Switch to Library
      await page.getByRole("navigation").getByRole("button", { name: "My Maps" }).click();
      await expect(page.getByTestId("library-list").getByText("GHOST")).toBeVisible();
      await page.getByRole("button", { name: /ghost/i }).click();
      await expect(page.getByRole("button", { name: "All maps" })).toBeVisible();

      // Export ZIP
      await page.getByRole("button", { name: "Export ZIP" }).click();
      await expect(page.getByText(/zip archive saved/i)).toBeVisible();
      expect(fs.existsSync(exportZip)).toBe(true);

      // Regenerate -> opens New Map with the saved non-zero seed
      await page.getByRole("button", { name: "Regenerate" }).click();
      await expect(page.getByText(/moved to the recycle bin/i)).toBeVisible();
      const seedInput = page.locator("#bsm-seed-input");
      const savedSeed = Number(await seedInput.inputValue());
      expect(savedSeed).toBeGreaterThan(0);

      await page.getByRole("button", { name: "Queue Regeneration" }).click();
      await expect(finishedSection.getByTestId("queue-finished-title")).toHaveCount(2);

      const afterRegenFolders = fs.readdirSync(cl);
      expect(afterRegenFolders).toHaveLength(1);
      expect(afterRegenFolders[0]).toContain("(2)");
      expect(fs.existsSync(firstFolderPath)).toBe(false);

      // Delete from Library
      await page.getByRole("navigation").getByRole("button", { name: "My Maps" }).click();
      await page.getByRole("button", { name: /ghost/i }).click();
      await page.getByRole("button", { name: "Delete" }).click();
      await page.getByRole("button", { name: "Confirm" }).click();
      await expect(page.getByText(/haven't generated any maps yet/i)).toBeVisible();
      expect(fs.readdirSync(cl)).toHaveLength(0);
    } finally {
      await electronApp.close();
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  test("3. cancel mid-generation in queue marks item cancelled without broken library entry", async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "bsm-e2e-cancel-"));
    const cl = path.join(tmp, "CustomLevels");
    fs.mkdirSync(cl, { recursive: true });

    const { electronApp, page } = await launchApp({
      BSM_FAKE_DETECTED_CL: cl,
      BSM_FAKE_HANG_CANCEL: "1",
    });

    try {
      const searchBox = page.getByPlaceholder(/spotify link/i);
      await searchBox.fill("Ghost");
      await searchBox.press("Enter");
      await page.getByText("Camellia - GHOST").click();
      await page.getByRole("button", { name: "Generate" }).click();
      await expect(page.getByTestId("queue-section-now")).toBeVisible();
      await page.getByRole("button", { name: "Cancel", exact: true }).click();

      const finishedSection = page.getByTestId("queue-section-finished");
      await expect(finishedSection.getByText("Cancelled")).toBeVisible();
      await expect(page.getByRole("button", { name: "Retry" })).toBeVisible();

      await page.getByRole("navigation").getByRole("button", { name: "My Maps" }).click();
      await expect(page.getByText(/haven't generated any maps yet/i)).toBeVisible();
    } finally {
      await electronApp.close();
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  test("4. internal engine error displays friendly message in queue without Traceback", async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "bsm-e2e-err-"));
    const cl = path.join(tmp, "CustomLevels");
    fs.mkdirSync(cl, { recursive: true });

    const { electronApp, page } = await launchApp({
      BSM_FAKE_DETECTED_CL: cl,
      BSM_FAKE_FAIL_CODE: "internal",
    });

    try {
      const searchBox = page.getByPlaceholder(/spotify link/i);
      await searchBox.fill("Ghost");
      await searchBox.press("Enter");
      await page.getByText("Camellia - GHOST").click();
      await page.getByRole("button", { name: "Generate" }).click();

      const finishedSection = page.getByTestId("queue-section-finished");
      await expect(finishedSection.getByText("Failed", { exact: true })).toBeVisible();
      await expect(page.getByText(/unexpected engine error/i)).toBeVisible();
      await expect(page.getByRole("button", { name: "Open Logs" })).toBeVisible();
      const bodyText = await page.locator("body").innerText();
      expect(bodyText).not.toMatch(/traceback|secret internal error/i);
    } finally {
      await electronApp.close();
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  test("5. closing the window leaves the app in the tray, and a second start brings it back", async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "bsm-e2e-tray-"));
    const cl = path.join(tmp, "CustomLevels");
    fs.mkdirSync(cl, { recursive: true });
    const { electronApp, page } = await launchApp({ BSM_FAKE_DETECTED_CL: cl });
    const visible = () =>
      electronApp.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().map((w) => w.isVisible()));
    try {
      await expect(page.getByPlaceholder(/spotify link/i)).toBeVisible();
      await electronApp.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0].close());
      await expect.poll(visible).toEqual([false]);
      await electronApp.evaluate(({ app }) => app.emit("second-instance"));
      await expect.poll(visible).toEqual([true]);

      await page.getByRole("button", { name: "Settings" }).click();
      await page.getByRole("combobox", { name: "When closed" }).click();
      await page.getByRole("option", { name: "Quits the app" }).getByRole("button").click();
      await expect(page.getByText("The queue waits")).toBeVisible();
      const closed = electronApp.waitForEvent("close");
      await electronApp.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0].close());
      await closed;
    } finally {
      await electronApp.close().catch(() => {});
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });
});
