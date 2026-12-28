import fs from "node:fs";
import path from "node:path";
import { app, BrowserWindow, Menu, nativeTheme, shell } from "electron";
import { MapServer } from "./arcViewer";
import { createDefaultResolveLaunch, EngineManager } from "./engineManager";
import { defaultManifestUrl, EnginePackInstaller, readEngineVersionInfo } from "./enginePack";
import { registerIpcHandlers } from "./ipc";
import { LibraryStore } from "./library";
import { createLogger } from "./logger";
import { QueueManager } from "./queue";
import { SettingsStore } from "./store";
import { type Background, setupBackground } from "./tray";
import { setupUpdater } from "./updater";

app.setName("BeatSaberMaker");
// Windows shows notifications only for an app it can name.
app.setAppUserModelId(app.isPackaged ? "com.beatsabermaker.app" : process.execPath);
// Dark title bar on Windows even when the system uses the light theme.
nativeTheme.themeSource = "dark";
if (process.env.BSM_USER_DATA_DIR) {
  app.setPath("userData", path.resolve(process.env.BSM_USER_DATA_DIR));
}
if (process.env.BSM_MUTE_AUDIO === "1") {
  app.commandLine.appendSwitch("mute-audio");
}

const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
}

let mainWindow: BrowserWindow | null = null;
let engineManager: EngineManager | null = null;
let queueManager: QueueManager | null = null;
let mapServer: MapServer | null = null;
let background: Background | null = null;
/** Somebody asked to quit; the window may close. */
let quitting = false;
/** The queue is on disk and the engine is gone: the process may end. */
let readyToQuit = false;

function sendToWindow(channel: string, payload: unknown): void {
  try {
    if (mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.webContents.send(channel, payload);
    }
  } catch {
    // Window may be closed or tearing down.
  }
}

function createWindow(): BrowserWindow {
  const iconPath = path.resolve(__dirname, "..", "build", "icon.ico");
  const win = new BrowserWindow({
    width: 1080,
    height: 740,
    minWidth: 880,
    minHeight: 640,
    backgroundColor: "#141318",
    // Shown on ready-to-show so the window never paints a blank (white) frame first.
    show: false,
    title: "BeatSaberMaker",
    icon: fs.existsSync(iconPath) ? iconPath : undefined,
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  // The window shows the app and nothing else, also when a file is dropped beside the drop area.
  win.webContents.on("will-navigate", (ev) => {
    if (ev.url !== win.webContents.getURL()) ev.preventDefault();
  });
  win.webContents.setWindowOpenHandler(() => ({ action: "deny" }));

  Menu.setApplicationMenu(null);
  // A right click in a text field: a link is mostly pasted, not typed.
  win.webContents.on("context-menu", (_ev, { isEditable, editFlags }) => {
    if (!isEditable) return;
    Menu.buildFromTemplate([
      { role: "cut", enabled: editFlags.canCut },
      { role: "copy", enabled: editFlags.canCopy },
      { role: "paste", enabled: editFlags.canPaste },
      { type: "separator" },
      { role: "selectAll", enabled: editFlags.canSelectAll },
    ]).popup({ window: win });
  });

  const reveal = () => {
    clearTimeout(fallback);
    if (!win.isDestroyed() && !win.isVisible()) win.show();
  };
  const fallback = setTimeout(reveal, 3000); // If the first paint never comes.
  win.once("ready-to-show", reveal);

  const devUrl = process.env.VITE_DEV_SERVER_URL;
  if (devUrl) {
    win.loadURL(devUrl).catch(() => {});
  } else {
    win.loadFile(path.resolve(__dirname, "..", "dist", "index.html")).catch(() => {});
  }

  win.on("closed", () => {
    if (mainWindow === win) {
      mainWindow = null;
    }
  });

  return win;
}

async function shutDown(): Promise<void> {
  quitting = true;
  try {
    await queueManager?.shutdown();
  } catch {
    // Best-effort queue flush on quit.
  }
  // Closed before the engine stops; awaited after, as a zip may still be in the making.
  const mapServerClosed = mapServer?.close();
  try {
    await engineManager?.stop();
  } catch {
    // Best-effort engine stop on quit.
  }
  await mapServerClosed;
  readyToQuit = true;
}

if (gotLock) {
  app.on("second-instance", () => {
    background?.show();
  });

  app.whenReady().then(async () => {
    const userDataDir = app.getPath("userData");
    const logsDir = path.join(userDataDir, "logs");
    const mediaDir = path.join(userDataDir, "media");
    const logger = createLogger(logsDir);
    const settingsStore = new SettingsStore(
      path.join(userDataDir, "settings.json"),
      app.getPath("downloads"),
    );
    const libraryStore = new LibraryStore(path.join(userDataDir, "library.json"), mediaDir);

    engineManager = new EngineManager({
      resolveLaunch: createDefaultResolveLaunch(userDataDir, logsDir),
      onProgress: (ev) => {
        queueManager?.handleProgress(ev);
      },
      onStderr: (line) => {
        logger.engineStderr(line);
      },
    });

    const engineInfo = readEngineVersionInfo(app.getAppPath());
    const expectedEngineVersion = engineInfo.engineVersion;
    const enginePack = new EnginePackInstaller({
      engineDir: path.join(userDataDir, "engine"),
      downloadDir: path.join(userDataDir, "engine-downloads"),
      expectedVersion: expectedEngineVersion,
      manifestUrl: defaultManifestUrl(app.getVersion(), engineInfo.releaseTag),
    });

    queueManager = new QueueManager({
      filePath: path.join(userDataDir, "queue.json"),
      tmpDownloadsRoot: path.join(userDataDir, "tmp-downloads"),
      engine: engineManager,
      settingsStore,
      libraryStore,
      trashItem: (folderPath) => shell.trashItem(folderPath),
      logger,
      onChange: (items) => {
        sendToWindow("bsm:queueChanged", items);
        background?.queueChanged(items);
      },
      onProgress: (ev) => {
        sendToWindow("bsm:queueProgress", ev);
        if (queueManager) background?.queueChanged(queueManager.getItems(), ev.pct);
      },
      onLibraryChanged: (entries) => {
        sendToWindow("bsm:libraryChanged", entries);
      },
    });

    const engine = engineManager;
    mapServer = new MapServer({
      exportZip: (folder, outZip) => engine.request("export_zip", { folder, out_zip: outZip }),
      openExternal: (url) => shell.openExternal(url),
    });

    const updater = setupUpdater(() => mainWindow, logger);

    registerIpcHandlers({
      appVersion: app.getVersion(),
      appPath: app.getAppPath(),
      userDataDir,
      mediaDir,
      engine: engineManager,
      enginePack,
      expectedEngineVersion,
      settingsStore,
      libraryStore,
      queueManager,
      mapServer,
      logger,
      getWindow: () => mainWindow,
      checkForUpdates: updater.checkForUpdates,
      resendUpdateStatus: updater.resendStatus,
      // The installer ends the app within seconds, so everything is put away before it starts.
      installUpdate: async () => {
        if (quitting) return;
        await shutDown().catch(() => {});
        readyToQuit = true;
        updater.installUpdate();
        // Still here: the installer did not start.
        setTimeout(() => {
          app.relaunch();
          app.quit();
        }, 8000);
      },
    });

    try {
      await queueManager.init({
        canAutoStart: async () => false,
      });
    } catch (err) {
      logger.error(`Queue initialization failed: ${err instanceof Error ? err.stack || err.message : String(err)}`);
    }

    mainWindow = createWindow();
    const queue = queueManager;
    background = setupBackground({
      window: mainWindow,
      settingsStore,
      getItems: () => queue.getItems(),
      stopEngine: () => engine.stop(),
      isQuitting: () => quitting,
      quit: () => app.quit(),
      send: sendToWindow,
    });
    // Windows is shutting down: nothing may hold it up.
    mainWindow.on("session-end", () => {
      quitting = true;
      readyToQuit = true;
    });
  });

  app.on("before-quit", (ev) => {
    if (readyToQuit || (!queueManager && !engineManager)) {
      return;
    }
    // The window can be closed by now; the process stays until the work is put away.
    ev.preventDefault();
    if (quitting) return;
    shutDown().finally(() => {
      readyToQuit = true;
      app.quit();
    });
  });

  app.on("window-all-closed", () => {
    app.quit();
  });
}
