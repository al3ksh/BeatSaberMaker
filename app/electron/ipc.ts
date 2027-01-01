import fs from "node:fs";
import fsp from "node:fs/promises";
import path from "node:path";
import { BrowserWindow, dialog, ipcMain, shell } from "electron";
import { isServableMap, type MapServer } from "./arcViewer";
import { EngineError, EngineManager } from "./engineManager";
import type { EnginePackInstaller } from "./enginePack";
import { bsManagerInstancesDir, findGames, inspectGame } from "./game";
import type { LibraryStore } from "./library";
import type { AppLogger } from "./logger";
import { readMapDensity } from "./mapDensity";
import { readMapFolderForViewer } from "./mapReader";
import type { QueueManager } from "./queue";
import { isSpotifyLink, searchSpotify } from "./spotify";
import type { SettingsStore } from "./store";
import type {
  EngineInfo,
  Games,
  LibraryEntry,
  QueueEnqueueRequest,
  QueueItem,
  Settings,
  StartupState,
  YouTubeItem,
} from "./types";

export async function validateCustomLevelsFolder(
  pickedPath: string,
): Promise<{ valid: boolean; resolvedPath: string | null }> {
  if (!pickedPath || !pickedPath.trim()) {
    return { valid: false, resolvedPath: null };
  }
  const resolved = path.resolve(pickedPath.trim());
  try {
    const stat = await fsp.stat(resolved);
    if (!stat.isDirectory()) {
      return { valid: false, resolvedPath: null };
    }
  } catch {
    return { valid: false, resolvedPath: null };
  }

  const base = path.basename(resolved).toLowerCase();
  if (base === "customlevels") {
    return { valid: true, resolvedPath: resolved };
  }

  if (base === "beat saber_data") {
    const cl = path.join(resolved, "CustomLevels");
    await fsp.mkdir(cl, { recursive: true });
    return { valid: true, resolvedPath: cl };
  }

  const bsData = path.join(resolved, "Beat Saber_Data");
  try {
    const dataStat = await fsp.stat(bsData);
    if (dataStat.isDirectory()) {
      const cl = path.join(bsData, "CustomLevels");
      await fsp.mkdir(cl, { recursive: true });
      return { valid: true, resolvedPath: cl };
    }
  } catch {
    // Not a Beat Saber root directory.
  }

  return { valid: false, resolvedPath: null };
}

function wrapIpcError(err: unknown, logger: AppLogger): never {
  if (err instanceof EngineError) {
    throw new Error(`BSM_CODE:${err.code}`);
  }
  logger.error(err instanceof Error ? err.stack || err.message : String(err));
  throw new Error("BSM_CODE:internal");
}

function mimeForImageExt(ext: string): string | null {
  switch (ext.toLowerCase()) {
    case ".jpg":
    case ".jpeg":
      return "image/jpeg";
    case ".png":
      return "image/png";
    case ".webp":
      return "image/webp";
    default:
      return null;
  }
}

export interface IpcDeps {
  appVersion: string;
  appPath: string;
  userDataDir: string;
  mediaDir: string;
  engine: EngineManager;
  enginePack: EnginePackInstaller;
  expectedEngineVersion: string;
  settingsStore: SettingsStore;
  libraryStore: LibraryStore;
  queueManager: QueueManager;
  mapServer: MapServer;
  logger: AppLogger;
  getWindow: () => BrowserWindow | null;
  checkForUpdates?: () => Promise<void>;
  installUpdate?: () => void | Promise<void>;
  resendUpdateStatus?: () => void;
}

export function registerIpcHandlers(deps: IpcDeps): void {
  const {
    appVersion,
    mediaDir,
    engine,
    enginePack,
    expectedEngineVersion,
    settingsStore,
    libraryStore,
    queueManager,
    mapServer,
    logger,
    getWindow,
  } = deps;

  let cachedInfo: EngineInfo | null = null;

  const isKnownMap = async (folder: string): Promise<boolean> => {
    const { customLevels } = await settingsStore.load();
    const known = (await libraryStore.list()).map((entry) => entry.folder);
    return isServableMap(folder, customLevels, known);
  };

  const isQueueActive = (): boolean =>
    queueManager
      .getItems()
      .some((item) => item.status === "downloading" || item.status === "running");

  const fetchAndCacheInfo = async (device: Settings["device"]): Promise<EngineInfo> => {
    const fetched = await engine.request<EngineInfo>("info", { device });
    cachedInfo = fetched;
    return fetched;
  };

  /** Asks the engine about this PC; a Beat Saber folder it finds is kept if there is none yet. */
  const fetchInfoAndFolder = async (settings: Settings): Promise<Settings> => {
    try {
      const { detected_custom_levels: found } = await fetchAndCacheInfo(settings.device);
      if (!settings.customLevels && found) {
        await settingsStore.save({ customLevels: found });
        return { ...settings, customLevels: found };
      }
    } catch (err) {
      logger.warn(`Engine info failed: ${err instanceof Error ? err.message : String(err)}`);
    }
    return settings;
  };

  // Maps can be added before the engine and the game's folder are there: the queue waits for both.
  let queueHeld = false;
  const startQueueWhenReady = async (needsEnginePack: boolean, settings: Settings): Promise<void> => {
    if (needsEnginePack || !settings.customLevels) {
      if (!queueHeld) {
        queueHeld = true;
        await queueManager.pause();
      }
      return;
    }
    if (queueHeld) {
      queueHeld = false;
      queueManager.resume();
    }
    queueManager.kick();
  };

  ipcMain.handle("bsm:getStartupState", async (): Promise<StartupState> => {
    deps.resendUpdateStatus?.();
    let settings = await settingsStore.load();
    const needsEnginePack = await enginePack.needsInstall();
    let info: EngineInfo | null = null;
    if (!needsEnginePack) {
      if (!isQueueActive()) {
        cachedInfo = null;
        settings = await fetchInfoAndFolder(settings);
      }
      info = cachedInfo;
    }
    await startQueueWhenReady(needsEnginePack, settings);
    return {
      needsEnginePack,
      engineVersion: expectedEngineVersion,
      appVersion,
      settings,
      info,
    };
  });

  const installEnginePack = async (): Promise<void> => {
    cachedInfo = null;
    await queueManager.pause();
    let settings: Settings | null = null;
    try {
      await engine.stop();
      await enginePack.install((progress) => {
        getWindow()?.webContents.send("bsm:enginePackProgress", progress);
      });
      settings = await fetchInfoAndFolder(
        await settingsStore.save({ engineVersionInstalled: expectedEngineVersion }),
      );
    } finally {
      queueManager.resume();
      if (settings) await startQueueWhenReady(false, settings);
    }
  };

  let installing: Promise<void> | null = null;
  ipcMain.handle("bsm:installEnginePack", (): Promise<void> => {
    installing ??= installEnginePack().finally(() => {
      installing = null;
    });
    return installing;
  });

  ipcMain.handle("bsm:getInfo", async (): Promise<EngineInfo> => {
    try {
      if (cachedInfo && isQueueActive()) {
        return cachedInfo;
      }
      const settings = await settingsStore.load();
      return await fetchAndCacheInfo(settings.device);
    } catch (err) {
      wrapIpcError(err, logger);
    }
  });

  ipcMain.handle("bsm:getSettings", async () => settingsStore.load());

  ipcMain.handle("bsm:saveSettings", async (_ev, partial) => {
    const prev = await settingsStore.load();
    const next = await settingsStore.save(partial);
    if (next.device !== prev.device && cachedInfo) {
      cachedInfo = {
        ...cachedInfo,
        active_device:
          next.device === "cpu" ? "cpu" : cachedInfo.cuda_available ? "cuda" : "cpu",
      };
    }
    if (next.customLevels) {
      await startQueueWhenReady(await enginePack.needsInstall(), next);
    }
    return next;
  });

  // Only reads: the engine is not started and no folder is made.
  ipcMain.handle("bsm:getGames", async (): Promise<Games> => {
    const { customLevels } = await settingsStore.load();
    const candidates = [customLevels, cachedInfo?.detected_custom_levels ?? ""].filter(Boolean);
    const games = await findGames(candidates, await bsManagerInstancesDir());
    const current =
      games.find((game) => game.customLevels === customLevels) ??
      (await inspectGame(customLevels));
    return { current, games };
  });

  ipcMain.handle("bsm:validateCustomLevels", async (_ev, folder: string) =>
    validateCustomLevelsFolder(folder),
  );

  ipcMain.handle("bsm:pickFolder", async (_ev, title?: string): Promise<string | null> => {
    const win = getWindow();
    const opts = {
      title: title || "Select folder",
      properties: ["openDirectory" as const],
    };
    const res = win ? await dialog.showOpenDialog(win, opts) : await dialog.showOpenDialog(opts);
    if (res.canceled || res.filePaths.length === 0) {
      return null;
    }
    return res.filePaths[0];
  });

  ipcMain.handle("bsm:pickAudioFile", async (): Promise<string | null> => {
    const win = getWindow();
    const opts = {
      title: "Select audio file",
      properties: ["openFile" as const],
      filters: [
        {
          name: "Audio",
          extensions: ["mp3", "wav", "ogg", "egg", "flac", "m4a", "aac", "opus", "webm"],
        },
      ],
    };
    const res = win ? await dialog.showOpenDialog(win, opts) : await dialog.showOpenDialog(opts);
    if (res.canceled || res.filePaths.length === 0) {
      return null;
    }
    return res.filePaths[0];
  });

  ipcMain.handle(
    "bsm:pickCoverImage",
    async (): Promise<{ path: string; dataUrl: string } | null> => {
      const win = getWindow();
      const opts = {
        title: "Select cover image",
        properties: ["openFile" as const],
        filters: [
          {
            name: "Images",
            extensions: ["jpg", "jpeg", "png", "webp"],
          },
        ],
      };
      const res = win ? await dialog.showOpenDialog(win, opts) : await dialog.showOpenDialog(opts);
      if (res.canceled || res.filePaths.length === 0) {
        return null;
      }
      const chosen = res.filePaths[0];
      const mime = mimeForImageExt(path.extname(chosen));
      if (!mime) return null;
      try {
        const buf = await fsp.readFile(chosen);
        return {
          path: chosen,
          dataUrl: `data:${mime};base64,${buf.toString("base64")}`,
        };
      } catch {
        return null;
      }
    },
  );

  ipcMain.handle("bsm:openPath", async (_ev, targetPath: string): Promise<void> => {
    if (!(await isKnownMap(targetPath))) {
      logger.warn("openPath refused a folder outside CustomLevels and the library");
      return;
    }
    await shell.openPath(path.resolve(targetPath));
  });

  ipcMain.handle("bsm:openExternalUrl", async (_ev, rawUrl: string): Promise<void> => {
    if (!rawUrl) return;
    try {
      const parsed = new URL(rawUrl);
      if (parsed.protocol === "https:") {
        await shell.openExternal(parsed.toString());
      }
    } catch {
      // Ignore malformed URLs.
    }
  });

  ipcMain.handle("bsm:openLogs", async (): Promise<void> => {
    const logsDir = logger.getLogsDir();
    await fsp.mkdir(logsDir, { recursive: true });
    await shell.openPath(logsDir);
  });

  ipcMain.handle("bsm:readCoverDataUrl", async (_ev, filePath: string): Promise<string | null> => {
    if (!filePath) return null;
    const resolvedFile = path.resolve(filePath);
    const resolvedMedia = path.resolve(mediaDir);
    const normFile = process.platform === "win32" ? resolvedFile.toLowerCase() : resolvedFile;
    const normMedia = process.platform === "win32" ? resolvedMedia.toLowerCase() : resolvedMedia;
    if (!normFile.startsWith(normMedia + path.sep)) {
      return null;
    }
    const mime = mimeForImageExt(path.extname(resolvedFile));
    if (!mime) return null;
    try {
      const buf = await fsp.readFile(resolvedFile);
      return `data:${mime};base64,${buf.toString("base64")}`;
    } catch {
      return null;
    }
  });

  ipcMain.handle("bsm:searchYouTube", async (_ev, query: string): Promise<YouTubeItem[]> => {
    try {
      const search = async (text: string) =>
        (await engine.request<{ items: YouTubeItem[] }>("search", { query: text })).items;
      return await (isSpotifyLink(query) ? searchSpotify(query, search) : search(query));
    } catch (err) {
      wrapIpcError(err, logger);
    }
  });

  ipcMain.handle("bsm:resolveYouTube", async (_ev, url: string): Promise<YouTubeItem> => {
    try {
      return await engine.request<YouTubeItem>("resolve", { url });
    } catch (err) {
      wrapIpcError(err, logger);
    }
  });

  ipcMain.handle("bsm:getQueue", async (): Promise<QueueItem[]> => queueManager.getItems());

  ipcMain.handle(
    "bsm:enqueueGeneration",
    async (_ev, req: QueueEnqueueRequest): Promise<QueueItem> => {
      try {
        return await queueManager.enqueue(req);
      } catch (err) {
        wrapIpcError(err, logger);
      }
    },
  );

  ipcMain.handle("bsm:cancelQueueItem", async (_ev, id: string): Promise<QueueItem[]> => {
    try {
      return await queueManager.cancel(id);
    } catch (err) {
      wrapIpcError(err, logger);
    }
  });

  ipcMain.handle("bsm:retryQueueItem", async (_ev, id: string): Promise<QueueItem[]> => {
    try {
      return await queueManager.retry(id);
    } catch (err) {
      wrapIpcError(err, logger);
    }
  });

  ipcMain.handle(
    "bsm:moveQueueItem",
    async (_ev, id: string, direction: "up" | "down"): Promise<QueueItem[]> => {
      try {
        return await queueManager.move(id, direction);
      } catch (err) {
        wrapIpcError(err, logger);
      }
    },
  );

  ipcMain.handle("bsm:clearFinishedQueue", async (): Promise<QueueItem[]> => {
    try {
      return await queueManager.clearFinished();
    } catch (err) {
      wrapIpcError(err, logger);
    }
  });

  ipcMain.handle("bsm:listLibrary", async (): Promise<LibraryEntry[]> => libraryStore.list());

  ipcMain.handle("bsm:deleteLibraryEntry", async (_ev, id: string): Promise<LibraryEntry[]> => {
    const isActiveRegen = queueManager
      .getItems()
      .some(
        (item) =>
          (item.status === "downloading" || item.status === "running") &&
          item.request.regenerateId === id,
      );
    if (isActiveRegen) {
      logger.warn(`Refusing to delete library entry ${id} while its regeneration is active`);
      return libraryStore.list();
    }
    const settings = await settingsStore.load();
    return libraryStore.deleteEntry(id, settings.customLevels, (folderPath) =>
      shell.trashItem(folderPath),
    );
  });

  ipcMain.handle(
    "bsm:exportMapZip",
    async (_ev, folder: string, suggestedName?: string): Promise<string> => {
      const settings = await settingsStore.load();
      const baseName = suggestedName || path.basename(folder) || "map";
      const safeName = baseName.replace(/[<>:"/\\|?*]/g, " ").trim() || "map";
      let outZip = process.env.BSM_TEST_EXPORT_PATH || "";

      if (!outZip) {
        const win = getWindow();
        const opts = {
          title: "Export map as ZIP",
          defaultPath: path.join(settings.exportDir, `${safeName}.zip`),
          filters: [{ name: "ZIP", extensions: ["zip"] }],
        };
        const res = win ? await dialog.showSaveDialog(win, opts) : await dialog.showSaveDialog(opts);
        if (res.canceled || !res.filePath) {
          throw new Error("BSM_CODE:cancelled");
        }
        outZip = res.filePath;
      }

      try {
        const out = await engine.request<{ out_zip: string }>("export_zip", {
          folder,
          out_zip: outZip,
        });
        return out.out_zip;
      } catch (err) {
        wrapIpcError(err, logger);
      }
    },
  );

  ipcMain.handle("bsm:checkForUpdates", async (): Promise<void> => {
    if (deps.checkForUpdates) {
      await deps.checkForUpdates();
    }
  });

  ipcMain.handle("bsm:installUpdate", async (): Promise<void> => {
    if (deps.installUpdate) {
      await deps.installUpdate();
    }
  });

  ipcMain.handle("bsm:readMapForViewer", async (_ev, folder: string) => {
    try {
      return await readMapFolderForViewer(folder);
    } catch (err) {
      logger.warn(`readMapForViewer failed: ${err instanceof Error ? err.message : String(err)}`);
      throw new Error("BSM_CODE:not_found");
    }
  });

  ipcMain.handle("bsm:readMapDensity", async (_ev, folder: string) => {
    try {
      return await readMapDensity(folder);
    } catch (err) {
      logger.warn(`readMapDensity failed: ${err instanceof Error ? err.message : String(err)}`);
      throw new Error("BSM_CODE:not_found");
    }
  });

  ipcMain.handle("bsm:openInArcViewer", async (_ev, folder: string): Promise<void> => {
    if (!(await isKnownMap(folder))) {
      logger.warn("openInArcViewer refused a folder outside CustomLevels and the library");
      throw new Error("BSM_CODE:not_found");
    }
    try {
      await mapServer.open(path.resolve(folder));
    } catch (err) {
      wrapIpcError(err, logger);
    }
  });
}
