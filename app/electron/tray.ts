import path from "node:path";
import { type BrowserWindow, Menu, Notification, Tray } from "electron";
import { type QueueRun, runMessage, trayLine, watchQueue } from "./background";
import type { SettingsStore } from "./store";
import type { QueueItem } from "./types";

/** An idle engine keeps the models on the graphics card; a game may want that room. */
const REST_AFTER_MS = 10_000;

export interface BackgroundOptions {
  window: BrowserWindow;
  settingsStore: SettingsStore;
  getItems: () => QueueItem[];
  stopEngine: () => Promise<void>;
  isQuitting: () => boolean;
  quit: () => void;
  send: (channel: string, payload?: unknown) => void;
}

export interface Background {
  show: () => void;
  queueChanged: (items: QueueItem[], pct?: number) => void;
}

/** Closing the window leaves the app in the tray, where the queue goes on. */
export function setupBackground(options: BackgroundOptions): Background {
  const { window: win, settingsStore, getItems, stopEngine, isQuitting, quit, send } = options;
  const icon = path.resolve(__dirname, "..", "build", "icon.ico");
  let tray: Tray | null = null;
  let line = "";
  let rest: ReturnType<typeof setTimeout> | null = null;

  const isIdle = () => getItems().every((i) => i.status !== "running" && i.status !== "downloading");
  function restSoon() {
    if (rest) clearTimeout(rest);
    rest = setTimeout(() => {
      if (tray && isIdle()) void stopEngine().catch(() => {});
    }, REST_AFTER_MS);
  }

  function show() {
    if (rest) clearTimeout(rest);
    tray?.destroy();
    tray = null;
    if (win.isDestroyed()) return;
    if (win.isMinimized()) win.restore();
    win.show();
    win.focus();
  }

  function describe(items: QueueItem[], pct?: number) {
    const next = trayLine(items, pct);
    if (!tray || next === line) return;
    line = next;
    tray.setToolTip(`BeatSaberMaker\n${line}`.slice(0, 127));
    tray.setContextMenu(
      Menu.buildFromTemplate([
        { label: line.replace(/&/g, "&&"), enabled: false },
        { type: "separator" },
        { label: "Open", click: show },
        { label: "Quit", click: quit },
      ]),
    );
  }

  function notify(title: string, body: string, onClick?: () => void) {
    if (!Notification.isSupported()) return;
    const note = new Notification({ title, body, icon, silent: true });
    note.on("click", () => {
      show();
      onClick?.();
    });
    note.show();
  }

  async function hide() {
    const { closeToTray, trayExplained } = await settingsStore.load();
    if (win.isDestroyed() || isQuitting()) return;
    if (closeToTray === false) {
      quit();
      return;
    }
    if (!tray) {
      tray = new Tray(icon);
      tray.on("click", show);
      line = "";
      describe(getItems());
    }
    win.hide();
    send("bsm:hidden");
    restSoon();
    if (!trayExplained) {
      notify("BeatSaberMaker is still running", "It is next to the clock. Maps in the queue are finished there.");
      await settingsStore.save({ trayExplained: true });
    }
  }

  win.on("close", (ev) => {
    if (isQuitting()) return;
    ev.preventDefault();
    hide().catch(quit);
  });

  const watch = watchQueue((run: QueueRun) => {
    if (!tray) return;
    const { title, body } = runMessage(run);
    const only = run.done.length === 1 ? run.done[0].entry?.id : undefined;
    notify(title, body, () => only && send("bsm:openMap", only));
    restSoon();
  });

  return {
    show,
    queueChanged: (items, pct) => {
      watch(items);
      describe(items, pct);
    },
  };
}
