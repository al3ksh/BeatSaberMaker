import {
  ArrowDown,
  ArrowUp,
  Check,
  Cpu,
  Download,
  ExternalLink,
  FolderOpen,
  LayoutGrid,
  Play,
  RefreshCw,
  RotateCcw,
  Trash2,
  X,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import type React from "react";
import { EN, extractErrorCode, formatErrorEn } from "./i18n/en";
import { Shell } from "./components/Backdrop";
import { ConfirmDelete } from "./components/ConfirmDelete";
import { LibraryView } from "./components/LibraryView";
import { MapView } from "./components/MapView";
import { Menu, type MenuState, menuAt } from "./components/Menu";
import { QueuePanel } from "./components/QueuePanel";
import { QueueStatusBar } from "./components/QueueStatusBar";
import { SettingsButton } from "./components/SettingsButton";
import { SettingsView } from "./components/SettingsView";
import { SetupStrip, useSetup } from "./components/Setup";
import { Splash } from "./components/Splash";
import { Toast } from "./components/Toast";
import { type Tab, TopBar } from "./components/TopBar";
import { Thumb } from "./components/layout";
import { Wizard } from "./components/wizard/Wizard";
import { useGames } from "./hooks/useGames";
import { useQueue } from "./hooks/useQueue";
import { MapViewer } from "./viewer/components/MapViewer";
import { leaveWall } from "./lib/leaveWall";
import { finalizeConfig } from "./lib/mapConfig";
import { pauseFrames } from "./lib/motion";
import { mergeUpdateStatus } from "./lib/updateStatus";
import type {
  EngineInfo,
  LibraryEntry,
  QueueItem,
  Settings,
  StartupState,
  UpdateStatus,
  YouTubeItem,
} from "./types";

const GITHUB_REPO_URL = "https://github.com/al3ksh/BeatSaberMaker";
const NOTICE_TIMEOUT_MS = 5000;

interface Notice {
  text: string;
  detail?: string;
  cover?: React.ReactNode;
  action?: string;
  onAction?: () => void;
  /** An error: it stays until it is closed. */
  alert?: boolean;
}

export function App() {
  const [startup, setStartup] = useState<StartupState | null>(null);
  const [settings, setSettings] = useState<Settings | null>(null);
  const [info, setInfo] = useState<EngineInfo | null>(null);
  const [tab, setTab] = useState<Tab>("create");
  const [regenerateTarget, setRegenerateTarget] = useState<LibraryEntry | null>(null);
  const [updateStatus, setUpdateStatus] = useState<UpdateStatus>({ state: "idle" });
  const [libraryEntries, setLibraryEntries] = useState<LibraryEntry[]>([]);
  const [libraryCovers, setLibraryCovers] = useState<Record<string, string>>({});
  const [libraryLoaded, setLibraryLoaded] = useState(false);
  const [previewFolder, setPreviewFolder] = useState<string | null>(null);
  /** The map open in My Maps; without one it shows them all. */
  const [openId, setOpenId] = useState<string | null>(null);
  const [fresh, setFresh] = useState<ReadonlySet<string>>(new Set());
  const [notice, setNotice] = useState<Notice | null>(null);
  const [menu, setMenu] = useState<MenuState | null>(null);
  const closeMenu = useCallback(() => setMenu(null), []);
  /** The map somebody wants to delete, until they say yes or no. */
  const [doomed, setDoomed] = useState<LibraryEntry | null>(null);

  const loadedCoverPathsRef = useRef<Map<string, string>>(new Map());
  const noticeTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const mountedRef = useRef(true);

  const queue = useQueue();
  const games = useGames(settings?.customLevels);
  const activeQueueCount = (queue.activeItem ? 1 : 0) + queue.waitingCount;

  async function loadStartup() {
    const state = await window.bsm?.getStartupState();
    if (!state || !mountedRef.current) return;
    setStartup(state);
    setSettings(state.settings);
    setInfo(state.info);
  }

  const setup = useSetup({
    needsEngine: Boolean(startup?.needsEnginePack),
    settings,
    onInstalled: loadStartup,
    onFolder: setSettings,
  });

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (noticeTimerRef.current) clearTimeout(noticeTimerRef.current);
    };
  }, []);

  useEffect(() => {
    let active = true;
    let receivedLibraryUpdate = false;
    let coverSyncSeq = 0;

    // Covers come one by one, so the first ones do not wait for the last.
    async function syncMissingCovers(list: LibraryEntry[]) {
      const seq = ++coverSyncSeq;
      const paths = new Map(list.map((e) => [e.id, e.coverCachePath]));
      const loaded = loadedCoverPathsRef.current;
      for (const id of [...loaded.keys()]) {
        if (!paths.get(id)) loaded.delete(id);
      }
      setLibraryCovers((prev) =>
        Object.fromEntries(Object.entries(prev).filter(([id]) => paths.get(id))),
      );
      for (const { id, coverCachePath } of list) {
        if (!coverCachePath || loaded.get(id) === coverCachePath) continue;
        try {
          const url = await window.bsm?.readCoverDataUrl?.(coverCachePath);
          if (!active || seq !== coverSyncSeq) return;
          if (!url) continue;
          loaded.set(id, coverCachePath);
          setLibraryCovers((prev) => ({ ...prev, [id]: url }));
        } catch {
          // Ignore unreadable cover files.
        }
      }
    }

    void loadStartup();

    window.bsm
      ?.listLibrary?.()
      .then((list) => {
        if (!active || receivedLibraryUpdate) return;
        setLibraryEntries(list);
        void syncMissingCovers(list);
      })
      .catch(() => {})
      .finally(() => active && setLibraryLoaded(true));

    const unsubLibrary = window.bsm?.onLibraryChanged?.((list) => {
      if (!active) return;
      receivedLibraryUpdate = true;
      setLibraryEntries(list);
      setLibraryLoaded(true);
      void syncMissingCovers(list);
    });

    const unsubUpdate = window.bsm?.onUpdateStatus?.((st) => {
      setUpdateStatus((prev) => mergeUpdateStatus(prev, st));
    });

    return () => {
      active = false;
      unsubLibrary?.();
      unsubUpdate?.();
    };
  }, []);

  function dismissNotice() {
    if (noticeTimerRef.current) clearTimeout(noticeTimerRef.current);
    noticeTimerRef.current = null;
    setNotice(null);
  }

  function show(next: Notice) {
    dismissNotice();
    setNotice(next);
    if (!next.alert) noticeTimerRef.current = setTimeout(() => setNotice(null), NOTICE_TIMEOUT_MS);
  }

  function openMap(id: string) {
    dismissNotice();
    setFresh((prev) => new Set([...prev].filter((other) => other !== id)));
    setOpenId(id);
    setTab("library");
  }

  useEffect(() => {
    // Nobody sees the preview in the tray, but its music would go on.
    const unsubHidden = window.bsm?.onHidden?.(() => setPreviewFolder(null));
    const unsubOpen = window.bsm?.onOpenMap?.((id) => {
      setPreviewFolder(null);
      openMap(id);
    });
    return () => {
      unsubHidden?.();
      unsubOpen?.();
    };
  }, []);

  // A map that has just been finished is new in My Maps, and says so unless the queue is open.
  const statuses = useRef(new Map<string, QueueItem["status"]>());
  useEffect(() => {
    for (const item of queue.items) {
      const before = statuses.current.get(item.id);
      const entry = item.entry;
      if (!before || before === item.status || item.status !== "done" || !entry) continue;
      setFresh((prev) => new Set(prev).add(entry.id));
      if (tab === "queue" || previewFolder) continue;
      show({
        text: entry.title,
        detail: EN.queue.readyNotice,
        cover: <Thumb src={item.thumbnailUrl} />,
        action: EN.queue.open,
        onAction: () => openMap(entry.id),
      });
    }
    statuses.current = new Map(queue.items.map((item) => [item.id, item.status]));
  }, [queue.items]);

  // The preview covers the window: nothing behind it has to be drawn.
  useEffect(() => {
    pauseFrames(Boolean(previewFolder));
    return () => pauseFrames(false);
  }, [previewFolder]);

  const opened = tab === "library" ? libraryEntries.find((e) => e.id === openId) : undefined;
  useEffect(() => {
    if (!opened || previewFolder || menu || doomed) return;
    const back = (e: KeyboardEvent) => e.key === "Escape" && setOpenId(null);
    window.addEventListener("keydown", back);
    return () => window.removeEventListener("keydown", back);
  }, [opened, previewFolder, menu, doomed]);

  async function handleImmediateRegenerate(entry: LibraryEntry) {
    try {
      await queue.actions.enqueue({
        sourceType: "cached",
        sourcePathOrUrl: entry.audioCachePath,
        title: entry.title,
        artist: entry.artist || "Unknown",
        coverPath: entry.coverCachePath,
        thumbnailUrl: libraryCovers[entry.id] ?? null,
        config: finalizeConfig(entry.config),
        regenerateId: entry.id,
      });
      if (mountedRef.current) {
        show({
          text: EN.queue.addedNotice(entry.title),
          action: EN.queue.viewQueue,
          onAction: () => goTo("queue"),
        });
      }
    } catch (err) {
      if (mountedRef.current) {
        show({ text: formatErrorEn(extractErrorCode(err)), alert: true });
      }
    }
  }

  function goTo(next: Tab) {
    dismissNotice();
    if (next !== "library") leaveWall();
    setOpenId(null);
    setTab(next);
  }

  async function deleteMap(entry: LibraryEntry) {
    setDoomed(null);
    try {
      const left = await window.bsm.deleteLibraryEntry(entry.id);
      setLibraryEntries(left);
      // The app keeps a map that is being made again.
      if (left.some((e) => e.id === entry.id)) throw new Error("kept");
      setOpenId((id) => (id === entry.id ? null : id));
    } catch {
      show({ text: EN.library.deleteFailed, alert: true });
    }
  }

  function askToDelete(entry: LibraryEntry, immediate?: boolean) {
    if (immediate) void deleteMap(entry);
    else setDoomed(entry);
  }

  async function exportZip(folder: string, title: string) {
    try {
      await window.bsm.exportMapZip(folder, title);
      show({ text: EN.library.exportedSuccess });
    } catch (err) {
      const code = extractErrorCode(err);
      if (code !== "cancelled") show({ text: formatErrorEn(code), alert: true });
    }
  }

  async function openInArcViewer(folder: string) {
    try {
      await window.bsm.openInArcViewer(folder);
      show({ text: EN.library.openInArcViewer, detail: EN.library.arcViewerOpened });
    } catch {
      show({ text: EN.library.arcViewerFailed, alert: true });
    }
  }

  /** What a right click on a map offers; the same map can be on every page. */
  function mapMenu(e: React.MouseEvent, entry: LibraryEntry) {
    const L = EN.library;
    const { folder, title } = entry;
    setMenu(
      menuAt(e, [
        ...(opened?.id === entry.id
          ? []
          : [{ label: L.openMap, icon: <LayoutGrid />, onSelect: () => openMap(entry.id) }]),
        { label: L.preview, icon: <Play />, onSelect: () => setPreviewFolder(folder) },
        { label: L.regenerate, icon: <RefreshCw />, onSelect: () => regenerate(entry) },
        null,
        { label: L.openInArcViewer, icon: <ExternalLink />, onSelect: () => void openInArcViewer(folder) },
        { label: L.exportZip, icon: <Download />, onSelect: () => void exportZip(folder, title) },
        { label: L.openFolder, icon: <FolderOpen />, onSelect: () => void window.bsm.openPath(folder) },
        null,
        { label: L.delete, icon: <Trash2 />, danger: true, onSelect: () => setDoomed(entry) },
      ]),
    );
  }

  function queueMenu(e: React.MouseEvent, item: QueueItem) {
    const Q = EN.queue;
    const { cancel, retry, move } = queue.actions;
    if (item.status === "done") {
      const entry = libraryEntries.find((other) => other.id === item.entry?.id);
      if (entry) mapMenu(e, entry);
      return;
    }
    if (item.status === "waiting") {
      const waiting = queue.items.filter((other) => other.status === "waiting");
      const place = waiting.findIndex((other) => other.id === item.id);
      setMenu(
        menuAt(e, [
          { label: Q.moveUp, icon: <ArrowUp />, disabled: place === 0, onSelect: () => void move(item.id, "up") },
          {
            label: Q.moveDown,
            icon: <ArrowDown />,
            disabled: place === waiting.length - 1,
            onSelect: () => void move(item.id, "down"),
          },
          null,
          { label: Q.remove, icon: <X />, danger: true, onSelect: () => void cancel(item.id) },
        ]),
      );
      return;
    }
    const over = item.status === "failed" || item.status === "cancelled";
    setMenu(
      menuAt(e, [
        over
          ? { label: Q.retry, icon: <RotateCcw />, onSelect: () => void retry(item.id) }
          : {
              label: EN.common.cancel,
              icon: <X />,
              danger: true,
              disabled: Boolean(item.cancelling),
              onSelect: () => void cancel(item.id),
            },
      ]),
    );
  }

  function songMenu(e: React.MouseEvent, item: YouTubeItem, pick: () => void) {
    const S = EN.wizard.song;
    setMenu(
      menuAt(e, [
        { label: S.pick, icon: <Check />, onSelect: pick },
        {
          label: S.openOnYouTube,
          icon: <ExternalLink />,
          onSelect: () => void window.bsm.openExternalUrl(item.url),
        },
      ]),
    );
  }

  function regenerate(entry: LibraryEntry, immediate?: boolean) {
    if (immediate) {
      void handleImmediateRegenerate(entry);
    } else {
      leaveWall();
      setRegenerateTarget(entry);
      setTab("create");
    }
  }

  if (!startup || !settings) {
    return (
      <>
        <Splash key="splash" />
      </>
    );
  }

  return (
    <>
      <Splash key="splash" ready />
      <Shell>
        <TopBar
          tab={tab}
          bpm={(opened ?? libraryEntries[0])?.bpm}
          queued={activeQueueCount}
          failed={queue.failedCount > 0}
          onTab={goTo}
          logoTitle={GITHUB_REPO_URL}
          onLogo={() => window.bsm?.openExternalUrl?.(GITHUB_REPO_URL)}
        >
          {info && !info.cuda_available && (
            <span className="cpu" title={EN.settings.cpuBanner}>
              <Cpu />
              {EN.settings.cpuBadge}
            </span>
          )}
          {updateStatus.state === "downloaded" && (
            <button
              type="button"
              className="btn small"
              title={EN.updateBanner.ready}
              onClick={() => window.bsm.installUpdate()}
            >
              {EN.updateBanner.action}
            </button>
          )}
          <SettingsButton
            updateState={updateStatus.state}
            current={tab === "settings"}
            onClick={() => goTo("settings")}
          />
        </TopBar>

        <Wizard
          hidden={tab !== "create"}
          setup={setup}
          regenerateTarget={regenerateTarget}
          regenerateCover={regenerateTarget ? libraryCovers[regenerateTarget.id] : null}
          environments={info?.environments}
          palettes={info?.palettes}
          games={games}
          onUseGame={(customLevels) => void window.bsm.saveSettings({ customLevels }).then(setSettings)}
          library={libraryLoaded ? libraryEntries : undefined}
          covers={libraryCovers}
          queued={activeQueueCount}
          onOpenMap={(entry) => openMap(entry.id)}
          onClearRegenerate={() => setRegenerateTarget(null)}
          onGoToQueue={() => goTo("queue")}
          onMapMenu={mapMenu}
          onSongMenu={songMenu}
        />

        {tab === "queue" && (
          <QueuePanel
            items={queue.items}
            entries={libraryEntries}
            palettes={info?.palettes}
            onCancel={(id) => void queue.actions.cancel(id)}
            onRetry={(id) => void queue.actions.retry(id)}
            onMove={(id, dir) => void queue.actions.move(id, dir)}
            onClearFinished={() => void queue.actions.clearFinished()}
            onPreview={setPreviewFolder}
            onRegenerate={regenerate}
            onGoToCreate={() => goTo("create")}
            onMenu={queueMenu}
          />
        )}

        {tab === "library" &&
          (opened ? (
            <MapView
              key={opened.id}
              entry={opened}
              cover={libraryCovers[opened.id]}
              palettes={info?.palettes}
              onBack={() => setOpenId(null)}
              onPreview={setPreviewFolder}
              onRegenerate={regenerate}
              onDelete={askToDelete}
              onMenu={mapMenu}
            />
          ) : (
            <LibraryView
              entries={libraryEntries}
              covers={libraryCovers}
              loaded={libraryLoaded}
              fresh={fresh}
              palettes={info?.palettes}
              onOpen={(entry) => openMap(entry.id)}
              onMenu={mapMenu}
              onPreview={setPreviewFolder}
              onGoToCreate={() => goTo("create")}
            />
          ))}

        {tab === "settings" && (
          <SettingsView
            settings={settings}
            info={info}
            appVersion={startup.appVersion}
            updateStatus={updateStatus}
            games={games}
            onSettingsSaved={(next) => setSettings(next)}
          />
        )}

        {/* An open map needs the whole panel for itself. */}
        {tab !== "queue" && !opened && (
          <QueueStatusBar items={queue.items} onOpenQueue={() => goTo("queue")} />
        )}
        {setup && tab !== "create" && !opened && <SetupStrip setup={setup} />}
        {notice && <Toast key={notice.text} {...notice} onDismiss={dismissNotice} />}
        {menu && <Menu {...menu} onClose={closeMenu} />}
        {doomed && (
          <ConfirmDelete
            title={doomed.title}
            cover={libraryCovers[doomed.id]}
            onCancel={() => setDoomed(null)}
            onConfirm={() => void deleteMap(doomed)}
          />
        )}
      </Shell>

      {previewFolder && (
        <div className="text-base">
          <MapViewer
            folder={previewFolder}
            onClose={() => setPreviewFolder(null)}
            onSwitchFolder={(nextFolder) => setPreviewFolder(nextFolder)}
          />
        </div>
      )}
    </>
  );
}

export default App;
