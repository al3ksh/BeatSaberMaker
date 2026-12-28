import { Cpu } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type React from "react";
import { EN, extractErrorCode, formatErrorEn } from "./i18n/en";
import { Shell } from "./components/Backdrop";
import { FirstRun } from "./components/FirstRun";
import { LibraryView } from "./components/LibraryView";
import { MapView } from "./components/MapView";
import { QueuePanel } from "./components/QueuePanel";
import { QueueStatusBar } from "./components/QueueStatusBar";
import { SettingsButton } from "./components/SettingsButton";
import { SettingsView } from "./components/SettingsView";
import { Toast } from "./components/Toast";
import { type Tab, TopBar } from "./components/TopBar";
import { Thumb } from "./components/layout";
import { Wizard } from "./components/wizard/Wizard";
import { useQueue } from "./hooks/useQueue";
import { MapViewer } from "./viewer/components/MapViewer";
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
  const [needsFirstRun, setNeedsFirstRun] = useState(false);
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

  const loadedCoverPathsRef = useRef<Map<string, string>>(new Map());
  const noticeTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const mountedRef = useRef(true);

  const queue = useQueue();
  const activeQueueCount = (queue.activeItem ? 1 : 0) + queue.waitingCount;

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

    window.bsm?.getStartupState().then((state) => {
      if (!active) return;
      setStartup(state);
      setSettings(state.settings);
      setInfo(state.info);
      setNeedsFirstRun(state.needsEnginePack || !state.settings.customLevels);
    });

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
    if (!opened || previewFolder) return;
    const back = (e: KeyboardEvent) => e.key === "Escape" && setOpenId(null);
    window.addEventListener("keydown", back);
    return () => window.removeEventListener("keydown", back);
  }, [opened, previewFolder]);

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
    setOpenId(null);
    setTab(next);
  }

  async function deleteMap(entry: LibraryEntry) {
    setLibraryEntries(await window.bsm.deleteLibraryEntry(entry.id));
    setOpenId(null);
  }

  function regenerate(entry: LibraryEntry, immediate?: boolean) {
    if (immediate) {
      void handleImmediateRegenerate(entry);
    } else {
      setRegenerateTarget(entry);
      setTab("create");
    }
  }

  if (!startup || !settings) {
    return (
      <Shell>
        <div className="loading">
          <span className="logo" aria-hidden="true">
            <i />
            <i />
          </span>
          {EN.common.startingEngine}
        </div>
      </Shell>
    );
  }

  if (needsFirstRun) {
    return (
      <Shell>
        <FirstRun
          startup={startup}
          onComplete={(nextSettings, nextInfo) => {
            setSettings(nextSettings);
            if (nextInfo) setInfo(nextInfo);
            setNeedsFirstRun(false);
          }}
        />
      </Shell>
    );
  }

  return (
    <>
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
          regenerateTarget={regenerateTarget}
          regenerateCover={regenerateTarget ? libraryCovers[regenerateTarget.id] : null}
          environments={info?.environments}
          palettes={info?.palettes}
          library={libraryLoaded ? libraryEntries : undefined}
          covers={libraryCovers}
          queued={activeQueueCount}
          onOpenMap={(entry) => openMap(entry.id)}
          onClearRegenerate={() => setRegenerateTarget(null)}
          onGoToQueue={() => goTo("queue")}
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
              onDelete={(entry) => void deleteMap(entry)}
            />
          ) : (
            <LibraryView
              entries={libraryEntries}
              covers={libraryCovers}
              loaded={libraryLoaded}
              fresh={fresh}
              palettes={info?.palettes}
              onOpen={(entry) => openMap(entry.id)}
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
            onSettingsSaved={(next) => setSettings(next)}
          />
        )}

        {/* An open map needs the whole panel for itself. */}
        {tab !== "queue" && !opened && (
          <QueueStatusBar items={queue.items} onOpenQueue={() => goTo("queue")} />
        )}
        {notice && <Toast key={notice.text} {...notice} onDismiss={dismissNotice} />}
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
