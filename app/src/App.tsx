import { useEffect, useRef, useState } from "react";
import { EN, extractErrorCode, formatErrorEn } from "./i18n/en";
import { FirstRun } from "./components/FirstRun";
import { LibraryView } from "./components/LibraryView";
import { QueuePanel } from "./components/QueuePanel";
import { QueueStatusBar } from "./components/QueueStatusBar";
import { SettingsButton } from "./components/SettingsButton";
import { SettingsView } from "./components/SettingsView";
import { Toast } from "./components/Toast";
import { Wizard } from "./components/wizard/Wizard";
import { useQueue } from "./hooks/useQueue";
import { MapViewer } from "./viewer/components/MapViewer";
import { finalizeConfig } from "./lib/mapConfig";
import { mergeUpdateStatus } from "./lib/updateStatus";
import type { EngineInfo, LibraryEntry, Settings, StartupState, UpdateStatus } from "./types";

type Tab = "create" | "queue" | "library" | "settings";

const GITHUB_REPO_URL = "https://github.com/al3ksh/BeatSaberMaker";
const NOTICE_TIMEOUT_MS = 4000;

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
  const [libraryNoticeTitle, setLibraryNoticeTitle] = useState<string | null>(null);
  const [libraryNoticeError, setLibraryNoticeError] = useState<string | null>(null);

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

    async function syncMissingCovers(list: LibraryEntry[], replaceAll = false) {
      const seq = ++coverSyncSeq;
      const validIds = new Set(list.map((e) => e.id));
      const entryCoverById = new Map(list.map((e) => [e.id, e.coverCachePath]));
      const nextLoadedPaths = new Map<string, string>();
      if (!replaceAll) {
        for (const [id, coverPath] of loadedCoverPathsRef.current.entries()) {
          if (validIds.has(id)) {
            nextLoadedPaths.set(id, coverPath);
          }
        }
      }

      const updates: Record<string, string> = {};
      for (const item of list) {
        if (!active || seq !== coverSyncSeq) return;
        if (!item.coverCachePath) {
          nextLoadedPaths.delete(item.id);
          continue;
        }
        if (!replaceAll && nextLoadedPaths.get(item.id) === item.coverCachePath) {
          continue;
        }
        try {
          const url = await window.bsm?.readCoverDataUrl?.(item.coverCachePath);
          if (!active || seq !== coverSyncSeq) return;
          if (url) {
            nextLoadedPaths.set(item.id, item.coverCachePath);
            updates[item.id] = url;
          }
        } catch {
          // Ignore unreadable cover files.
        }
      }

      if (!active || seq !== coverSyncSeq) return;
      loadedCoverPathsRef.current = nextLoadedPaths;
      setLibraryCovers((prev) => {
        const next: Record<string, string> = {};
        for (const [id, url] of Object.entries(prev)) {
          if (validIds.has(id) && entryCoverById.get(id)) {
            next[id] = url;
          }
        }
        return { ...next, ...updates };
      });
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
      .then(async (list) => {
        if (!active || receivedLibraryUpdate) return;
        setLibraryEntries(list);
        await syncMissingCovers(list, true);
        if (active && !receivedLibraryUpdate) {
          setLibraryLoaded(true);
        }
      })
      .catch(() => {});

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

  function dismissLibraryNotice() {
    if (noticeTimerRef.current) {
      clearTimeout(noticeTimerRef.current);
      noticeTimerRef.current = null;
    }
    setLibraryNoticeTitle(null);
    setLibraryNoticeError(null);
  }

  function showLibraryQueuedNotice(title: string) {
    setLibraryNoticeError(null);
    setLibraryNoticeTitle(title);
    if (noticeTimerRef.current) clearTimeout(noticeTimerRef.current);
    noticeTimerRef.current = setTimeout(() => {
      if (!mountedRef.current) return;
      setLibraryNoticeTitle(null);
      noticeTimerRef.current = null;
    }, NOTICE_TIMEOUT_MS);
  }

  async function handleImmediateRegenerate(entry: LibraryEntry) {
    setLibraryNoticeError(null);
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
        showLibraryQueuedNotice(entry.title);
      }
    } catch (err) {
      if (mountedRef.current) {
        setLibraryNoticeTitle(null);
        setLibraryNoticeError(formatErrorEn(extractErrorCode(err)));
      }
    }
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
      <div className="h-screen flex flex-col items-center justify-center gap-4">
        <span className="logo" aria-hidden="true">
          <i />
          <i />
        </span>
        <p>{EN.appName}</p>
        <p className="d">{EN.common.startingEngine}</p>
      </div>
    );
  }

  if (needsFirstRun) {
    return (
      <FirstRun
        startup={startup}
        onComplete={(nextSettings, nextInfo) => {
          setSettings(nextSettings);
          if (nextInfo) setInfo(nextInfo);
          setNeedsFirstRun(false);
        }}
      />
    );
  }

  const tabs: Array<[Tab, string]> = [
    ["create", EN.nav.create],
    ["queue", EN.nav.queue],
    ["library", EN.nav.library],
  ];

  return (
    <>
      <div className="shell">
        <header className="top">
          <button
            type="button"
            className="logo cursor-pointer"
            aria-label={EN.appName}
            title={GITHUB_REPO_URL}
            onClick={() => window.bsm?.openExternalUrl?.(GITHUB_REPO_URL)}
          >
            <i />
            <i />
          </button>
          <nav aria-label={EN.nav.label}>
            {tabs.map(([key, label]) => (
              <button
                key={key}
                type="button"
                className="tab"
                aria-current={tab === key ? "page" : undefined}
                onClick={() => setTab(key)}
              >
                {label}
                {key === "queue" && activeQueueCount > 0 && (
                  <>
                    {" "}
                    <span data-testid="queue-tab-count">{activeQueueCount}</span>
                  </>
                )}
                {key === "queue" && queue.failedCount > 0 && (
                  <span
                    data-testid="queue-tab-failed-dot"
                    aria-hidden="true"
                    className="absolute top-3 -right-2 h-1.5 w-1.5 rounded-full bg-[color:var(--red)]"
                  />
                )}
              </button>
            ))}
          </nav>
          <div className="ml-auto flex h-full min-w-0 items-center gap-7">
            {tab !== "queue" && (
              <QueueStatusBar items={queue.items} onOpenQueue={() => setTab("queue")} />
            )}
            {info && !info.cuda_available && (
              <span className="d shrink-0" title={EN.settings.cpuBanner}>
                {EN.settings.cpuBadge}
              </span>
            )}
            {updateStatus.state === "downloaded" && (
              <button
                type="button"
                className="link shrink-0 text-sm"
                title={EN.updateBanner.ready}
                onClick={() => window.bsm.installUpdate()}
              >
                {EN.updateBanner.action}
              </button>
            )}
            <SettingsButton
              updateState={updateStatus.state}
              current={tab === "settings"}
              onClick={() => setTab("settings")}
            />
          </div>
        </header>

        <Wizard
          hidden={tab !== "create"}
          regenerateTarget={regenerateTarget}
          regenerateCover={regenerateTarget ? libraryCovers[regenerateTarget.id] : null}
          environments={info?.environments}
          palettes={info?.palettes}
          latest={previewFolder ? undefined : libraryEntries[0] ?? (libraryLoaded ? null : undefined)}
          onPreview={(folder) => setPreviewFolder(folder)}
          onClearRegenerate={() => setRegenerateTarget(null)}
          onGoToQueue={() => setTab("queue")}
        />

        {tab === "queue" && (
          <QueuePanel
            items={queue.items}
            entries={libraryEntries}
            palettes={info?.palettes}
            onCancel={(id) => {
              void queue.actions.cancel(id);
            }}
            onRetry={(id) => {
              void queue.actions.retry(id);
            }}
            onMove={(id, dir) => {
              void queue.actions.move(id, dir);
            }}
            onClearFinished={() => {
              void queue.actions.clearFinished();
            }}
            onPreview={(folder) => setPreviewFolder(folder)}
            onRegenerate={regenerate}
            onGoToCreate={() => setTab("create")}
          />
        )}

        {tab === "library" && (
          <LibraryView
            palettes={info?.palettes}
            initialEntries={libraryEntries}
            initialCovers={libraryCovers}
            initialLoaded={libraryLoaded}
            onEntriesChanged={(next) => {
              setLibraryEntries(next);
              setLibraryLoaded(true);
            }}
            onCoversChanged={(next) => {
              setLibraryCovers(next);
            }}
            onPreview={(folder) => setPreviewFolder(folder)}
            onRegenerate={regenerate}
            onGoToCreate={() => setTab("create")}
          />
        )}

        {tab === "settings" && (
          <SettingsView
            settings={settings}
            info={info}
            appVersion={startup.appVersion}
            updateStatus={updateStatus}
            onSettingsSaved={(next) => setSettings(next)}
          />
        )}

        {libraryNoticeTitle && (
          <Toast
            text={EN.queue.addedNotice(libraryNoticeTitle)}
            onViewQueue={() => {
              dismissLibraryNotice();
              setTab("queue");
            }}
            onDismiss={dismissLibraryNotice}
          />
        )}
        {libraryNoticeError && (
          <Toast alert text={libraryNoticeError} onDismiss={dismissLibraryNotice} />
        )}
      </div>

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
