export type DevicePref = "auto" | "cuda" | "cpu";
export type StageName = "downloading" | "analyzing" | "notes" | "layers" | "writing";

export interface Settings {
  customLevels: string;
  device: DevicePref;
  exportDir: string;
  engineVersionInstalled: string | null;
  /** Closing the window leaves the app in the tray; false quits it. */
  closeToTray?: boolean;
  /** The first time in the tray has been explained. */
  trayExplained?: boolean;
}

/** A copy of Beat Saber on this PC and what it can do. */
export interface GameInfo {
  customLevels: string;
  /** Where that folder really is: BSManager can link several games to one. */
  realFolder?: string;
  name: string;
  version: string | null;
  /** Lower-case ids of its backgrounds; null when they cannot be told. */
  environments: string[] | null;
  /** Noodle Extensions loads, so wall art works. */
  noodle: boolean;
  /** When it was last started (ms), or null. */
  lastPlayed: number | null;
}

export interface Games {
  /** The game the maps go to; null when the folder is not inside one. */
  current: GameInfo | null;
  games: GameInfo[];
}

export interface YouTubeItem {
  id: string;
  url: string;
  title: string;
  artist: string;
  track_title: string;
  channel: string;
  duration_s: number | null;
  thumbnail_url: string | null;
}

export interface ColorPalette {
  id: string;
  label: string;
  left: string;
  right: string;
}

export interface EngineInfo {
  version: string;
  cuda_available: boolean;
  gpu_name: string | null;
  active_device: string;
  detected_custom_levels: string | null;
  has_layer_models: boolean;
  missing_layer_models: string[];
  environments: string[];
  /** Absent from older engines. */
  palettes?: ColorPalette[];
  styles: string[];
}

export interface MapGenerationConfig {
  mode: "pack" | "custom";
  levels: string[] | null;
  nps: number | null;
  styles: string[];
  ornaments: number | null;
  lights: number;
  environment: string;
  /** "auto", "default" or a palette id; missing in older saved data means "auto". */
  colors?: string;
  seed: number;
  lightsRules: boolean;
  wallArt?: boolean;
}

export interface StartGenerationRequest {
  sourceType: "youtube" | "file" | "cached";
  sourcePathOrUrl: string;
  title: string;
  artist: string;
  coverPath: string | null;
  config: MapGenerationConfig;
  regenerateId?: string;
}

export interface LevelSummary {
  rank: string;
  target_nps: number;
  n_notes: number;
  nps: number;
  n_arcs: number;
  n_chains: number;
  /** Per-level decor counts (engine >= multi-level decor fix); absent from older engines. */
  n_walls?: number;
  n_bombs?: number;
}

export interface GenerateOutput {
  folder: string;
  title: string;
  artist: string;
  bpm: number;
  grid_steady: boolean;
  n_notes: number;
  nps: number;
  rank: string;
  levels: LevelSummary[];
  n_walls: number;
  n_bombs: number;
  n_lights: number;
  environment: string;
  /** Palette id or "default"; absent from older engines. */
  colors?: string;
  warnings: string[];
  used_rule_lights: boolean;
  device_used: string;
}

export interface LibraryEntry {
  id: string;
  title: string;
  artist: string;
  folder: string;
  createdAt: string;
  bpm: number;
  levels: Array<{
    rank: string;
    nps: number;
    nNotes: number;
    nArcs: number;
    nChains: number;
    nWalls?: number;
    nBombs?: number;
  }>;
  nWalls: number;
  nBombs: number;
  nLights: number;
  environment: string;
  colors?: string;
  audioCachePath: string;
  coverCachePath: string | null;
  config: MapGenerationConfig;
}

export interface ProgressEvent {
  stage: StageName;
  pct: number;
}

export type QueueItemStatus =
  | "waiting"
  | "downloading"
  | "running"
  | "done"
  | "failed"
  | "cancelled";

export interface QueueEnqueueRequest extends StartGenerationRequest {
  thumbnailUrl?: string | null;
}

export interface QueueItem {
  id: string;
  status: QueueItemStatus;
  request: StartGenerationRequest;
  thumbnailUrl: string | null;
  enqueuedAt: string;
  startedAt: string | null;
  finishedAt: string | null;
  progress: ProgressEvent | null;
  cancelling?: boolean;
  errorCode: string | null;
  result: GenerateOutput | null;
  entry: LibraryEntry | null;
}

export interface QueueProgressEvent {
  id: string;
  stage: StageName;
  pct: number;
}

export interface EnginePackProgress {
  stage: "downloading" | "verifying" | "extracting";
  pct: number;
  bytesDownloaded: number;
  totalBytes: number;
  partIndex: number;
  partCount: number;
}

export interface UpdateStatus {
  state:
    | "idle"
    | "checking"
    | "available"
    | "not-available"
    | "downloading"
    | "downloaded"
    | "error";
  version?: string;
  pct?: number;
}

export interface StartupState {
  needsEnginePack: boolean;
  engineVersion: string;
  appVersion: string;
  settings: Settings;
  info: EngineInfo | null;
}

export type MapRgb = [number, number, number];

/** A map's own colours (0-1); a missing field means the viewer's fixed colour. */
export interface MapColors {
  left?: MapRgb;
  right?: MapRgb;
  envLeft?: MapRgb;
  envRight?: MapRgb;
  obstacle?: MapRgb;
  envLeftBoost?: MapRgb;
  envRightBoost?: MapRgb;
}

export interface ViewerDifficultyRaw {
  characteristic: string;
  rank: string;
  difficultyRank: number;
  filename: string;
  njs: number;
  njsOffset: number;
  raw: Record<string, unknown>;
  colors?: MapColors;
}

export interface ViewerMapPackage {
  folder: string;
  title: string;
  artist: string;
  mapper: string;
  bpm: number;
  songTimeOffset: number;
  environment: string;
  coverDataUrl: string | null;
  audioBytes: Uint8Array | null;
  difficulties: ViewerDifficultyRaw[];
}

/** Notes over time, for the density chart of a map. */
export interface MapDensity {
  durationS: number;
  /** Counts per equal slice of the song, 120 slices, one list per hand. */
  levels: Array<{ rank: string; nNotes: number; left: number[]; right: number[] }>;
  /** The map's own saber colours (#rrggbb), or null for the game's default red and blue. */
  colors: { left: string; right: string } | null;
  /** About half a minute of one level, for the moving track; null without notes. */
  sample: MapSample | null;
}

/** A stretch of a map in seconds from its start; it is played in a loop. */
export interface MapSample {
  seconds: number;
  /** [time, hand, lane, row, cut direction] */
  notes: number[][];
  /** [time, duration, x, y, width, height] */
  walls: number[][];
}

export interface BsmApi {
  getStartupState(): Promise<StartupState>;
  installEnginePack(): Promise<void>;
  getInfo(): Promise<EngineInfo>;
  getSettings(): Promise<Settings>;
  saveSettings(partial: Partial<Settings>): Promise<Settings>;
  validateCustomLevels(folder: string): Promise<{ valid: boolean; resolvedPath: string | null }>;
  pickFolder(title?: string): Promise<string | null>;
  pickAudioFile(): Promise<string | null>;
  /** Path of a file dropped on the window; empty when it has none. */
  getDroppedFilePath(file: File): string;
  pickCoverImage(): Promise<{ path: string; dataUrl: string } | null>;
  openPath(targetPath: string): Promise<void>;
  openExternalUrl(url: string): Promise<void>;
  openLogs(): Promise<void>;
  readCoverDataUrl(filePath: string): Promise<string | null>;
  searchYouTube(query: string): Promise<YouTubeItem[]>;
  resolveYouTube(url: string): Promise<YouTubeItem>;
  getQueue(): Promise<QueueItem[]>;
  enqueueGeneration(req: QueueEnqueueRequest): Promise<QueueItem>;
  cancelQueueItem(id: string): Promise<QueueItem[]>;
  retryQueueItem(id: string): Promise<QueueItem[]>;
  moveQueueItem(id: string, direction: "up" | "down"): Promise<QueueItem[]>;
  clearFinishedQueue(): Promise<QueueItem[]>;
  listLibrary(): Promise<LibraryEntry[]>;
  deleteLibraryEntry(id: string): Promise<LibraryEntry[]>;
  exportMapZip(folder: string, suggestedName?: string): Promise<string>;
  checkForUpdates(): Promise<void>;
  installUpdate(): Promise<void>;
  readMapForViewer(folder: string): Promise<ViewerMapPackage>;
  readMapDensity(folder: string): Promise<MapDensity>;
  getGames(): Promise<Games>;
  /** Opens the map in ArcViewer in the user's browser. */
  openInArcViewer(folder: string): Promise<void>;
  onQueueChanged(cb: (items: QueueItem[]) => void): () => void;
  onQueueProgress(cb: (ev: QueueProgressEvent) => void): () => void;
  onLibraryChanged(cb: (entries: LibraryEntry[]) => void): () => void;
  onEnginePackProgress(cb: (ev: EnginePackProgress) => void): () => void;
  onUpdateStatus(cb: (ev: UpdateStatus) => void): () => void;
  /** The window has gone to the tray. */
  onHidden(cb: () => void): () => void;
  /** A click on the notification about a finished map. */
  onOpenMap(cb: (id: string) => void): () => void;
}

declare global {
  interface Window {
    bsm: BsmApi;
  }
}
