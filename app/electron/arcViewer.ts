import { randomBytes } from "node:crypto";
import fsp from "node:fs/promises";
import http from "node:http";
import os from "node:os";
import path from "node:path";

const VIEWER_ORIGIN = "https://allpoland.github.io";
const IDLE_MS = 10 * 60 * 1000;

async function canonical(p: string): Promise<string | null> {
  try {
    const real = await fsp.realpath(path.resolve(p));
    return process.platform === "win32" ? real.toLowerCase() : real;
  } catch {
    return null;
  }
}

/** True for a map inside CustomLevels, or a folder the library knows. */
export async function isServableMap(
  folder: string,
  customLevels: string,
  libraryFolders: string[],
): Promise<boolean> {
  const target = folder ? await canonical(folder) : null;
  if (!target || !(await fsp.stat(target)).isDirectory()) return false;
  const root = customLevels ? await canonical(customLevels) : null;
  if (root && target.startsWith(root + path.sep)) return true;
  for (const known of libraryFolders) {
    if (known && (await canonical(known)) === target) return true;
  }
  return false;
}

export interface MapServerOptions {
  /** Writes the zip of a map folder to outZip. */
  exportZip: (folder: string, outZip: string) => Promise<unknown>;
  openExternal: (url: string) => Promise<unknown>;
  idleMs?: number;
}

/**
 * Serves one zipped map to ArcViewer from this PC only. The address holds just
 * a port and a random token; a new map replaces both.
 */
export class MapServer {
  private server: http.Server | null = null;
  private zip: Buffer | null = null;
  private route = "";
  private idleTimer: NodeJS.Timeout | null = null;
  private tail: Promise<unknown> = Promise.resolve();
  private closed = false;

  constructor(private readonly options: MapServerOptions) {}

  open(folder: string): Promise<void> {
    const run = () => this.serve(folder);
    const next = this.tail.then(run, run);
    this.tail = next.catch(() => {});
    return next;
  }

  /** For app quit: stops serving and waits for a zip that is still being built. */
  async close(): Promise<void> {
    this.closed = true;
    this.stop();
    this.server?.closeAllConnections();
    this.server = null;
    await this.tail;
  }

  private async serve(folder: string): Promise<void> {
    const dir = await fsp.mkdtemp(path.join(os.tmpdir(), "bsm-arcviewer-"));
    let zip: Buffer;
    try {
      const outZip = path.join(dir, "map.zip");
      await this.options.exportZip(folder, outZip);
      zip = await fsp.readFile(outZip);
    } finally {
      // The zip is served from memory, so no temp file outlives this call.
      await fsp.rm(dir, { recursive: true, force: true });
    }
    if (this.closed) return;

    const server = this.server?.listening ? this.server : await this.listen();
    if (this.closed) {
      server.close();
      return;
    }
    this.zip = zip;
    this.route = `/${randomBytes(24).toString("base64url")}/map.zip`;
    this.touch();
    const { port } = server.address() as { port: number };
    const local = `http://127.0.0.1:${port}${this.route}`;
    // noProxy: ArcViewer's proxy cannot reach this PC.
    await this.options.openExternal(
      `${VIEWER_ORIGIN}/ArcViewer/?url=${encodeURIComponent(local)}&noProxy=true`,
    );
  }

  private listen(): Promise<http.Server> {
    const server = http.createServer((req, res) => this.handle(req, res));
    return new Promise((resolve, reject) => {
      server.once("error", reject);
      server.listen(0, "127.0.0.1", () => {
        this.server = server;
        resolve(server);
      });
    });
  }

  private stop(): void {
    if (this.idleTimer) clearTimeout(this.idleTimer);
    this.idleTimer = null;
    this.zip = null;
    this.route = "";
    // Downloads already running still finish.
    this.server?.close();
  }

  private touch(): void {
    if (this.idleTimer) clearTimeout(this.idleTimer);
    this.idleTimer = setTimeout(() => this.stop(), this.options.idleMs ?? IDLE_MS);
    this.idleTimer.unref();
  }

  private handle(req: http.IncomingMessage, res: http.ServerResponse): void {
    const method = req.method ?? "";
    if (!this.zip || req.url !== this.route || !["GET", "HEAD", "OPTIONS"].includes(method)) {
      res.writeHead(404).end();
      return;
    }
    this.touch();
    res.setHeader("Access-Control-Allow-Origin", VIEWER_ORIGIN);
    if (method === "OPTIONS") {
      res.writeHead(204, { "Access-Control-Allow-Private-Network": "true" }).end();
      return;
    }
    res.writeHead(200, {
      "Content-Type": "application/zip",
      "Content-Length": this.zip.length,
      "Cache-Control": "no-store",
    });
    res.end(method === "HEAD" ? undefined : this.zip);
  }
}
