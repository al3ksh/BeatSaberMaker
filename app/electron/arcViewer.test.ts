import fsp from "node:fs/promises";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { isServableMap, MapServer } from "./arcViewer";

const servers: MapServer[] = [];
const dirs: string[] = [];

afterEach(async () => {
  for (const s of servers.splice(0)) await s.close();
  for (const d of dirs.splice(0)) await fsp.rm(d, { recursive: true, force: true });
});

function makeServer(idleMs?: number) {
  const opened: string[] = [];
  const zips: string[] = [];
  const server = new MapServer({
    exportZip: async (folder, outZip) => {
      zips.push(outZip);
      await fsp.writeFile(outZip, `zip of ${folder}`);
    },
    openExternal: async (url) => {
      opened.push(url);
    },
    idleMs,
  });
  servers.push(server);
  const local = () => new URL(opened[opened.length - 1]).searchParams.get("url") as string;
  return { server, opened, zips, local };
}

function send(url: string, method = "GET") {
  return new Promise<{ status: number; headers: http.IncomingHttpHeaders; body: string }>(
    (resolve, reject) => {
      const req = http.request(url, { method, agent: false }, (res) => {
        let body = "";
        res.on("data", (chunk) => (body += chunk));
        res.on("end", () =>
          resolve({ status: res.statusCode as number, headers: res.headers, body }),
        );
      });
      req.on("error", reject);
      req.end();
    },
  );
}

describe("MapServer", () => {
  it("opens ArcViewer with a local address that holds no path, and removes the temp zip", async () => {
    const { server, opened, zips, local } = makeServer();
    await server.open("C:\\Users\\someone\\BSM - Secret Title");

    expect(opened[0]).toMatch(/^https:\/\/allpoland\.github\.io\/ArcViewer\/\?url=http%3A%2F%2F127/);
    expect(opened[0].endsWith("&noProxy=true")).toBe(true);
    expect(local()).toMatch(/^http:\/\/127\.0\.0\.1:\d+\/[\w-]{32}\/map\.zip$/);
    expect(opened[0]).not.toMatch(/Secret|someone/);
    await expect(fsp.stat(path.dirname(zips[0]))).rejects.toThrow();
  });

  it("serves only the zip, to GET, HEAD and OPTIONS, for the viewer's origin", async () => {
    const { server, local } = makeServer();
    await server.open("map-a");
    const url = local();

    const get = await send(url);
    expect(get.status).toBe(200);
    expect(get.body).toBe("zip of map-a");
    expect(get.headers["access-control-allow-origin"]).toBe("https://allpoland.github.io");

    const head = await send(url, "HEAD");
    expect([head.status, head.body, head.headers["content-length"]]).toEqual([200, "", "12"]);

    const preflight = await send(url, "OPTIONS");
    expect(preflight.status).toBe(204);
    expect(preflight.headers["access-control-allow-private-network"]).toBe("true");

    for (const method of ["POST", "PUT", "DELETE"]) {
      expect((await send(url, method)).status).toBe(404);
    }
    const origin = new URL(url).origin;
    for (const other of [`${origin}/`, `${origin}/map.zip`, `${url}?x=1`, `${url}/..`]) {
      expect((await send(other)).status).toBe(404);
    }
  });

  it("replaces the zip and the token on a new call", async () => {
    const { server, local } = makeServer();
    await server.open("map-a");
    const first = local();
    await server.open("map-b");

    expect(local()).not.toBe(first);
    expect((await send(first)).status).toBe(404);
    expect((await send(local())).body).toBe("zip of map-b");
  });

  it("closes when idle and can serve again", async () => {
    const { server, local } = makeServer(50);
    await server.open("map-a");
    const first = local();
    await new Promise((r) => setTimeout(r, 200));
    await expect(send(first)).rejects.toThrow();

    await server.open("map-b");
    expect((await send(local())).status).toBe(200);
  });

  it("closes with the app", async () => {
    const { server, local } = makeServer();
    await server.open("map-a");
    await server.close();
    await expect(send(local())).rejects.toThrow();
  });
});

describe("isServableMap", () => {
  it("allows maps in CustomLevels or the library, nothing else", async () => {
    const root = await fsp.mkdtemp(path.join(os.tmpdir(), "bsm-servable-"));
    dirs.push(root);
    const custom = path.join(root, "CustomLevels");
    const inside = path.join(custom, "map");
    const sibling = path.join(root, "CustomLevels-other", "map");
    await fsp.mkdir(inside, { recursive: true });
    await fsp.mkdir(sibling, { recursive: true });

    expect(await isServableMap(inside, custom, [])).toBe(true);
    expect(await isServableMap(custom, custom, [])).toBe(false);
    expect(await isServableMap(sibling, custom, [])).toBe(false);
    expect(await isServableMap(path.join(inside, "..", ".."), custom, [])).toBe(false);
    expect(await isServableMap(sibling, custom, [sibling])).toBe(true);
    expect(await isServableMap(inside, "", [])).toBe(false);
    expect(await isServableMap("", custom, [""])).toBe(false);
  });
});
