#!/usr/bin/env node
import { existsSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const distCli = resolve(__dirname, "..", "dist", "cli.js");
const srcCli = resolve(__dirname, "..", "src", "cli.ts");

const target = existsSync(distCli) ? distCli : srcCli;
const mod = await import(pathToFileURL(target).href);
if (typeof mod.runCli === "function") {
  mod.runCli().catch((err) => {
    process.stderr.write(`aq: ${err instanceof Error ? err.message : String(err)}\n`);
    process.exit(1);
  });
}
