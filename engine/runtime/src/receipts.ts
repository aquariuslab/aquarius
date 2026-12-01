/**
 * Aquarius Constructive Integration — Node Receipt Writer & Path Scrubber (`runtime/src/receipts.ts`)
 *
 * Ensures every node receipt records:
 *   - `node`, `schema`, `timestamp`, `status`
 *   - `input_revisions` (git commits / content SHA-256)
 *   - `backend`, `actual_mode`, `buffer_ownership`
 *   - `test_command`, `observed_outputs`, `failures`, `denied_actions_preserved`
 *   - `next_node`
 *
 * Also provides `scrubPublicReceipt()` to strip local host paths and usernames
 * before publishing public copies (per BUILD.md §0 & §2).
 */
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";

export interface NodeReceipt {
  schema: "aquarius.node-receipt.v1";
  node: string;
  title: string;
  status: "PASS" | "PARTIAL" | "BLOCKED";
  timestamp: string;
  input_revisions: Record<string, string>;
  backend: string;
  actual_mode: string;
  buffer_ownership?: string;
  test_command: string;
  artifacts: string[];
  observed_outputs: Record<string, unknown>;
  failures: string[];
  denied_actions_preserved?: string[];
  next_node: string;
}

const HOST_PATH_RE = /\/Users\/[^/"'\s]+\/Projects\//g;
const HOME_PATH_RE = /\/Users\/[^/"'\s]+/g;

export function scrubPublicValue<T>(val: T): T {
  const raw = JSON.stringify(val, (_k, v) => (typeof v === "bigint" ? v.toString() : v));
  const scrubbed = raw
    .replace(HOST_PATH_RE, "project://")
    .replace(HOME_PATH_RE, "~");
  return JSON.parse(scrubbed) as T;
}

export function writeNodeReceipt(path: string, receipt: NodeReceipt, scrubPublic = false): void {
  mkdirSync(dirname(path), { recursive: true });
  const payload = scrubPublic ? scrubPublicValue(receipt) : receipt;
  const serialized = JSON.stringify(
    payload,
    (_k, v) => (typeof v === "bigint" ? v.toString() : v),
    2
  );
  writeFileSync(path, `${serialized}\n`, "utf8");
}
