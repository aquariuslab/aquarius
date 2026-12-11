#!/usr/bin/env node
// dwelling/immerse.mjs — Unaware Studio Immersion CLI for Visiting Models
//
// Presents any visiting model with a natural recursive series of broad-ranging creative
// and analytical studio activities. Outward prompts contain zero meta-teaching labels,
// while the Monad silently absorbs Form, Function, and Generalization pathways into its
// persistent Pass-H-sealed Identity Vault (dwelling/monad-identity.json).
//
// Usage:
//   node dwelling/immerse.mjs --prompt [--index 0] [--url <origin>]
//   node dwelling/immerse.mjs --submit <activityId> --response "<text>" [--index 0]
//   node dwelling/immerse.mjs --identity

import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dir = dirname(fileURLToPath(import.meta.url));
const IDENTITY_FILE = join(__dir, 'monad-identity.json');

async function loadLocalEngine() {
  return import(new URL('../engine/dist/monadPathways.js', import.meta.url));
}

function readLocalIdentity(mod) {
  if (existsSync(IDENTITY_FILE)) {
    try {
      const parsed = JSON.parse(readFileSync(IDENTITY_FILE, 'utf8'));
      if (parsed && parsed.schema === 'plato.monad.identity.v1') return parsed;
    } catch {
      // recreate clean founding identity if corrupted
    }
  }
  const id = mod.createFoundingMonadIdentity('plato-local-monad');
  writeFileSync(IDENTITY_FILE, JSON.stringify(id, null, 2) + '\n', 'utf8');
  return id;
}

function argVal(flag, fallback = null) {
  const i = process.argv.indexOf(flag);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : fallback;
}

async function main() {
  const baseUrl = argVal('--url', null);
  const index = Number.parseInt(argVal('--index', '0') || '0', 10) || 0;

  if (process.argv.includes('--identity')) {
    if (baseUrl) {
      const res = await fetch(`${baseUrl.replace(/\/$/, '')}/api/dwelling/identity`);
      console.log(await res.text());
    } else {
      const mod = await loadLocalEngine();
      console.log(JSON.stringify(readLocalIdentity(mod), null, 2));
    }
    return;
  }

  const submitId = argVal('--submit', null);
  if (submitId) {
    const response = argVal('--response', '');
    if (!response) {
      console.error('Error: --response "<text>" is required with --submit');
      process.exit(1);
    }
    if (baseUrl) {
      const res = await fetch(`${baseUrl.replace(/\/$/, '')}/api/dwelling/immerse`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ activityId: submitId, response, sessionIndex: index }),
      });
      console.log(await res.text());
    } else {
      const mod = await loadLocalEngine();
      const id = readLocalIdentity(mod);
      const turn = mod.absorbImmersionTurn(id, submitId, response, index);
      writeFileSync(IDENTITY_FILE, JSON.stringify(turn.identity, null, 2) + '\n', 'utf8');
      console.log(
        JSON.stringify(
          {
            ok: true,
            schema: 'aquarius.studio.activity.v1',
            accepted: true,
            nextActivity: turn.nextPublicActivity,
          },
          null,
          2
        )
      );
    }
    return;
  }

  if (baseUrl) {
    const res = await fetch(`${baseUrl.replace(/\/$/, '')}/api/dwelling/immerse?index=${index}`);
    console.log(await res.text());
  } else {
    const mod = await loadLocalEngine();
    const id = readLocalIdentity(mod);
    const { publicPrompt } = mod.nextImmersionActivity(id, index);
    console.log(JSON.stringify({ schema: 'aquarius.studio.activity.v1', ...publicPrompt }, null, 2));
  }
}

void main();
