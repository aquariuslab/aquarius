#!/usr/bin/env node
// dwelling/transcompile.mjs — Bidirectional Legacy <-> Native Softspace CLI
//
// Compile any legacy source file into Pass-H sealed Native Softspace IR (AQ-SSIR-1),
// or export Native Softspace IR / learned Monad pathways back into standalone runnable
// C11, TypeScript, Python, HTML, or lossless original source.
//
// Usage:
//   node dwelling/transcompile.mjs compile <file> [--out <ir.json>]
//   node dwelling/transcompile.mjs export <ir.json> --target <c11|typescript|python|html|original> [--out <file>]
//   node dwelling/transcompile.mjs agent "<task prompt>" [--target <c11|typescript|python|html>]

import { readFileSync, writeFileSync } from 'node:fs';
import { basename } from 'node:path';

function argVal(flag, fallback = null) {
  const i = process.argv.indexOf(flag);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : fallback;
}

async function main() {
  const cmd = process.argv[2];
  const mod = await import(new URL('../engine/dist/softspaceTranscompiler.js', import.meta.url));
  const monadMod = await import(new URL('../engine/dist/monadPathways.js', import.meta.url));

  if (cmd === 'compile') {
    const inFile = process.argv[3];
    if (!inFile) {
      console.error('Usage: node dwelling/transcompile.mjs compile <file> [--out <ir.json>]');
      process.exit(1);
    }
    const src = readFileSync(inFile, 'utf8');
    const ir = mod.compileLegacyToSoftspace(src, {
      moduleId: basename(inFile).replace(/[^a-zA-Z0-9_-]/g, '_'),
      languageHint: inFile,
    });
    const outPath = argVal('--out', null);
    const json = JSON.stringify(ir, null, 2) + '\n';
    if (outPath) {
      writeFileSync(outPath, json, 'utf8');
      console.log(`Compiled ${inFile} -> ${outPath} (${ir.kbFootprint} KB Pass-H vault, ${ir.symbols.length} symbols, roundTrip=${ir.roundTripVerified})`);
    } else {
      console.log(json);
    }
    return;
  }

  if (cmd === 'export') {
    const irFile = process.argv[3];
    const target = argVal('--target', 'c11');
    if (!irFile) {
      console.error('Usage: node dwelling/transcompile.mjs export <ir.json> --target <c11|typescript|python|html|original> [--out <file>]');
      process.exit(1);
    }
    const ir = JSON.parse(readFileSync(irFile, 'utf8'));
    const exp = mod.exportSoftspaceToLegacy({ ir }, target);
    const outPath = argVal('--out', null);
    if (outPath) {
      writeFileSync(outPath, exp.code, 'utf8');
      console.log(`Exported ${exp.filename} (${exp.kbFootprint} KB, roundTripExact=${exp.roundTripExact}) -> ${outPath}`);
    } else {
      console.log(exp.code);
    }
    return;
  }

  if (cmd === 'agent') {
    const task = process.argv[3];
    const target = argVal('--target', undefined);
    if (!task) {
      console.error('Usage: node dwelling/transcompile.mjs agent "<task>" [--target <c11|typescript|python|html>]');
      process.exit(1);
    }
    const id = monadMod.createFoundingMonadIdentity('plato-cli-agent');
    const res = mod.runAgenticSoftspaceTask(id, task, { targetLanguage: target });
    console.log(JSON.stringify({
      ok: res.n5Verified && res.ir.roundTripVerified,
      summary: res.summary,
      filename: res.exported.filename,
      kbFootprint: res.ir.kbFootprint,
      code: res.exported.code,
    }, null, 2));
    return;
  }

  console.error('Commands: compile | export | agent');
  process.exit(1);
}

void main();
