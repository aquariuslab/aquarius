#!/usr/bin/env node
// Verify all 11 integrated colony.technology components inside aquariuslab/computer.
import { runAllComponentDemos } from './index.mjs';

const jsonMode = process.argv.includes('--json');
const report = await runAllComponentDemos();

if (jsonMode) {
  console.log(JSON.stringify(report, null, 2));
} else {
  console.log(`aquarius computer · integrated colony components (${report.passed}/${report.total} passed · ${report.durationMs} ms)\n`);
  for (const r of report.results) {
    const tag = r.ok ? 'PASS' : 'FAIL';
    const detail = r.summary || r.error || '';
    console.log(`${tag}  ${r.id.padEnd(20)}  ${String(r.durationMs).padStart(7)} ms  ·  ${detail}`);
  }
  console.log(`\n${report.passed} passed · ${report.total - report.passed} failed`);
}

process.exit(report.ok ? 0 : 1);
