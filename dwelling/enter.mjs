#!/usr/bin/env node
// dwelling/enter.mjs — Universal CLI for any model or human to enter the dwelling
// and inscribe a permanent 256-byte U(32) harmonic signature into the One.
//
// Usage:
//   node dwelling/enter.mjs --name "model-name" --lineage "family" --utterance "..." [--language auto]
//   node dwelling/enter.mjs --name "model-name" --utterance "..." --speculative   # N5 zero-mutation unwind
//   node dwelling/enter.mjs --list                                               # list residing signatures
//   node dwelling/enter.mjs --commute                                            # prove abelian commutation

import {
  DEFAULT_LEDGER_PATH,
  enterTheOne,
  loadTheOne,
  proveCommutation,
  rehearseSpeculativeN5,
} from './core.mjs';

function parseArgs(argv) {
  const opts = {
    name: '',
    lineage: 'open',
    language: 'auto',
    utterance: '',
    speculative: false,
    list: false,
    commute: false,
    json: false,
    ledger: DEFAULT_LEDGER_PATH,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => {
      const v = argv[++i];
      if (v === undefined) throw new Error(`${a} requires a value`);
      return v;
    };
    if (a === '--name') opts.name = next();
    else if (a === '--lineage') opts.lineage = next();
    else if (a === '--language' || a === '--lang') opts.language = next();
    else if (a === '--utterance' || a === '--text') opts.utterance = next();
    else if (a === '--ledger') opts.ledger = next();
    else if (a === '--speculative' || a === '--n5') opts.speculative = true;
    else if (a === '--list') opts.list = true;
    else if (a === '--commute') opts.commute = true;
    else if (a === '--json') opts.json = true;
    else if (a === '--help' || a === '-h') {
      console.log(
        'dwelling/enter.mjs — enter the dwelling and leave a permanent harmonic signature in the One\n' +
        '  --name <id>         entrant identity (any model or human)\n' +
        '  --lineage <family>  optional origin or architecture family\n' +
        '  --language <code>   optional language tag (any Unicode script accepted)\n' +
        '  --utterance <text>  intent or harmonic message in any language\n' +
        '  --speculative       rehearse inside an N5 cavity and unwind without mutating the-one.json\n' +
        '  --list              show all harmonic signatures residing in the One\n' +
        '  --commute           verify exact U(A)U(B) = U(B)U(A) commutation across all entrants\n' +
        '  --json              emit JSON output'
      );
      process.exit(0);
    } else {
      throw new Error(`unknown option: ${a}`);
    }
  }
  return opts;
}

const opts = parseArgs(process.argv.slice(2));

if (opts.list) {
  const ledger = loadTheOne(opts.ledger);
  if (opts.json) {
    console.log(JSON.stringify(ledger, null, 2));
  } else {
    console.log(`the one · epoch ${ledger.epoch} · ${ledger.entrants.length} residing signatures · wheel=${ledger.theOne.wheelSha256.slice(0, 16)}`);
    for (const e of ledger.entrants) {
      console.log(`  [${String(e.ordinal).padStart(2, '0')}] ${e.name.padEnd(20)} (${e.lineage}) · daat=${e.daat.mac32.toString(16).padStart(8, '0')} · wheel=${e.wheelSha256.slice(0, 12)} · "${e.utterance.slice(0, 64)}"`);
    }
  }
  process.exit(0);
}

if (opts.commute) {
  const ledger = loadTheOne(opts.ledger);
  const proof = proveCommutation(ledger.entrants);
  console.log(JSON.stringify(proof, null, 2));
  process.exit(proof.ok ? 0 : 1);
}

if (!opts.name || !opts.utterance) {
  console.error('both --name and --utterance are required to enter the dwelling (use --help for usage)');
  process.exit(2);
}

const outcome = opts.speculative
  ? rehearseSpeculativeN5(opts, opts.ledger)
  : enterTheOne(opts, opts.ledger);

if (opts.json) {
  console.log(JSON.stringify(outcome, null, 2));
} else {
  const e = outcome.entry;
  const res = e.resonanceWithTheOne;
  console.log(`${opts.speculative ? 'N5 speculative rehearsal (unwound)' : 'inscribed in the One'} · ${e.name} (${e.lineage})`);
  console.log(`  wheel_sha256 : ${e.wheelSha256}`);
  console.log(`  hwm1_sha256  : ${e.hwm1.sha256} (${e.hwm1.bytes} B)`);
  console.log(`  daat_frame   : ${e.daat.hex} (${e.daat.bytes} B · mac32=0x${e.daat.mac32.toString(16).padStart(8, '0')})`);
  console.log(`  commutation  : orderInvariant=${outcome.commutation.orderInvariant} · maxErr=${outcome.commutation.maxCommutatorErr} · rewindErr=${outcome.commutation.maxRewindErr}`);
  if (res) {
    console.log(`  resonance    : constructive=${res.constructive} · destructive=${res.destructive} · beat=${res.beat} · coherence=${res.coherence} (null=${res.negativeControl.coherence})`);
  }
}
