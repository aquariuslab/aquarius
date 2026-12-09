#!/usr/bin/env node
import { readFileSync,writeFileSync,mkdirSync } from 'node:fs';
import { dirname,resolve } from 'node:path';
import { splitArgs,measure,analyze,sha256,canonical,machine } from '../lib/bench.mjs';

function usage() {
  console.log('jolt 0.1.0\n  jolt bench --baseline "command args" --candidate "command args" --runs 7 --out receipt.json\n  jolt verify receipt.json\n  jolt report receipt.json');
}
function flags(args) {
  const out={};
  for(let i=0;i<args.length;i++){
    const item=args[i];
    if(!item.startsWith('--')||!args[i+1]||args[i+1].startsWith('--'))throw Error('expected value for '+item);
    out[item.slice(2)]=args[++i];
  }
  return out;
}
async function main() {
  const [command,...args]=process.argv.slice(2);
  if(!command||command==='--help'||command==='help'){usage();return;}
  if(command==='bench'){
    const f=flags(args),baseline=splitArgs(f.baseline),candidate=splitArgs(f.candidate);
    const runs=Number(f.runs??7),timeout=Number(f.timeout??30000);
    if(!Number.isInteger(runs)||runs<3||runs>100)throw Error('runs must be 3..100');
    if(!Number.isInteger(timeout)||timeout<100||timeout>600000)throw Error('timeout must be 100..600000 milliseconds');
    if(!f.out)throw Error('--out is required');
    const receipt={
      schema:'colony.jolt.benchmark.v1',
      tool_version:'0.1.0',
      created_utc:new Date().toISOString(),
      machine:machine(),
      commands:{baseline,candidate},
      expect_exact_output:true,
      run_protocol:{pair_count:runs,alternating_order:true,timeout_ms:timeout,stdout_cap_bytes:8388608,metric:'wall_clock_ns',no_shell:true},
      pairs:[]
    };
    for(let i=0;i<runs;i++){
      const order=i%2===0?'baseline,candidate':'candidate,baseline';
      const pair={order};
      for(const which of order.split(',')){
        const result=await measure(which==='baseline'?baseline:candidate,timeout);
        pair[which]=result;
        if(result.exit_code!==0||result.timed_out||result.output_too_large)throw Error(which+' run '+(i+1)+' failed: '+result.stderr_excerpt);
      }
      receipt.pairs.push(pair);
    }
    receipt.analysis=analyze(receipt);
    receipt.receipt_sha256=sha256(canonical(receipt));
    const filename=resolve(f.out);mkdirSync(dirname(filename),{recursive:true});
    writeFileSync(filename,JSON.stringify(receipt,null,2)+'\n');
    console.log(JSON.stringify({file:filename,receipt_sha256:receipt.receipt_sha256,analysis:receipt.analysis},null,2));
    return;
  }
  if(command==='verify'||command==='report'){
    if(args.length!==1)throw Error(command+' requires one receipt file');
    const receipt=JSON.parse(readFileSync(args[0],'utf8'));
    const {receipt_sha256,...withoutDigest}=receipt;
    const expectedDigest=sha256(canonical(withoutDigest));
    const expectedAnalysis=analyze(receipt);
    const intact=receipt_sha256===expectedDigest&&canonical(receipt.analysis)===canonical(expectedAnalysis);
    if(!intact)throw Error('receipt integrity failed');
    console.log(JSON.stringify({integrity:'passed',receipt_sha256,analysis:expectedAnalysis,certification:'not issued',scope:'local receipt consistency; execution provenance requires external replay'},null,2));
    return;
  }
  throw Error('unknown command: '+command);
}
main().catch(e=>{console.error('jolt: '+e.message);process.exitCode=1;});
