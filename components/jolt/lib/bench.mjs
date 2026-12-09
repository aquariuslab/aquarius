import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { cpus, totalmem, platform, arch, release } from 'node:os';

export const sha256 = v => createHash('sha256').update(v).digest('hex');
export function canonical(v) {
  if (Array.isArray(v)) return '['+v.map(canonical).join(',')+']';
  if (v !== null && typeof v === 'object')
    return '{'+Object.keys(v).sort().map(k=>JSON.stringify(k)+':'+canonical(v[k])).join(',')+'}';
  return JSON.stringify(v);
}
export function splitArgs(source) {
  if (!source || typeof source !== 'string') throw Error('command is required');
  const parts=[]; let token='', quote=null, escape=false, started=false;
  for(const c of source) {
    if(escape){token+=c;escape=false;started=true;continue;}
    if(c==='\\' && quote!=="'"){escape=true;continue;}
    if(quote){if(c===quote)quote=null;else token+=c;started=true;continue;}
    if(c==='"'||c==="'"){quote=c;started=true;continue;}
    if(/\s/.test(c)){if(started){parts.push(token);token='';started=false;}continue;}
    token+=c;started=true;
  }
  if(quote||escape)throw Error('unclosed quote or escape');
  if(started)parts.push(token);
  if(!parts.length)throw Error('command is required');
  return parts;
}
export async function measure(argv, timeoutMs) {
  return new Promise((resolve,reject) => {
    const start=process.hrtime.bigint(), hash=createHash('sha256');
    let stdoutBytes=0, stderr='', timedOut=false, tooLarge=false, ended=false;
    const proc=spawn(argv[0],argv.slice(1),{shell:false,stdio:['ignore','pipe','pipe']});
    const timer=setTimeout(()=>{timedOut=true;proc.kill('SIGKILL');},timeoutMs);
    proc.stdout.on('data',b=>{
      stdoutBytes+=b.length;
      if(stdoutBytes>8*1024*1024){tooLarge=true;proc.kill('SIGKILL');return;}
      hash.update(b);
    });
    proc.stderr.on('data',b=>{if(stderr.length<1000)stderr+=b.toString('utf8').slice(0,1000-stderr.length);});
    proc.once('error',e=>{if(!ended){ended=true;clearTimeout(timer);reject(e);}});
    proc.once('close',(code,signal)=>{
      if(ended)return; ended=true;clearTimeout(timer);
      const ns=Number(process.hrtime.bigint()-start);
      resolve({ns,exit_code:code===null?-1:code,signal,stdout_sha256:hash.digest('hex'),stdout_bytes:stdoutBytes,timed_out:timedOut,output_too_large:tooLarge,stderr_excerpt:stderr});
    });
  });
}
function median(values) {
  if(!values.length||values.some(v=>!Number.isSafeInteger(v)||v<=0))throw Error('invalid duration');
  const s=[...values].sort((a,b)=>a-b);
  return s.length%2?s[(s.length-1)/2]:(s[s.length/2-1]+s[s.length/2])/2;
}
const fixed=v=>Number(v.toFixed(6));
export function analyze(receipt) {
  if(receipt?.schema!=='colony.jolt.benchmark.v1')throw Error('unsupported evidence schema');
  if(!Array.isArray(receipt.pairs)||receipt.pairs.length<3)throw Error('at least three paired runs required');
  const base=[],opt=[];
  let success=true,withinPair=true,deterministic=true,first=null;
  for(const [i,p] of receipt.pairs.entries()) {
    if(!['baseline,candidate','candidate,baseline'].includes(p.order))throw Error('invalid execution order at pair '+i);
    for(const name of ['baseline','candidate']) {
      const s=p[name];
      if(!s||!Number.isSafeInteger(s.ns)||s.ns<=0||!/^[0-9a-f]{64}$/.test(s.stdout_sha256)||!Number.isSafeInteger(s.stdout_bytes))throw Error('invalid sample '+i+'/'+name);
      if(s.timed_out!==false||s.exit_code!==0||s.output_too_large!==false)success=false;
      if(name==='baseline')base.push(s.ns);else opt.push(s.ns);
      if(first===null)first=s.stdout_sha256;
      if(s.stdout_sha256!==first)deterministic=false;
    }
    if(p.baseline.stdout_sha256!==p.candidate.stdout_sha256)withinPair=false;
  }
  const b=median(base),o=median(opt),ratio=b/o;
  const fidelity=receipt.expect_exact_output===true&&withinPair&&deterministic;
  const verdict=!success?'execution_failed':!fidelity?'fidelity_unverified':ratio>1.05?'observed_faster':ratio<0.95?'observed_slower':'within_5_percent';
  return {
    pairs:receipt.pairs.length,baseline_median_ms:fixed(b/1e6),candidate_median_ms:fixed(o/1e6),
    speedup_x:fixed(ratio),outputs_match_per_pair:withinPair,deterministic_output:deterministic,
    exact_output_gate:fidelity,all_processes_successful:success,measurements_sha256:sha256(canonical(receipt.pairs)),
    verdict,trust:'self-reported local measurement; receipt integrity is not independent replay or a colony certificate'
  };
}
export function machine() {
  return {platform:platform(),arch:arch(),os_release:release(),cpu:cpus()[0]?.model??'unknown',cpu_cores:cpus().length,system_ram_bytes:totalmem(),node:process.version};
}
