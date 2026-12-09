import {createHash} from 'node:crypto';
export const sha = b => createHash('sha256').update(b).digest('hex');
const fail = s => {throw new Error(s);};
const int = (x,lo,hi) => Number.isInteger(x)&&x>=lo&&x<=hi;
export const MAX_REGISTERS=64, MAX_GATES=4096;
export function encode(p) {
  if(!p || Object.keys(p).sort().join(',')!=='gates,state' || !Array.isArray(p.state)||!Array.isArray(p.gates) ||
    !int(p.state.length,3,MAX_REGISTERS)||!int(p.gates.length,0,MAX_GATES)||!p.state.every(x=>int(x,0,11))) fail('invalid program');
  const n=p.state.length;
  const b=Buffer.alloc(4+n+4*p.gates.length);
  b[0]=1;b[1]=n;b.writeUInt16BE(p.gates.length,2);
  p.state.forEach((x,i)=>b[4+i]=x);
  p.gates.forEach((g,i)=>{
    if(!Array.isArray(g)||g.length!==4||!g.slice(0,3).every(x=>int(x,0,n-1))||new Set(g.slice(0,3)).size!==3||!int(g[3],0,11)) fail('invalid gate');
    g.forEach((x,j)=>b[4+n+4*i+j]=x);
  });
  return b;
}
// Independent binary decoder, with exact framing. No call to the encoder.
export function decode(b) {
  if(!Buffer.isBuffer(b)||b.length<7||b[0]!==1) fail('invalid wire program');
  const n=b[1], m=b[2]*256+b[3];
  if(n<3||n>64||m>4096||b.length!==4+n+4*m) fail('invalid wire length');
  const state=Array.from(b.subarray(4,4+n)); if(state.some(x=>x>11)) fail('invalid wire state');
  const gates=[];
  for(let off=4+n;off<b.length;off+=4){
    const c=b[off],a=b[off+1],d=b[off+2],v=b[off+3];
    if(c>=n||a>=n||d>=n||c===a||c===d||a===d||v>11) fail('invalid wire gate');
    gates.push([c,a,d,v]);
  }
  return {state,gates};
}
// A14 involution: consecutive identical controlled swaps cancel.
// Normalize the order of the two exchange wires before contraction.
export function contract(gates){
  const out=[];
  for(const [c,a,b,v] of gates){
    const g=[c,Math.min(a,b),Math.max(a,b),v],last=out.at(-1);
    if(last&&last.every((x,i)=>x===g[i])) out.pop(); else out.push(g);
  }
  return out;
}
export function execute(p){
  const s=Uint8Array.from(p.state), gates=contract(p.gates);
  for(const [c,a,b,v] of gates) if(s[c]===v){const x=s[a];s[a]=s[b];s[b]=x;}
  return {output:Array.from(s),original_gates:p.gates.length,executed_gates:gates.length};
}
// A0 CRT split and A18 cross-form-factor: verify on independent residue rails,
// in reverse on the original uncontracted program. Each controlled swap is its own inverse.
export function inverseVerify(p,output){
  if(!Array.isArray(output)||output.length!==p.state.length||!output.every(x=>int(x,0,11))) return false;
  const trit=output.map(x=>x%3),quart=output.map(x=>x%4);
  for(let i=p.gates.length-1;i>=0;i--){
    const [c,a,b,v]=p.gates[i];
    if(trit[c]===v%3&&quart[c]===v%4){
      [trit[a],trit[b]]=[trit[b],trit[a]];
      [quart[a],quart[b]]=[quart[b],quart[a]];
    }
  }
  return p.state.every((x,i)=>(4*trit[i]+9*quart[i])%12===x);
}
