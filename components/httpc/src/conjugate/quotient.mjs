// A0: preserve every output and commute with every allowed transition.
import {createHash} from 'node:crypto';
import {canonical} from '../seam.mjs';
const hash=x=>createHash('sha256').update(canonical(x)).digest('hex');
export const ACTIONS=['activate','suspend','resume','revoke','issue:0','issue:1','issue:2','issue:3'];
export const LIMIT=64, MASKS=16, STATES=4*(LIMIT+1)*MASKS;
export function state(phase,quota,mask){return (phase*(LIMIT+1)+quota)*MASKS+mask;}
export function unpack(s){const mask=s%MASKS,q=Math.floor(s/MASKS);return [Math.floor(q/(LIMIT+1)),q%(LIMIT+1),mask];}
export function step(s,a){
  let [p,q,m]=unpack(s),out=0;
  if(a===0&&p===0){p=1;out=2;}
  else if(a===1&&p===1){p=2;out=2;}
  else if(a===2&&p===2){p=1;out=2;}
  else if(a===3&&p!==3){p=3;out=2;}
  else if(a>=4&&a<8&&p===1&&q>0&&(m&(1<<(a-4)))){q--;out=2;}
  return [out,state(p,q,m)];
}
export function compile(n,actions,transition){
  let classes=new Int32Array(n),rounds=0;
  for(;;){
    const groups=new Map(),next=new Int32Array(n);
    for(let s=0;s<n;s++){
      const key=[classes[s]];
      for(let a=0;a<actions;a++){const [o,t]=transition(s,a);key.push(o,classes[t]);}
      const k=key.join(',');if(!groups.has(k))groups.set(k,groups.size);next[s]=groups.get(k);
    }
    rounds++;
    if(next.every((v,i)=>v===classes[i])){
      const table=Array.from({length:groups.size},()=>null);
      for(let s=0;s<n;s++)if(table[classes[s]]===null)table[classes[s]]=Array.from({length:actions},(_,a)=>{const [o,t]=transition(s,a);return [o,classes[t]];});
      return {projection:Array.from(classes),table,rounds};
    }
    classes=next;
  }
}
// Independent complete checker. Also checks coarseness by propagating
// distinguishability of the quotient with a separate refinement algorithm.
export function check(n,actions,transition,certificate){
  const {projection:p,table:T}=certificate;
  if(p.length!==n||T.length<1||T.length>n||p.some(x=>!Number.isInteger(x)||x<0||x>=T.length)||new Set(p).size!==T.length)throw Error('invalid quotient');
  if(T.some(row=>!Array.isArray(row)||row.length!==actions||row.some(v=>!Array.isArray(v)||v.length!==2||![0,2].includes(v[0])||!Number.isInteger(v[1])||v[1]<0||v[1]>=T.length)))throw Error('invalid quotient table');
  let edges=0;
  for(let s=0;s<n;s++)for(let a=0;a<actions;a++){
    const [o,t]=transition(s,a),r=T[p[s]][a];
    if(r[0]!==o||r[1]!==p[t])throw Error('quotient transition mismatch');
    edges++;
  }
  // Independently refine quotient blocks by per-action output and successors.
  // A fixed point with singleton blocks establishes no further merge.
  let blocks=[Array.from({length:T.length},(_,i)=>i)],rounds=0;
  for(;;){
    const cls=new Int32Array(T.length);blocks.forEach((b,i)=>b.forEach(s=>cls[s]=i));
    const next=[];
    for(const b of blocks){
      const groups=new Map();
      for(const s of b){
        const k=T[s].map(([o,t])=>o+':'+cls[t]).join('|');
        if(!groups.has(k))groups.set(k,[]);groups.get(k).push(s);
      }
      next.push(...groups.values());
    }
    rounds++;
    if(next.length===blocks.length){
      if(next.length!==T.length)throw Error('quotient is not minimal');
      break;
    }
    blocks=next;
  }
  return {states:n,classes:T.length,edges,refinement_rounds:rounds,root:hash({projection:p,table:T})};
}
export function policy(){
  const c=compile(STATES,ACTIONS.length,step),evidence=check(STATES,ACTIONS.length,step,c);
  return {...c,evidence};
}
