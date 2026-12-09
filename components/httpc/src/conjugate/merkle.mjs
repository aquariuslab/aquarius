import {createHash} from 'node:crypto';
import {canonical} from '../seam.mjs';
const H=(...parts)=>createHash('sha256').update(Buffer.concat(parts)).digest();
const leaf=v=>H(Buffer.from([0]),Buffer.from(canonical(v)));
const node=(a,b)=>H(Buffer.from([1]),a,b);
const hex=b=>b.toString('hex');
export function tree(values){
  if(!Array.isArray(values)||!values.length||values.length>65536)throw Error('invalid tree');
  let n=1;while(n<values.length)n*=2;
  const levels=[Array.from({length:n},(_,i)=>i<values.length?leaf({index:i,value:values[i]}):leaf({index:i,padding:true}))];
  while(levels.at(-1).length>1){
    const x=levels.at(-1),y=[];for(let i=0;i<x.length;i+=2)y.push(node(x[i],x[i+1]));levels.push(y);
  }
  return {root:hex(levels.at(-1)[0]),count:values.length,proof(i){
    if(!Number.isInteger(i)||i<0||i>=values.length)throw Error('invalid leaf');
    const siblings=[];let j=i;for(let k=0;k<levels.length-1;k++){siblings.push(hex(levels[k][j^1]));j>>=1;}
    return {index:i,value:values[i],siblings};
  }};
}
export function verifyProof(root,count,p){
  if(!/^[a-f0-9]{64}$/.test(root)||!Number.isInteger(count)||count<1||count>65536||!p||!Number.isInteger(p.index)||p.index<0||p.index>=count||!Array.isArray(p.siblings)||p.siblings.length!==Math.ceil(Math.log2(count)))return false;
  let h=leaf({index:p.index,value:p.value}),i=p.index;
  for(const sibling of p.siblings){if(typeof sibling!=='string'||!/^[a-f0-9]{64}$/.test(sibling))return false;const b=Buffer.from(sibling,'hex');h=i&1?node(b,h):node(h,b);i>>=1;}
  return hex(h)===root;
}
