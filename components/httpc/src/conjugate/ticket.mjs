import {RSABSSA} from '@cloudflare/blindrsa-ts';
import {createHash,randomBytes,sign,verify,createPublicKey,KeyObject} from 'node:crypto';
import {readFileSync,writeFileSync,renameSync,existsSync,openSync,closeSync,fsyncSync} from 'node:fs';
import {dirname} from 'node:path';
import {tree,verifyProof} from './merkle.mjs';
import {canonical} from '../seam.mjs';
const suite=RSABSSA.SHA384.PSS.Randomized();
const B=b=>Buffer.from(b).toString('base64url');
function U(s){if(typeof s!=='string'||!/^[A-Za-z0-9_-]+$/.test(s))throw Error('bad encoding');const b=Buffer.from(s,'base64url');if(B(b)!==s)throw Error('bad encoding');return b;}
const H=b=>createHash('sha256').update(b).digest('hex');
const E=x=>Buffer.from(canonical(x));
const eq=(x,y)=>canonical(x)===canonical(y);
export async function issuerKey(){return suite.generateKey({publicExponent:Uint8Array.of(1,0,1),modulusLength:2048});}
export function publicFingerprint(k){return H((k.type==='public'?k:createPublicKey(k)).export({type:'spki',format:'der'}));}
export function intentHash(intent){return H(E(intent));}
export async function prepareTicket(publicKey,scope,intent){
  const message={domain:'httpc.ticket.v1',audience:scope.audience,epoch:scope.epoch,scope:scope.id,
    expires:scope.expires,nonce:randomBytes(32).toString('hex'),intent_sha256:intentHash(intent)};
  const prepared=suite.prepare(E(message)),{blindedMsg,inv}=await suite.blind(publicKey,prepared);
  let used=false;
  return {blinded:B(blindedMsg),async finalize(blindSignature){
    if(used)throw Error('already finalized');used=true;
    const signature=await suite.finalize(publicKey,prepared,U(blindSignature),inv);
    return {prepared:B(prepared),signature:B(signature)};
  }};
}
export function issuanceStatement(holder,scope,blinded){
  return {domain:'httpc.issue.v1',holder,scope:scope.id,audience:scope.audience,epoch:scope.epoch,blinded};
}
export function approveIssuance(holder,scope,blinded,key){
  const body=issuanceStatement(holder,scope,blinded);
  return {body,signature:B(sign(null,E(body),key))};
}
const rsaFingerprint=k=>H(KeyObject.from(k).export({type:'spki',format:'der'}));
export function policyCommitment(quotient){
  const t=tree(quotient.table);return {root:t.root,count:t.count};
}
export function verifyIssuanceReceipt(pin,issuerKey,approval,response,expectedCoordinate,action){
  const r=response.receipt;
  if(!r||!verify(null,E(r.body),issuerKey,U(r.signature)))throw Error('issuance receipt signature');
  const b=r.body;
  if(!eq(Object.keys(b).sort(),['action','blind_signature_sha256','domain','from','issue_sha256','policy_root','proof','to'])||
     b.domain!=='httpc.issue.transition.v1'||b.policy_root!==pin.root||b.from!==expectedCoordinate||b.action!==action||
     b.issue_sha256!==H(E(approval.body))||b.blind_signature_sha256!==H(U(response.signature))||
     b.proof.index!==b.from||!verifyProof(pin.root,pin.count,b.proof)||
     !eq(b.proof.value[action],[2,b.to]))throw Error('issuance transition proof');
  return b.to;
}
export function createIssuer({scopes,holders,quotient,receiptKey,statePath}){
  const t=tree(quotient.table);
  if(!receiptKey)throw Error('issuer receipt key required');
  if(new Set(scopes.map(s=>s.id)).size!==scopes.length||new Set(scopes.map(s=>s.index)).size!==scopes.length||
     new Set(scopes.map(s=>rsaFingerprint(s.publicKey))).size!==scopes.length||
     scopes.some(s=>!Number.isInteger(s.index)||s.index<0||s.index>3||s.publicKey.algorithm.modulusLength!==2048||rsaFingerprint(s.publicKey)!==H(createPublicKey(KeyObject.from(s.privateKey)).export({type:'spki',format:'der'}))))throw Error('invalid scope key roster');
  if(new Set(holders.map(h=>h.id)).size!==holders.length||holders.some(h=>!Number.isInteger(quotient.projection[h.state])))throw Error('invalid holders');
  const records=new Map(holders.map(h=>[h.id,{key:h.publicKey,q:quotient.projection[h.state],seen:new Set()}]));
  const byId=new Map(scopes.map(s=>[s.id,s]));
  const config=H(E({root:t.root,issuer:publicFingerprint(receiptKey),scopes:scopes.map(s=>({id:s.id,index:s.index,epoch:s.epoch,expires:s.expires,audience:s.audience,key:rsaFingerprint(s.publicKey)})),holders:holders.map(h=>({id:h.id,key:publicFingerprint(h.publicKey),state:h.state}))}));
  function snapshot(){
    return {config,holders:[...records].map(([id,h])=>({id,q:h.q,seen:[...h.seen]}))};
  }
  function persist(){
    if(!statePath)return;
    const tmp=statePath+'.'+randomBytes(8).toString('hex')+'.tmp';
    writeFileSync(tmp,E(snapshot()),{flag:'wx',mode:0o600,flush:true});
    renameSync(tmp,statePath);
    const fd=openSync(dirname(statePath),'r');try{fsyncSync(fd);}finally{closeSync(fd);}
  }
  if(statePath&&existsSync(statePath)){
    const saved=JSON.parse(readFileSync(statePath,'utf8'));
    if(saved.config!==config||saved.holders.length!==records.size||new Set(saved.holders.map(h=>h.id)).size!==records.size)throw Error('issuer state configuration mismatch');
    for(const h of saved.holders){const record=records.get(h.id);if(!record||!Number.isInteger(h.q)||!quotient.table[h.q]||!Array.isArray(h.seen)||h.seen.length>64||h.seen.some(x=>typeof x!=='string'||!/^[a-f0-9]{64}$/.test(x)))throw Error('issuer state invalid');record.q=h.q;record.seen=new Set(h.seen);}
  }else persist();
  let failed=false;
  function save(){try{persist();}catch(e){failed=true;throw e;}}
  return {async issue(request){
    if(failed)throw Error('issuer state unavailable');
    const {body,signature}=request,scope=byId.get(body.scope),holder=records.get(body.holder);
    if(!scope||!holder||scope.expires<=Math.floor(Date.now()/1000)||!eq(body,issuanceStatement(body.holder,scope,body.blinded))||
       !verify(null,E(body),holder.key,U(signature)))throw Error('issuer authority denied');
    const blind=U(body.blinded);if(blind.length!==256)throw Error('blinded size');
    const digest=H(blind);
    if(holder.seen.has(digest))throw Error('issuer replay');
    const from=holder.q,action=4+scope.index,[decision,next]=quotient.table[from][action];
    if(decision!==2)throw Error('issuer quota or scope denied');
    holder.q=next;holder.seen.add(digest);save();
    const blindSignature=await suite.blindSign(scope.privateKey,Uint8Array.from(blind));
    const receiptBody={domain:'httpc.issue.transition.v1',policy_root:t.root,issue_sha256:H(E(body)),blind_signature_sha256:H(Buffer.from(blindSignature)),from,to:next,action,proof:t.proof(from)};
    return {signature:B(blindSignature),receipt:{body:receiptBody,signature:B(sign(null,E(receiptBody),receiptKey))}};
  },transition(id,action){
    if(failed)throw Error('issuer state unavailable');
    const h=records.get(id);if(!h||!Number.isInteger(action)||action<0||action>3)throw Error('invalid administrative transition');
    const [out,next]=quotient.table[h.q][action];h.q=next;save();return out;
  }};
}
export async function verifyTicket(publicKey,scope,intent,ticket){
  if(!ticket||!eq(Object.keys(ticket).sort(),['prepared','signature']))throw Error('ticket shape');
  const prepared=U(ticket.prepared),signature=U(ticket.signature);
  if(prepared.length<33||prepared.length>2048||signature.length!==256)throw Error('ticket size');
  if(!await suite.verify(publicKey,Uint8Array.from(signature),Uint8Array.from(prepared)))throw Error('ticket signature');
  const raw=prepared.subarray(32),message=JSON.parse(raw);
  if(!E(message).equals(raw)||!eq(message,{domain:'httpc.ticket.v1',audience:scope.audience,epoch:scope.epoch,scope:scope.id,
    expires:scope.expires,nonce:message.nonce,intent_sha256:intentHash(intent)})||
    !/^[a-f0-9]{64}$/.test(message.nonce)||scope.expires<=Math.floor(Date.now()/1000))throw Error('ticket context');
  return message.nonce;
}
