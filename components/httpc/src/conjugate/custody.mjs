import {createServer} from 'node:http';
import {writeFileSync,mkdirSync} from 'node:fs';
import {join} from 'node:path';
import {canonical} from '../seam.mjs';
import {tree,verifyProof} from './merkle.mjs';
import {encapsulate,decapsulate,hash,REQUEST_BYTES,RESPONSE_BYTES} from './envelope.mjs';
import {verifyTicket,intentHash} from './ticket.mjs';
import {geometryForBytes} from '../product/torsion.mjs';
const E=x=>Buffer.from(canonical(x));
const eq=(x,y)=>canonical(x)===canonical(y);
const fail=s=>{throw Error(s);};
const WAIT=10000;
export function resourceManifest(resources){
  const sorted=[...resources].sort((a,b)=>a.path<b.path?-1:a.path>b.path?1:0);
  if(new Set(sorted.map(x=>x.path)).size!==sorted.length||sorted.some(x=>!/^\/[a-zA-Z0-9._/-]{1,200}$/.test(x.path)||typeof x.content!=='string'||Buffer.byteLength(x.content)>8000||typeof x.type!=='string'))fail('invalid resources');
  const leaves=sorted.map(x=>({path:x.path,type:x.type,sha256:hash(Buffer.from(x.content))}));
  const t=tree(leaves),byPath=new Map(sorted.map((x,i)=>[x.path,{...x,proof:t.proof(i)}]));
  return {root:t.root,count:t.count,get:path=>byPath.get(path)};
}
// Binary operation: version, method, path length (u16), ASCII path.
// The independently written decoder is the only gateway routing source.
export function encodeRead(path){
  if(typeof path!=='string'||!/^\/[a-zA-Z0-9._/-]{1,200}$/.test(path))fail('invalid path');
  const p=Buffer.from(path,'ascii'),b=Buffer.alloc(4+p.length);
  b[0]=1;b[1]=1;b.writeUInt16BE(p.length,2);p.copy(b,4);return b;
}
export function decodeRead(b){
  if(!Buffer.isBuffer(b)||b.length<6||b[0]!==1||b[1]!==1||b[2]*256+b[3]!==b.length-4||b.length>205)fail('invalid operation');
  if(b[4]!==47||b.subarray(5).some(c=>!(c>=48&&c<=57||c>=65&&c<=90||c>=97&&c<=122||[45,46,47,95].includes(c))))fail('invalid path bytes');
  return {method:'GET',path:b.subarray(4).toString('ascii')};
}
export function readIntent(scope,manifest,path){
  const b=encodeRead(path);
  return {schema:'httpc.custody.read.v1',audience:scope.audience,epoch:scope.epoch,scope:scope.id,root:manifest.root,
    method:'GET',path,operation_sha256:hash(b),mirror_sha256:hash(E(geometryForBytes(b)))};
}
export function readRequest(intent,ticket){return {intent,ticket,operation:encodeRead(intent.path).toString('base64url')};}
export function validateRead(intent,scope,manifest,encoded){
  if(typeof encoded!=='string'||!/^[a-zA-Z0-9_-]+$/.test(encoded))fail('invalid operation encoding');
  const b=Buffer.from(encoded,'base64url');
  if(b.toString('base64url')!==encoded)fail('ambiguous operation');
  const effect=decodeRead(b);
  if(intent?.method!==effect.method||intent?.path!==effect.path||!eq(intent,readIntent(scope,manifest,effect.path))||
     intent.operation_sha256!==hash(b)||intent.mirror_sha256!==hash(E(geometryForBytes(b)))||!scope.paths.includes(effect.path))fail('read seam');
  return effect;
}
export function verifyRead(intent,manifest,response){
  if(intent.root!==manifest.root||!response||response.status!==200||response.intent_sha256!==intentHash(intent)||typeof response.content!=='string'||
    !response.proof||response.proof.value?.path!==intent.path||response.proof.value?.sha256!==hash(Buffer.from(response.content))||
    !verifyProof(manifest.root,manifest.count,response.proof))fail('content proof rejected');
  return {content:response.content,type:response.proof.value.type};
}
async function collect(req,max){
  const parts=[];let n=0;for await(const b of req){n+=b.length;if(n>max)fail('body limit');parts.push(b);}return Buffer.concat(parts);
}
function service(handler){const s=createServer({requestTimeout:WAIT,headersTimeout:WAIT,maxHeaderSize:8192},async(req,res)=>{
  try{await handler(req,res);}catch{if(!res.headersSent){res.writeHead(400,{'connection':'close','content-length':0});res.end();}else res.destroy();}
});s.maxConnections=64;s.setTimeout(WAIT,socket=>socket.destroy());return s;}
function reply(res,b,type='application/octet-stream'){res.writeHead(200,{'content-type':type,'content-length':b.length,'cache-control':'no-store','connection':'close'});res.end(b);}
function route(req,path){if(req.method!=='POST'||req.url!==path||['forwarded','x-forwarded-for','x-real-ip','via'].some(k=>k in req.headers))fail('invalid route');}
export function issuerService(issuer,observe=()=>{}){return service(async(req,res)=>{
  route(req,'/issue');const raw=await collect(req,4096),r=JSON.parse(raw);if(!E(r).equals(raw))fail('canonical issue');
  observe({holder:r.body?.holder,blinded:r.body?.blinded});
  reply(res,E(await issuer.issue(r)),'application/json');
});}
export function gatewayService({privateKey,scope,manifest,replayDir,observe=()=>{}}){
  mkdirSync(replayDir,{recursive:true,mode:0o700});
  return service(async(req,res)=>{
    route(req,'/conjugate');const wire=await collect(req,REQUEST_BYTES),opened=await decapsulate(privateKey,wire);
    let response;
    try{
      const {intent,ticket,operation}=opened.request;
      if(!eq(Object.keys(opened.request).sort(),['intent','operation','ticket']))fail('request shape');
      const effect=validateRead(intent,scope,manifest,operation);
      const nonce=await verifyTicket(scope.publicKey,scope,intent,ticket);
      writeFileSync(join(replayDir,nonce),'spent',{flag:'wx',mode:0o600,flush:true});
      observe({peer:req.socket.remoteAddress,path:intent.path,nonce});
      const item=manifest.get(effect.path);if(!item)fail('not found');
      response={status:200,intent_sha256:intentHash(intent),content:item.content,proof:item.proof};
    }catch{response={status:403};}
    reply(res,opened.seal(response));
  });
}
export function relayService(gateway,observe=()=>{}){
  const target=new URL(gateway);
  if(!['http:','https:'].includes(target.protocol)||target.pathname!=='/conjugate'||target.username||target.password)fail('invalid fixed gateway');
  return service(async(req,res)=>{
    route(req,'/conjugate');const wire=await collect(req,REQUEST_BYTES);if(wire.length!==REQUEST_BYTES)fail('size');
    observe({peer:req.socket.remoteAddress,bytes:wire.length,wire_sha256:hash(wire)});
    const upstream=await fetch(target,{method:'POST',body:wire,headers:{'content-type':'application/octet-stream'},redirect:'error',signal:AbortSignal.timeout(WAIT)});
    if(upstream.status!==200||Number(upstream.headers.get('content-length'))!==RESPONSE_BYTES)fail('upstream refused');
    const data=Buffer.from(await upstream.arrayBuffer());if(data.length!==RESPONSE_BYTES)fail('upstream size');reply(res,data);
  });
}
export async function post(url,body,type='application/octet-stream'){
  const res=await fetch(url,{method:'POST',body,headers:{'content-type':type},redirect:'error',signal:AbortSignal.timeout(WAIT)});
  if(res.status!==200)fail('request rejected '+res.status);
  return Buffer.from(await res.arrayBuffer());
}
export async function custodyRead({relay,publicKey,intent,ticket,manifest}){
  const ctx=await encapsulate(publicKey,readRequest(intent,ticket));
  const response=ctx.open(await post(relay,ctx.wire));return verifyRead(intent,manifest,response);
}
