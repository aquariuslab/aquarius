import https from 'node:https';
import http from 'node:http';
import tls from 'node:tls';
import net from 'node:net';
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {join} from 'node:path';
import {createPublicKey} from 'node:crypto';
import {canonical} from '../seam.mjs';
import {validateTrust,issueReceipt} from './protocol.mjs';
const LIMIT=256*1024, WAIT=15000;
const error=s=>new Error(s);
function options(c){
  return {key:readFileSync(c.key),cert:readFileSync(c.cert),minVersion:'TLSv1.3'};
}
function send(res,status,payload){
  const b=canonical(payload);res.writeHead(status,{'content-type':'application/json','content-length':Buffer.byteLength(b),'cache-control':'no-store','connection':'close'});res.end(b);
}
async function readBody(req){
  const chunks=[];let n=0;
  for await(const chunk of req){n+=chunk.length;if(n>LIMIT)throw error('body limit');chunks.push(chunk);}
  const text=new TextDecoder('utf-8',{fatal:true}).decode(Buffer.concat(chunks));
  const p=JSON.parse(text);if(canonical(p)!==text)throw error('noncanonical request');
  return p;
}
export function createGateway(c,{onRequest=()=>{}}={}){
  const trust=validateTrust(c.trust),privateKey=readFileSync(c.receipt_key);
  if(!createPublicKey(privateKey).export({type:'spki',format:'der'}).equals(createPublicKey(trust.receipt_public_key).export({type:'spki',format:'der'})))throw error('receipt key mismatch');
  mkdirSync(c.replay_dir,{recursive:true,mode:0o700});
  const claimNonce=n=>writeFileSync(join(c.replay_dir,n),String(Date.now()),{flag:'wx',mode:0o600,flush:true});
  const s=https.createServer({...options(c),requestTimeout:WAIT,headersTimeout:WAIT,maxHeaderSize:8192},async(req,res)=>{
    if(req.method!=='POST'||req.url!=='/v1/compute'||req.headers['content-type']!=='application/json'||
      ['forwarded','x-forwarded-for','x-real-ip','via'].some(k=>k in req.headers)){
      send(res,400,{error:'invalid request route'});return;
    }
    try{
      onRequest({peer:req.socket.remoteAddress,tls:req.socket.getProtocol(),forwarded:false});
      const r=await readBody(req);
      send(res,200,issueReceipt(r,trust,privateKey,claimNonce));
    }catch(e){if(!res.destroyed&&!res.headersSent)send(res,e.code==='EEXIST'?409:403,{error:e.code==='EEXIST'?'replay':'request rejected'});}
  });
  s.maxConnections=128;s.setTimeout(WAIT,socket=>socket.destroy());
  return s;
}
export function createRelay(c,{onConnect=()=>{}}={}){
  if(!Number.isInteger(c.gateway_port)||c.gateway_port<1||c.gateway_port>65535)throw error('invalid fixed gateway port');
  const s=https.createServer({...options(c),requestTimeout:WAIT,headersTimeout:WAIT,maxHeaderSize:8192},(_req,res)=>send(res,405,{error:'CONNECT required'}));
  s.maxConnections=128;s.setTimeout(WAIT,socket=>socket.destroy());
  s.on('connect',(req,client,head)=>{
    if(req.url!==c.route||head.length){client.end('HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n');return;}
    onConnect({peer:client.remoteAddress,route:req.url,tls:client.getProtocol()});
    const upstream=net.connect({host:c.gateway_host,port:c.gateway_port,...(c.source_address?{localAddress:c.source_address}:{})});
    let established=false,bytes=0;
    const timer=setTimeout(()=>{client.destroy();upstream.destroy();},WAIT);timer.unref();
    const stop=()=>{clearTimeout(timer);client.destroy();upstream.destroy();};
    client.on('error',stop);upstream.on('error',()=>{if(!established&&!client.destroyed)client.end('HTTP/1.1 502 Bad Gateway\r\n\r\n');else stop();});
    client.on('close',stop);upstream.on('close',stop);
    client.setTimeout(WAIT,stop);upstream.setTimeout(WAIT,stop);
    upstream.on('connect',()=>{
      established=true;client.write('HTTP/1.1 200 Connection Established\r\n\r\n');
      for(const stream of [client,upstream])stream.on('data',b=>{bytes+=b.length;if(bytes>4*LIMIT)stop();});
      client.pipe(upstream);upstream.pipe(client);
    });
  });
  return s;
}
export async function submit(c,request){
  const raw=canonical(request);if(Buffer.byteLength(raw)>LIMIT)throw error('request too large');
  const outer=await new Promise((resolve,reject)=>{
    const r=https.request({hostname:c.relay_host,port:c.relay_port,servername:c.relay_name,ca:readFileSync(c.relay_ca),
      minVersion:'TLSv1.3',method:'CONNECT',path:c.route,agent:false});
    r.setTimeout(WAIT,()=>r.destroy(error('relay timeout')));r.on('error',reject);
    r.on('connect',(res,socket,head)=>{if(res.statusCode!==200||head.length){socket.destroy();reject(error('relay refused'));}else resolve(socket);});r.end();
  });
  let inner;
  try{
    inner=await new Promise((resolve,reject)=>{
      const s=tls.connect({socket:outer,servername:c.gateway_name,ca:readFileSync(c.gateway_ca),minVersion:'TLSv1.3',rejectUnauthorized:true},()=>resolve(s));
      s.setTimeout(WAIT,()=>s.destroy(error('gateway timeout')));s.on('error',reject);
    });
    return await new Promise((resolve,reject)=>{
      const agent=new http.Agent({keepAlive:false,maxSockets:1});agent.createConnection=()=>inner;
      const r=http.request({host:c.gateway_name,path:'/v1/compute',method:'POST',agent,
        headers:{'content-type':'application/json','content-length':Buffer.byteLength(raw),'connection':'close'}},async res=>{
        try{const b=await readBody(res);resolve({status:res.statusCode,payload:b});}catch(e){reject(e);}finally{agent.destroy();}
      });
      r.on('error',reject);r.setTimeout(WAIT,()=>r.destroy(error('response timeout')));r.end(raw);
    });
  }finally{inner?.destroy();outer.destroy();}
}
