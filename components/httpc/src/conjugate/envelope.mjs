import {Aes128Gcm,CipherSuite,HkdfSha256} from '@hpke/core';
import {DhkemX25519HkdfSha256} from '@hpke/dhkem-x25519';
import {createCipheriv,createDecipheriv,randomBytes,createHash} from 'node:crypto';
import {canonical} from '../seam.mjs';
const hpke=new CipherSuite({kem:new DhkemX25519HkdfSha256(),kdf:new HkdfSha256(),aead:new Aes128Gcm()});
const info=Buffer.from('httpc.conjugate.request.v1'),label=Buffer.from('httpc.conjugate.response.v1');
export const REQUEST_PLAIN=4096,RESPONSE_PLAIN=16384,REQUEST_BYTES=32+REQUEST_PLAIN+16,RESPONSE_BYTES=12+RESPONSE_PLAIN+16;
export const digest=b=>createHash('sha256').update(b).digest();
export const hash=b=>digest(b).toString('hex');
export const generateEnvelopeKey=()=>hpke.kem.generateKeyPair();
function frame(x,size){
  const b=Buffer.from(canonical(x));if(b.length>size-4)throw Error('frame capacity');
  const out=randomBytes(size);out.writeUInt32BE(b.length);b.copy(out,4);return out;
}
function unframe(b,size){
  b=Buffer.from(b);if(b.length!==size)throw Error('frame size');
  const n=b.readUInt32BE();if(n>size-4)throw Error('frame length');
  const raw=new TextDecoder('utf-8',{fatal:true}).decode(b.subarray(4,4+n)),x=JSON.parse(raw);
  if(canonical(x)!==raw)throw Error('noncanonical frame');return x;
}
function responseOpen(key,wire,aad){
  if(wire.length!==RESPONSE_BYTES)throw Error('response size');
  const dec=createDecipheriv('aes-256-gcm',key,wire.subarray(0,12));dec.setAAD(aad);dec.setAuthTag(wire.subarray(-16));
  return unframe(Buffer.concat([dec.update(wire.subarray(12,-16)),dec.final()]),RESPONSE_PLAIN);
}
export async function encapsulate(publicKey,request){
  const ctx=await hpke.createSenderContext({recipientPublicKey:publicKey,info});
  const ct=await ctx.seal(frame(request,REQUEST_PLAIN));
  const wire=Buffer.concat([Buffer.from(ctx.enc),Buffer.from(ct)]),key=Buffer.from(await ctx.export(label,32)),aad=digest(wire);
  let used=false;
  return {wire,open(response){if(used)throw Error('response context consumed');used=true;try{return responseOpen(key,response,aad);}finally{key.fill(0);}}};
}
export async function decapsulate(privateKey,wire){
  if(wire.length!==REQUEST_BYTES)throw Error('request size');
  const ctx=await hpke.createRecipientContext({recipientKey:privateKey,enc:wire.subarray(0,32),info});
  const request=unframe(await ctx.open(wire.subarray(32)),REQUEST_PLAIN);
  const key=Buffer.from(await ctx.export(label,32)),aad=digest(wire);
  let used=false;
  return {request,seal(response){
    if(used)throw Error('response context consumed');used=true;
    try{const nonce=randomBytes(12),enc=createCipheriv('aes-256-gcm',key,nonce);enc.setAAD(aad);
      return Buffer.concat([nonce,enc.update(frame(response,RESPONSE_PLAIN)),enc.final(),enc.getAuthTag()]);
    }finally{key.fill(0);}
  }};
}
export const exportEnvelopePublic=async key=>Buffer.from(await hpke.kem.serializePublicKey(key)).toString('base64url');
export const exportEnvelopePrivate=async key=>Buffer.from(await hpke.kem.serializePrivateKey(key)).toString('base64url');
export const importEnvelopePublic=key=>hpke.kem.deserializePublicKey(Uint8Array.from(Buffer.from(key,'base64url')));
export const importEnvelopePrivate=key=>hpke.kem.deserializePrivateKey(Uint8Array.from(Buffer.from(key,'base64url')));
