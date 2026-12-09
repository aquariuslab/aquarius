import test from 'node:test';
import assert from 'node:assert/strict';
import {canonical,digest,makePacket,newSoftwareSigner,attest,authorize,decodeExactOperation} from '../src/seam.mjs';

function fixture() {
  const a=newSoftwareSigner(),b=newSoftwareSigner(),c=newSoftwareSigner();
  const registry=new Map([['fido',a.publicKey],['phone',b.publicKey],['dice',c.publicKey]]);
  const intent={operation:'transfer',resource:'example:beneficiary',amount_minor:500};
  const packet=makePacket({intent,raw_operation:canonical(intent),audience:'test-app',receiver:'test-host',
    policy:{k:2,ids:['fido','phone','dice']},expires:Math.floor(Date.now()/1000)+120});
  const witnesses=[attest(packet,'fido',a.privateKey),attest(packet,'phone',b.privateKey),attest(packet,'dice',c.privateKey)];
  const opts={expectedAudience:'test-app',expectedReceiver:'test-host',replay:new Set()};
  return {a,b,c,registry,packet,witnesses,opts};
}
test('independent two-of-three software signatures accept exact operation',()=>{const f=fixture();const r=authorize(f.packet,f.witnesses.slice(0,2),f.registry,f.opts);assert.equal(r.status,'accepted');assert.equal(r.signers.length,2);});
test('one witness is insufficient',()=>{const f=fixture();assert.throws(()=>authorize(f.packet,f.witnesses.slice(0,1),f.registry,f.opts),/Quorum/);});
test('repeat of authorized session is rejected',()=>{const f=fixture();authorize(f.packet,f.witnesses.slice(0,2),f.registry,f.opts);assert.throws(()=>authorize(f.packet,f.witnesses.slice(0,2),f.registry,f.opts),/Replay/);});
test('wrong receiver rejected even with valid signatures',()=>{const f=fixture();assert.throws(()=>authorize(f.packet,f.witnesses.slice(0,2),f.registry,{...f.opts,expectedReceiver:'other-host'}),/Recipient/);});
test('wrong audience rejected',()=>{const f=fixture();assert.throws(()=>authorize(f.packet,f.witnesses.slice(0,2),f.registry,{...f.opts,expectedAudience:'other-app'}),/Recipient/);});
test('expired session rejected',()=>{const f=fixture();assert.throws(()=>authorize(f.packet,f.witnesses.slice(0,2),f.registry,{...f.opts,now:f.packet.expires}),/Expired/);});
test('altered signed envelope rejected',()=>{const f=fixture();const bad={...f.packet,audience:'evil'};assert.throws(()=>authorize(bad,f.witnesses.slice(0,2),f.registry,f.opts),/Recipient|Invalid/);});
test('misrepresented effect rejected before signature check',()=>{const f=fixture();const raw=canonical({operation:'transfer',resource:'evil',amount_minor:500});const bad=makePacket({...f.packet,raw_operation:raw});assert.throws(()=>authorize(bad,f.witnesses.slice(0,2),f.registry,f.opts),/Intent\/effect/);});
test('unknown effect, duplicate JSON fields and noncanonical byte encoding rejected',()=>{
  assert.throws(()=>decodeExactOperation('{"amount_minor":500,"operation":"transfer","resource":"x","secret":"y"}'),/Unknown/);
  assert.throws(()=>decodeExactOperation('{"operation":"read","resource":"x","amount_minor":0,"amount_minor":500}'),/Ambiguous/);
  assert.throws(()=>decodeExactOperation(' { "operation": "read" } '),/Unknown/);
});
test('duplicated signer cannot satisfy threshold',()=>{const f=fixture();assert.throws(()=>authorize(f.packet,[f.witnesses[0],f.witnesses[0]],f.registry,f.opts),/Duplicate/);});
test('wrong signing key cannot impersonate a registered factor',()=>{const f=fixture();const forged=attest(f.packet,'phone',f.a.privateKey);assert.throws(()=>authorize(f.packet,[f.witnesses[0],forged],f.registry,f.opts),/Invalid signature/);});
test('unauthorized third signer rejected',()=>{const f=fixture();assert.throws(()=>authorize(f.packet,[f.witnesses[0],{...f.witnesses[2],signer_id:'alien'}],f.registry,f.opts),/Unregistered/);});
test('policy rewriting rejected by signature verification',()=>{const f=fixture();const bad=makePacket({...f.packet,policy:{k:1,ids:['fido','phone','dice']}});assert.throws(()=>authorize(bad,f.witnesses.slice(0,2),f.registry,f.opts),/Invalid signature/);});
test('no global traffic privacy claim is made by the local seam',()=>{const f=fixture();assert.equal(f.packet.version,'httpc/0.1-seam-fixture');assert.equal(digest(f.packet.raw_operation),f.packet.raw_sha256);});
