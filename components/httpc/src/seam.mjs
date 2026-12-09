import {createHash, generateKeyPairSync, sign, verify, randomBytes} from 'node:crypto';

const reject = message => { throw new Error(message); };
export function canonical(value) {
  if (value === null || typeof value === 'boolean' || typeof value === 'string') return JSON.stringify(value);
  if (typeof value === 'number' && Number.isSafeInteger(value)) return JSON.stringify(value);
  if (Array.isArray(value)) return '[' + value.map(canonical).join(',') + ']';
  if (value && typeof value === 'object' && Object.getPrototypeOf(value) === Object.prototype) {
    return '{' + Object.keys(value).sort().map(key => JSON.stringify(key) + ':' + canonical(value[key])).join(',') + '}';
  }
  return reject('Noncanonical or unsupported value');
}
export const digest = value => createHash('sha256').update(typeof value === 'string' ? value : canonical(value)).digest('hex');
function operation(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) reject('Operation object required');
  const keys=Object.keys(value).sort();
  if (canonical(keys) !== canonical(['amount_minor','operation','resource'])) reject('Unknown or missing operation effect');
  if (!['read','deploy','transfer'].includes(value.operation) ||
      typeof value.resource !== 'string' || value.resource.length < 1 || value.resource.length > 256 ||
      !Number.isSafeInteger(value.amount_minor) || value.amount_minor < 0)
    reject('Invalid operation fields');
  return value;
}
export function decodeExactOperation(raw) {
  if (typeof raw !== 'string' || raw.length > 2048) reject('Invalid raw bytes');
  let parsed;
  try { parsed=JSON.parse(raw); } catch { reject('Malformed raw operation'); }
  operation(parsed);
  if (canonical(parsed) !== raw) reject('Ambiguous or noncanonical raw operation bytes');
  return parsed;
}
function policyCheck(policy) {
  if (!policy || canonical(Object.keys(policy).sort()) !== canonical(['ids','k']) ||
      !Array.isArray(policy.ids) || policy.ids.length < 1 || policy.ids.length > 16 ||
      policy.ids.some(x=>typeof x!=='string'|| !/^[a-zA-Z0-9_-]{1,64}$/.test(x)) ||
      new Set(policy.ids).size !== policy.ids.length ||
      !Number.isInteger(policy.k) || policy.k < 1 || policy.k > policy.ids.length)
    reject('Invalid factor policy');
}
export function makePacket({intent, raw_operation, audience, receiver, policy, expires, nonce=randomBytes(16).toString('hex')}) {
  operation(intent);
  const effect=decodeExactOperation(raw_operation);
  policyCheck(policy);
  if (typeof audience !== 'string' || audience.length < 1 || audience.length > 150 ||
      typeof receiver !== 'string' || receiver.length < 1 || receiver.length > 150 ||
      !/^[a-f0-9]{32}$/.test(nonce) || !Number.isSafeInteger(expires))
    reject('Invalid request envelope');
  return {version:'httpc/0.1-seam-fixture',intent,raw_operation,effect,
    intent_sha256:digest(intent),effect_sha256:digest(effect),raw_sha256:digest(raw_operation),
    audience,receiver,policy,expires,nonce};
}
export function commitment(packet) {
  return Buffer.from('httpc.seam.v0\n'+canonical({
    version:packet.version,intent_sha256:packet.intent_sha256,effect_sha256:packet.effect_sha256,
    raw_sha256:packet.raw_sha256,audience:packet.audience,receiver:packet.receiver,
    policy:packet.policy,expires:packet.expires,nonce:packet.nonce
  }));
}
export function newSoftwareSigner() { return generateKeyPairSync('ed25519'); }
export function attest(packet, signerId, privateKey) {
  return {signer_id:signerId,signature:sign(null,commitment(packet),privateKey).toString('base64url')};
}
export function authorize(packet, approvals, registry, {now=Math.floor(Date.now()/1000),replay=new Set(),expectedAudience,expectedReceiver}={}) {
  // Verify every meaningful field is the original canonical statement.
  if (packet.version !== 'httpc/0.1-seam-fixture') reject('Version mismatch');
  const recomputed=makePacket(packet);
  if (canonical(packet)!==canonical(recomputed)) reject('Altered or unknown packet field');
  if (canonical(packet.intent)!==canonical(packet.effect)) reject('Intent/effect mismatch');
  if (now >= packet.expires || packet.expires-now > 3600) reject('Expired or excessive lifetime');
  if (packet.audience!==expectedAudience || packet.receiver!==expectedReceiver) reject('Recipient binding mismatch');
  if (replay.has(packet.nonce)) reject('Replay');
  if (!Array.isArray(approvals)) reject('Missing approvals');
  let accepted=0; const used=new Set();const signed=commitment(packet);
  for (const item of approvals) {
    if (!item || used.has(item.signer_id)) reject('Duplicate or invalid signer');
    used.add(item.signer_id);
    if (!packet.policy.ids.includes(item.signer_id)) reject('Unregistered signer');
    const publicKey=registry.get(item.signer_id);
    if (!publicKey || !verify(null,signed,publicKey,Buffer.from(String(item.signature),'base64url')))
      reject('Invalid signature');
    accepted++;
  }
  if (accepted<packet.policy.k) reject('Quorum unsatisfied');
  replay.add(packet.nonce);
  return {schema:'httpc.seam.fixture.receipt.v1',status:'accepted',operation_sha256:packet.raw_sha256,
    audience:packet.audience,receiver:packet.receiver,signers:[...used].sort(),note:'local software reference; not a transport or physical witness'};
}
