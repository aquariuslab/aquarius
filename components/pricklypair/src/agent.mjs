/** pricklypair agent-delegation prototype.
 * An approved physical-checkpoint session binds a finite policy to an agent's
 * Ed25519 public key. All later requests need fresh operation-bound signatures.
 * This is authorization evidence, NOT an external-service login or vault export.
 */
import { createPublicKey, verify as cryptoVerify, sign as cryptoSign, createPrivateKey, generateKeyPairSync, randomBytes } from 'node:crypto';
import { readFileSync, writeFileSync, chmodSync } from 'node:fs';
import { random, now, b64, unb64, canonical, digest, world, createSession } from './store.mjs';

const PREFIX = Buffer.from('302a300506032b6570032100', 'hex');
export function edPublic(spki) {
  if (typeof spki !== 'string' || !/^[a-zA-Z0-9_-]+$/.test(spki)) throw Error('Invalid agent public key');
  const raw = unb64(spki);
  if (raw.length !== 44 || !raw.subarray(0, 12).equals(PREFIX)) throw Error('Expected Ed25519 SPKI public key');
  const key = createPublicKey({ key: raw, format: 'der', type: 'spki' });
  if (key.asymmetricKeyType !== 'ed25519') throw Error('Ed25519 required');
  return key;
}
export function makeAgentKey(file) {
  const { publicKey, privateKey } = generateKeyPairSync('ed25519');
  const spki = b64(publicKey.export({ format: 'der', type: 'spki' }));
  const pem = privateKey.export({ format: 'pem', type: 'pkcs8' });
  writeFileSync(file, pem, { mode: 0o600, flag: 'wx' });
  chmodSync(file, 0o600);
  writeFileSync(file + '.pub', spki + '\n', { flag: 'wx', mode: 0o644 });
  return { key_file: file, public_key: spki, public_file: file + '.pub' };
}
export function readAgentKey(file) {
  const pem = readFileSync(file);
  const privateKey = createPrivateKey(pem);
  if (privateKey.asymmetricKeyType !== 'ed25519') throw Error('Ed25519 key required');
  const spki = b64(createPublicKey(privateKey).export({ format: 'der', type: 'spki' }));
  return { privateKey, public_key: spki };
}
export function signAgent(key, payload) {
  return b64(cryptoSign(null, Buffer.from(canonical(payload)), key));
}
export function checkAgent(spki, payload, signature) {
  if (typeof signature !== 'string' || !/^[a-zA-Z0-9_-]+$/.test(signature)) return false;
  const decoded = unb64(signature);
  if (decoded.length !== 64 || b64(decoded) !== signature) return false;
  return cryptoVerify(null, Buffer.from(canonical(payload)), edPublic(spki), decoded);
}
const isObject = x => !!x && typeof x === 'object' && !Array.isArray(x);
const exactKeys = (obj, set) => Object.keys(obj).length === set.length &&
  set.every(x => Object.prototype.hasOwnProperty.call(obj, x));
const tokenString = (s, max=256) => typeof s === 'string' && s.length>0 && s.length<=max;
const timeNumber = n => Number.isSafeInteger(n) && n >= 0;
const listOfStrings = x => Array.isArray(x) && x.length >= 1 && x.length <= 64 &&
   x.every(v => tokenString(v, 200)) && new Set(x).size === x.length;

export function checkRules(rule, depth = 0) {
  if (!isObject(rule) || Object.keys(rule).length !== 1 || depth > 12) throw Error('Invalid delegation rule');
  const [type, x] = Object.entries(rule)[0];
  if (type === 'all' || type === 'any') {
    if (!Array.isArray(x) || !x.length || x.length > 48) throw Error('Invalid rule branches');
    x.forEach(y => checkRules(y, depth+1));
  } else if (type === 'at_least') {
    if (!isObject(x) || !exactKeys(x, ['k','of']) || !Array.isArray(x.of) ||
        x.of.length > 48 || !x.of.length || !Number.isInteger(x.k) ||
        x.k < 1 || x.k > x.of.length) throw Error('Invalid rule threshold');
    x.of.forEach(y => checkRules(y, depth+1));
  } else if (['operation_in','audience_in','environment_in'].includes(type)) {
    if (!listOfStrings(x)) throw Error('Invalid allowlist');
  } else if (type === 'resource_prefix') {
    if (!tokenString(x, 500)) throw Error('Invalid resource prefix');
  } else if (['amount_lte','time_after','time_before'].includes(type)) {
    if (!timeNumber(x)) throw Error('Invalid numerical limit');
  } else {
    throw Error('Unsupported condition: ' + type);
  }
  return rule;
}
export function matches(rule, operation, at = now()) {
  checkRules(rule);
  function evaluate(node) {
    const [type,x] = Object.entries(node)[0];
    switch(type) {
      case 'all': return x.every(evaluate);
      case 'any': return x.some(evaluate);
      case 'at_least': return x.of.filter(evaluate).length >= x.k;
      case 'operation_in': return x.includes(operation.operation);
      case 'audience_in': return x.includes(operation.audience);
      case 'environment_in': return x.includes(operation.environment);
      case 'resource_prefix': return typeof operation.resource === 'string' &&
                                    operation.resource.startsWith(x);
      case 'amount_lte': return Number.isSafeInteger(operation.amount_minor) &&
                                  operation.amount_minor >= 0 && operation.amount_minor <= x;
      case 'time_before': return at < x;
      case 'time_after': return at >= x;
      default: return false;
    }
  }
  return evaluate(rule);
}
export function checkAction(action) {
  if (!isObject(action) || !exactKeys(action, ['operation','audience','resource','environment','amount_minor']) ||
      ![action.operation,action.audience,action.resource,action.environment].every(s=>tokenString(s, 300)) ||
      !timeNumber(action.amount_minor) || canonical(action).length > 4096)
    throw Error('Action must have operation, audience, resource, environment and nonnegative amount_minor');
  return action;
}
export function createDelegationRequest(db, { agent_pubkey, rule, ttl_seconds, max_uses }) {
  edPublic(agent_pubkey);
  checkRules(rule);
  if (!Number.isInteger(ttl_seconds) || ttl_seconds < 60 || ttl_seconds > 31_536_000)
    throw Error('Delegation lifetime 60..31536000 seconds');
  if (!Number.isInteger(max_uses) || max_uses < 1 || max_uses > 1_000_000)
    throw Error('Maximum uses 1..1000000');
  const effect = { operation:'delegate-agent', agent_pubkey,
    rule, grant_lifetime_seconds: ttl_seconds, max_uses };
  return createSession(db, effect, 'pricklypair:delegate', 900);
}
export function activationPayload(db, sessionId, agentPubkey) {
  return { domain: 'pricklypair.agent.activate.v1', world: world(db).id,
    session_id: sessionId, agent_pubkey: agentPubkey };
}
export function activate(db, sessionId, signature) {
  if (typeof sessionId !== 'string' || !/^[A-Za-z0-9_-]{32}$/.test(sessionId)) throw Error('Invalid session');
  const s=db.prepare('SELECT * FROM sessions WHERE id=?').get(sessionId);
  if (!s || s.status !== 'authorized' || s.audience !== 'pricklypair:delegate')
    throw Error('Physical authorization incomplete');
  if (now() >= s.expires) throw Error('Delegation activation window expired');
  const effect=JSON.parse(s.effect);
  if (effect.operation !== 'delegate-agent') throw Error('Not a delegation request');
  edPublic(effect.agent_pubkey); checkRules(effect.rule);
  if (!checkAgent(effect.agent_pubkey, activationPayload(db, sessionId, effect.agent_pubkey),signature))
    throw Error('Agent proof of possession invalid');
  db.exec('BEGIN IMMEDIATE');
  try {
    if (db.prepare('SELECT id FROM grants WHERE session_id=?').get(sessionId)) throw Error('Already activated');
    const grant={ id: random(18), world_id:s.world_id, session_id:sessionId,
      agent_spki:effect.agent_pubkey, rule:canonical(effect.rule),
      created:now(), expires:now()+effect.grant_lifetime_seconds,
      max_uses:effect.max_uses, uses:0 };
    db.prepare(`INSERT INTO grants
      (id,world_id,session_id,agent_spki,rule,created,expires,max_uses,uses)
      VALUES (:id,:world_id,:session_id,:agent_spki,:rule,:created,:expires,:max_uses,:uses)`).run(grant);
    db.exec('COMMIT');
    return { grant_id:grant.id, status:'active', expires:grant.expires,
      max_uses:grant.max_uses, rule:effect.rule, agent_pubkey:effect.agent_pubkey };
  } catch(e) { db.exec('ROLLBACK');throw e; }
}
export function actPayload(db, { grant_id, action, request_id, expires }) {
  return { domain:'pricklypair.agent.action.v1', world:world(db).id,
    grant_id, action, request_id, expires };
}
export function useGrant(db, request, signature) {
  const {grant_id, action, request_id, expires} = request;
  if (!tokenString(grant_id,32) || !tokenString(request_id,128) ||
    !/^[A-Za-z0-9_-]{24,128}$/.test(request_id) ||
    !timeNumber(expires) || expires <= now() || expires > now()+60)
    throw Error('Invalid request identity, nonce or freshness');
  checkAction(action);
  const payload = actPayload(db,request);
  const grant = db.prepare('SELECT * FROM grants WHERE id=?').get(grant_id);
  if (!grant || grant.world_id !== world(db).id) throw Error('Unknown grant');
  if (!checkAgent(grant.agent_spki,payload,signature)) throw Error('Invalid agent signature');
  db.exec('BEGIN IMMEDIATE');
  try {
    const current=db.prepare('SELECT * FROM grants WHERE id=?').get(grant_id);
    if (current.revoked !== null || now() >= current.expires || current.uses >= current.max_uses)
      throw Error('Grant revoked, expired or exhausted');
    if (db.prepare('SELECT 1 AS yes FROM grant_events WHERE grant_id=? AND request_id=?').get(grant_id,request_id))
      throw Error('Request replay');
    if (!matches(JSON.parse(current.rule),action,now())) throw Error('Operation denied by delegation policy');
    const receipt={ schema:'pricklypair.agent-local-decision.v1', grant_id,
      operation_sha256:digest(canonical(action)), request_id, usage:current.uses+1,
      expires:current.expires, accepted_at:now(),
      note:'self-hosted authorization decision, not external service execution' };
    db.prepare('INSERT INTO grant_events(grant_id,request_id,request_hash,receipt) VALUES(?,?,?,?)')
      .run(grant_id,request_id,digest(canonical(payload)),canonical(receipt));
    const result=db.prepare(`UPDATE grants SET uses=uses+1 WHERE id=? AND uses<? AND revoked IS NULL AND expires>?`)
      .run(grant_id,current.max_uses,now());
    if (result.changes !== 1) throw Error('Grant quota changed');
    db.exec('COMMIT');
    return receipt;
  } catch(e) { db.exec('ROLLBACK');throw e; }
}
export function revokeGrant(db,id) {
  if (!tokenString(id,32)) throw Error('Invalid grant ID');
  const result=db.prepare('UPDATE grants SET revoked=? WHERE id=? AND revoked IS NULL')
    .run(now(),id);
  if (result.changes !== 1) throw Error('Grant not found or already revoked');
  return { status:'revoked', grant_id:id };
}
