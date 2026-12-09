import { createPublicKey, createPrivateKey, sign, verify, generateKeyPairSync, createHash } from 'node:crypto';
import { readFileSync, writeFileSync, chmodSync, mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { now, random, unb64, b64, canonical, world } from './store.mjs';

const context='pricklypair.agent.proof.v1';
function requireKey(data, type) {
  if (typeof data!=='string' || !/^[A-Za-z0-9_-]+$/.test(data) || data.length>256)
    throw Error('Invalid agent key');
  const key=createPublicKey({key:unb64(data),format:'der',type:'spki'});
  if (key.asymmetricKeyType!==type) throw Error('Wrong agent key type');
  return key;
}
export function keygen(prefix) {
  const signing=generateKeyPairSync('ed25519');
  const encryption=generateKeyPairSync('x25519');
  mkdirSync(dirname(prefix),{recursive:true,mode:0o700});
  const files=[
    [prefix+'.signing.pem',signing.privateKey.export({type:'pkcs8',format:'pem'})],
    [prefix+'.encryption.pem',encryption.privateKey.export({type:'pkcs8',format:'pem'})]
  ];
  for(const [name,content] of files) writeFileSync(name,content,{mode:0o600,flag:'wx'});
  return {
    signing_public_key:b64(signing.publicKey.export({type:'spki',format:'der'})),
    encryption_public_key:b64(encryption.publicKey.export({type:'spki',format:'der'})),
    signing_private_file:prefix+'.signing.pem',encryption_private_file:prefix+'.encryption.pem'
  };
}
export function signAction(privateFile,payload) {
  const key=createPrivateKey(readFileSync(privateFile));
  if (key.asymmetricKeyType!=='ed25519') throw Error('Expected Ed25519 signing identity');
  return b64(sign(null,Buffer.from(context+'\n'+canonical(payload)),key));
}
export function verifyAction(publicKey,payload,signature) {
  if(typeof signature!=='string'|| !/^[A-Za-z0-9_-]{86}$/.test(signature)) return false;
  try{return verify(null,Buffer.from(context+'\n'+canonical(payload)),
    requireKey(publicKey,'ed25519'),unb64(signature));}catch{return false;}
}
function validateScope(scope){
  if(!scope||typeof scope!=='object'||Array.isArray(scope)||
      Object.keys(scope).some(k=>!['actions','resources','max_amount_cents'].includes(k)))
    throw Error('Scope must contain explicit actions and resources');
  for(const field of ['actions','resources']){
    if(!Array.isArray(scope[field])||scope[field].length<1||scope[field].length>50||
       scope[field].some(x=>typeof x!=='string'||x.length<1||x.length>160)||
       new Set(scope[field]).size!==scope[field].length) throw Error('Invalid '+field+' scope');
  }
  if(scope.max_amount_cents!==undefined &&
     (!Number.isSafeInteger(scope.max_amount_cents)||scope.max_amount_cents<0))
    throw Error('Invalid maximum amount');
  return scope;
}
export function ensureAgentTables(db){
  db.exec(`CREATE TABLE IF NOT EXISTS delegations(
      id TEXT PRIMARY KEY,world_id TEXT NOT NULL REFERENCES worlds(id),
      public_key TEXT NOT NULL,scope TEXT NOT NULL,audience TEXT NOT NULL,
      expires INTEGER NOT NULL,max_uses INTEGER NOT NULL,used INTEGER NOT NULL DEFAULT 0,
      revoked INTEGER NOT NULL DEFAULT 0,created INTEGER NOT NULL,
      approval_session TEXT
    );
    CREATE TABLE IF NOT EXISTS delegation_nonces(
      delegation_id TEXT NOT NULL REFERENCES delegations(id),
      nonce TEXT NOT NULL,created INTEGER NOT NULL,
      PRIMARY KEY(delegation_id,nonce)
    );
    CREATE TABLE IF NOT EXISTS agent_requests(
      id TEXT PRIMARY KEY,world_id TEXT NOT NULL REFERENCES worlds(id),
      public_key TEXT NOT NULL,scope TEXT NOT NULL,audience TEXT NOT NULL,
      expires INTEGER NOT NULL,max_uses INTEGER NOT NULL,
      request_nonce TEXT NOT NULL,session_id TEXT NOT NULL REFERENCES sessions(id),
      redeemed INTEGER NOT NULL DEFAULT 0,
      UNIQUE(world_id,public_key,request_nonce)
    );
    CREATE TABLE IF NOT EXISTS agent_management_nonces(
      public_key TEXT NOT NULL, nonce TEXT NOT NULL,
      created INTEGER NOT NULL, PRIMARY KEY(public_key,nonce)
    );`);
}
export function grant(db,{public_key,scope,audience='pricklypair',ttl=86400,max_uses=100,approval_session=null}){
  const w=world(db);
  requireKey(public_key,'ed25519');
  validateScope(scope);
  if(typeof audience!=='string'||!audience||audience.length>160)throw Error('Invalid audience');
  if(!Number.isInteger(ttl)||ttl<60||ttl>31_536_000)throw Error('TTL must be 60 seconds to 365 days');
  if(!Number.isInteger(max_uses)||max_uses<1||max_uses>1000000)throw Error('Max uses must be 1..1000000');
  const row={id:random(20),world_id:w.id,public_key,scope:canonical(scope),audience,
    expires:now()+ttl,max_uses,used:0,revoked:0,created:now(),approval_session};
  db.prepare(`INSERT INTO delegations(id,world_id,public_key,scope,audience,expires,
    max_uses,used,revoked,created,approval_session)
    VALUES(:id,:world_id,:public_key,:scope,:audience,:expires,
    :max_uses,:used,:revoked,:created,:approval_session)`).run(row);
  return {id:row.id,scope,expires:row.expires,max_uses,public_key,audience,approved_via:approval_session?'physical_checkpoint':'local_cli'};
}
export function actionPayload({delegation_id,action,resource,nonce,issued_at,amount_cents=0,audience}){
  return {delegation_id,action,resource,nonce,issued_at,amount_cents,audience};
}
export function evaluateDelegation(db,payload,signature){
  if(!payload||typeof payload!=='object'||Array.isArray(payload)||
    Object.keys(payload).sort().join(',')!==Object.keys(
      actionPayload({delegation_id:'',action:'',resource:'',nonce:'',issued_at:0,audience:''})).sort().join(','))
    throw Error('Malformed signed action');
  const row=db.prepare('SELECT * FROM delegations WHERE id=?').get(payload.delegation_id);
  if(!row||row.revoked||row.expires<=now()||row.used>=row.max_uses)
    throw Error('Delegation revoked, exhausted or expired');
  if(payload.audience!==row.audience||!Number.isSafeInteger(payload.issued_at)||
    Math.abs(now()-payload.issued_at)>90||typeof payload.nonce!=='string'||
    !/^[A-Za-z0-9_-]{32}$/.test(payload.nonce))throw Error('Invalid agent request freshness or audience');
  if(!verifyAction(row.public_key,payload,signature))throw Error('Agent proof of possession invalid');
  const scope=JSON.parse(row.scope);
  if(!scope.actions.includes(payload.action)||!scope.resources.includes(payload.resource)||
     !Number.isSafeInteger(payload.amount_cents)||payload.amount_cents<0||
     (scope.max_amount_cents!==undefined&&payload.amount_cents>scope.max_amount_cents))
    throw Error('Delegation does not cover this operation');
  db.exec('BEGIN IMMEDIATE');
  try{
    const update=db.prepare('UPDATE delegations SET used=used+1 WHERE id=? AND revoked=0 AND expires>? AND used<max_uses')
      .run(row.id,now());
    if(update.changes!==1)throw Error('Delegation changed before execution');
    db.prepare('INSERT INTO delegation_nonces(delegation_id,nonce,created) VALUES(?,?,?)')
      .run(row.id,payload.nonce,now());
    db.exec('COMMIT');
  }catch(e){db.exec('ROLLBACK');throw e;}
  return {status:'authorized',delegation_id:row.id,audience:payload.audience,
    action:payload.action,resource:payload.resource,amount_cents:payload.amount_cents,
    operation_digest:createHash('sha256').update(canonical(payload)).digest('hex'),uses_remaining:row.max_uses-row.used-1,
    note:'worker authorization receipt, not a third-party service login'};
}
export async function requestAgentGrant(db,input){
  const {public_key,scope,audience='pricklypair',ttl=86400,max_uses=100,
         nonce,issued_at,signature}=input||{};
  requireKey(public_key,'ed25519'); validateScope(scope);
  if(!Number.isInteger(ttl)||ttl<60||ttl>31_536_000||
     !Number.isInteger(max_uses)||max_uses<1||max_uses>1000000||
     typeof audience!=='string'||audience.length>160||!audience||
     !Number.isInteger(issued_at)||Math.abs(now()-issued_at)>90||
     typeof nonce!=='string'||!/^[A-Za-z0-9_-]{32}$/.test(nonce))
    throw Error('Invalid requested authority');
  const msg={public_key,scope,audience,ttl,max_uses,nonce,issued_at};
  if(!verifyAction(public_key,{kind:'request-delegation',...msg},signature))
    throw Error('Agent grant request proof failed');
  const {createSession,activeFactors}=await import('./store.mjs');
  const w=world(db);
  if(!activeFactors(db,w).length)throw Error('First enroll and activate a physical checkpoint');
  db.exec('BEGIN IMMEDIATE');
  try{
    const session=createSession(db,{kind:'delegate-agent',public_key,scope,audience,ttl,max_uses,nonce},
      audience,300);
    const id=random(18);
    db.prepare(`INSERT INTO agent_requests
      (id,world_id,public_key,scope,audience,expires,max_uses,request_nonce,session_id,redeemed)
      VALUES(?,?,?,?,?,?,?,?,?,0)`)
      .run(id,w.id,public_key,canonical(scope),audience,ttl,max_uses,nonce,session.id);
    db.exec('COMMIT');
    return {request_id:id,authorization_url:session.url,expires:session.expires,
      session_id:session.id,agent_public_key:public_key};
  }catch(e){db.exec('ROLLBACK');throw e;}
}
export function redeemAgentGrant(db,{request_id,nonce,issued_at,signature}){
  const req=db.prepare(`SELECT r.*,s.status AS session_status,s.expires AS session_expires
     FROM agent_requests r JOIN sessions s ON s.id=r.session_id WHERE r.id=?`).get(request_id);
  if(!req||req.redeemed||req.session_status!=='authorized'||req.session_expires<=now())
    throw Error('Requested delegation is not authorized or already consumed');
  const msg={kind:'redeem-delegation',request_id,session_id:req.session_id,nonce,issued_at};
  if(!Number.isInteger(issued_at)||Math.abs(now()-issued_at)>90||typeof nonce!=='string'||
     !/^[A-Za-z0-9_-]{32}$/.test(nonce)||
     !verifyAction(req.public_key,msg,signature))throw Error('Grant redemption proof rejected');
  db.exec('BEGIN IMMEDIATE');
  try{
    const updated=db.prepare('UPDATE agent_requests SET redeemed=1 WHERE id=? AND redeemed=0').run(req.id);
    if(updated.changes!==1)throw Error('Grant already redeemed');
    const output=grant(db,{public_key:req.public_key,scope:JSON.parse(req.scope),audience:req.audience,
      ttl:req.expires,max_uses:req.max_uses,approval_session:req.session_id});
    db.exec('COMMIT');
    return output;
  }catch(e){db.exec('ROLLBACK');throw e;}
}
// Management is limited to delegations physically approved for this signing key.
// Management signatures cannot authorize another agent or access another user's grants.
export function manageAgentGrants(db, input, verb) {
  if (!['list', 'revoke'].includes(verb)) throw Error('Invalid management operation');
  const {public_key,nonce,issued_at,signature,delegation_id}=input||{};
  requireKey(public_key,'ed25519');
  if (!/^[A-Za-z0-9_-]{32}$/.test(nonce||'') ||
      !Number.isSafeInteger(issued_at) || Math.abs(now()-issued_at)>90 ||
      (verb==='revoke' && (typeof delegation_id!=='string'||delegation_id.length>64)))
    throw Error('Invalid management identity or freshness');
  const payload=verb==='list'
    ? {kind:'list-agent-grants',public_key,nonce,issued_at}
    : {kind:'revoke-agent-grant',public_key,delegation_id,nonce,issued_at};
  if (!verifyAction(public_key,payload,signature))
    throw Error('Management signature rejected');
  db.exec('BEGIN IMMEDIATE');
  try {
    const known=db.prepare('SELECT 1 AS yes FROM delegations WHERE public_key=? LIMIT 1').get(public_key);
    if (!known) throw Error('Unknown delegation signing identity');
    db.prepare('INSERT INTO agent_management_nonces(public_key,nonce,created) VALUES(?,?,?)')
      .run(public_key,nonce,now());
    let result;
    if (verb==='list') {
      result={grants:db.prepare(`SELECT id,scope,audience,expires,max_uses,used,revoked,created
        FROM delegations WHERE public_key=? ORDER BY created DESC LIMIT 100`).all(public_key)
        .map(x=>({...x,scope:JSON.parse(x.scope)}))};
    } else {
      const changed=db.prepare('UPDATE delegations SET revoked=1 WHERE id=? AND public_key=? AND revoked=0')
        .run(delegation_id,public_key);
      if (changed.changes!==1) throw Error('Grant not owned by identity or already revoked');
      result={status:'revoked',grant_id:delegation_id};
    }
    db.exec('COMMIT');
    return result;
  } catch(e) { db.exec('ROLLBACK'); throw e; }
}

export function listGrants(db){
  return db.prepare('SELECT id,scope,audience,expires,max_uses,used,revoked,created,approval_session FROM delegations ORDER BY created DESC').all()
    .map(x=>({...x,scope:JSON.parse(x.scope)}));
}
