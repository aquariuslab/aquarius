import { randomBytes, createCipheriv, createDecipheriv, scryptSync,
         createPublicKey, createPrivateKey, generateKeyPairSync, diffieHellman,
         hkdfSync } from 'node:crypto';
import { world, b64, unb64, now, canonical } from './store.mjs';

function validID(id) { if(typeof id!=='string'||!/^[a-zA-Z0-9_.:@-]{1,128}$/.test(id))throw Error('Invalid vault item ID'); }
function derive(phrase,salt){
  if(typeof phrase!=='string'||phrase.length<16||phrase.length>2048)
    throw Error('Use a high-entropy vault recovery phrase of at least 16 characters');
  const key=scryptSync(Buffer.from(phrase,'utf8'),Buffer.from(salt),32,
    {N:1<<15,r:8,p:1,maxmem:256*1024*1024});
  return key;
}
function encrypt(key,data,aad) {
  const nonce=randomBytes(12),cipher=createCipheriv('aes-256-gcm',key,nonce);
  cipher.setAAD(Buffer.from(aad));
  const payload=Buffer.concat([cipher.update(data),cipher.final(),cipher.getAuthTag()]);
  return {nonce:b64(nonce),ciphertext:b64(payload)};
}
function decrypt(key,record,aad){
  try {
    const nonce=unb64(record.nonce),bytes=unb64(record.ciphertext);
    if(nonce.length!==12||bytes.length<17)throw Error('Invalid encryption record');
    const decipher=createDecipheriv('aes-256-gcm',key,nonce);
    decipher.setAAD(Buffer.from(aad));
    decipher.setAuthTag(bytes.subarray(bytes.length-16));
    return Buffer.concat([decipher.update(bytes.subarray(0,-16)),decipher.final()]);
  }catch{throw Error('Vault phrase incorrect or ciphertext failed authentication');}
}
export function installVaultTables(db) {
  db.exec(`CREATE TABLE IF NOT EXISTS vault_config(
    world_id TEXT PRIMARY KEY REFERENCES worlds(id),
    salt TEXT NOT NULL,check_nonce TEXT NOT NULL,check_cipher TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,created INTEGER NOT NULL
  );
  CREATE TABLE IF NOT EXISTS vault_items(
    id TEXT NOT NULL,world_id TEXT NOT NULL REFERENCES worlds(id),
    nonce TEXT NOT NULL,ciphertext TEXT NOT NULL,version INTEGER NOT NULL DEFAULT 1,
    created INTEGER NOT NULL,updated INTEGER NOT NULL,
    PRIMARY KEY(world_id,id)
  );`);
}
export function initVault(db,phrase) {
  installVaultTables(db);
  const w=world(db);
  if(db.prepare('SELECT world_id FROM vault_config WHERE world_id=?').get(w.id))
    throw Error('Vault already initialized');
  const salt=randomBytes(16),key=derive(phrase,salt);
  try{
    const probe=encrypt(key,Buffer.from('pricklypair.vault.check.v1'),w.id+'|vault-check');
    db.prepare('INSERT INTO vault_config(world_id,salt,check_nonce,check_cipher,created) VALUES(?,?,?,?,?)')
      .run(w.id,b64(salt),probe.nonce,probe.ciphertext,now());
    return {status:'initialized',encryption:'AES-256-GCM',kdf:'scrypt N=32768 r=8 p=1'};
  }finally{key.fill(0);}
}
export function unlock(db,phrase){
  installVaultTables(db);
  const w=world(db), cfg=db.prepare('SELECT * FROM vault_config WHERE world_id=?').get(w.id);
  if(!cfg)throw Error('Initialize the vault with pricklypair vault init');
  const key=derive(phrase,unb64(cfg.salt));
  try{
    const plain=decrypt(key,{nonce:cfg.check_nonce,ciphertext:cfg.check_cipher},w.id+'|vault-check');
    if(plain.toString('utf8')!=='pricklypair.vault.check.v1')throw Error('Vault check failed');
    return key;
  }catch(e){key.fill(0);throw e;}
}
export function putVault(db,phrase,id,value,{replace=false}={}){
  validID(id);
  if(!value||typeof value!=='object'||Array.isArray(value))throw Error('Vault value must be a JSON object');
  const plain=Buffer.from(canonical(value));
  if(plain.length>65536)throw Error('Vault item exceeds 64KiB');
  const w=world(db),key=unlock(db,phrase);
  try{
    if(!replace&&db.prepare('SELECT id FROM vault_items WHERE world_id=? AND id=?').get(w.id,id))
      throw Error('Item already exists. Set --replace explicitly');
    const item=encrypt(key,plain,w.id+'|'+id+'|1');
    db.prepare(`INSERT INTO vault_items(id,world_id,nonce,ciphertext,version,created,updated)
      VALUES(?,?,?,?,1,?,?)
      ON CONFLICT(world_id,id) DO UPDATE SET nonce=excluded.nonce,
        ciphertext=excluded.ciphertext,updated=excluded.updated`)
      .run(id,w.id,item.nonce,item.ciphertext,now(),now());
    return {id,status:'stored_encrypted',payload_bytes:plain.length};
  }finally{key.fill(0);plain.fill(0);}
}
export function getVault(db,phrase,id){
  validID(id);
  const w=world(db),key=unlock(db,phrase);
  try{
    const row=db.prepare('SELECT * FROM vault_items WHERE world_id=? AND id=?').get(w.id,id);
    if(!row)throw Error('Unknown vault item');
    const plain=decrypt(key,row,w.id+'|'+id+'|1');
    try{return JSON.parse(plain.toString('utf8'));}
    finally{plain.fill(0);}
  }finally{key.fill(0);}
}
export function listVault(db,phrase){
  const key=unlock(db,phrase);
  try {
    const w=world(db);
    return db.prepare('SELECT id,version,created,updated FROM vault_items WHERE world_id=? ORDER BY id').all(w.id);
  }finally{key.fill(0);}
}
export function removeVault(db,phrase,id){
  validID(id);
  const key=unlock(db,phrase);key.fill(0);
  const w=world(db);
  return db.prepare('DELETE FROM vault_items WHERE world_id=? AND id=?').run(w.id,id).changes;
}
export function sealForAgent(value,recipientPublic){
  let pub;
  try{pub=createPublicKey({key:unb64(recipientPublic),format:'der',type:'spki'});}
  catch{throw Error('Invalid recipient public key');}
  if(pub.asymmetricKeyType!=='x25519')throw Error('Recipient encryption key must be X25519');
  const ephemeral=generateKeyPairSync('x25519');
  const secret=diffieHellman({privateKey:ephemeral.privateKey,publicKey:pub});
  const salt=randomBytes(16),info=Buffer.from('pricklypair.vault.export.v1');
  const key=Buffer.from(hkdfSync('sha256',secret,salt,info,32));
  const payload=Buffer.from(canonical(value));
  try {
    const wrapped=encrypt(key,payload,'pricklypair.vault.export.v1');
    return {schema:'pricklypair.sealed-export.v1',
      ephemeral_public_key:b64(ephemeral.publicKey.export({format:'der',type:'spki'})),
      salt:b64(salt),...wrapped, warning:'Recipient can copy and retain the exported secret'};
  }finally{key.fill(0);secret.fill(0);payload.fill(0);}
}
export function openAgentEnvelope(envelope,privatePem){
  if(envelope?.schema!=='pricklypair.sealed-export.v1')throw Error('Unknown export format');
  const priv=createPrivateKey(privatePem);
  if(priv.asymmetricKeyType!=='x25519')throw Error('Expected X25519 private key');
  const pub=createPublicKey({key:unb64(envelope.ephemeral_public_key),format:'der',type:'spki'});
  if(pub.asymmetricKeyType!=='x25519')throw Error('Bad sender key');
  const secret=diffieHellman({privateKey:priv,publicKey:pub});
  const key=Buffer.from(hkdfSync('sha256',secret,unb64(envelope.salt),
    Buffer.from('pricklypair.vault.export.v1'),32));
  try {
    const bytes=decrypt(key,envelope,'pricklypair.vault.export.v1');
    try{return JSON.parse(bytes.toString('utf8'));}
    finally{bytes.fill(0);}
  }finally{key.fill(0);secret.fill(0);}
}
