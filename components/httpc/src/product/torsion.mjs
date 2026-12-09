import { createHash, timingSafeEqual } from 'node:crypto';

// Runtime implementation of Winding/Parity.lean, Winding/Ring.lean,
// Unifier/Contraction.lean and Unifier/Ternary.lean. No floating point.
const hash = value => createHash('sha256').update(value).digest('hex');
const sort = x => Array.isArray(x) ? x.map(sort) :
  x && typeof x === 'object' && Object.getPrototypeOf(x) === Object.prototype
    ? Object.fromEntries(Object.keys(x).sort().map(k => [k, sort(x[k])])) : x;
export const canon = x => JSON.stringify(sort(x));
const own = (o,k) => Object.prototype.hasOwnProperty.call(o,k);
const isRecord = x => x !== null && typeof x === 'object' && !Array.isArray(x);
function fail(reason) { throw new Error('Primitive rejected: ' + reason); }
function deepEqual(a,b) { return canon(a) === canon(b); }
const utf8 = new TextDecoder('utf-8', { fatal: true });
const DECODERS = new Map();
export function registerDecoder(type, decode, observe) {
  if (DECODERS.has(type)) throw Error('Duplicate primitive decoder');
  DECODERS.set(type, { decode, observe });
}
function canonicalJson(bytes) {
  if (!Buffer.isBuffer(bytes) || bytes.length < 2 || bytes.length > 16384) fail('operation bytes required');
  let obj;
  try { obj = JSON.parse(utf8.decode(bytes)); } catch { fail('operation decoding failed'); }
  if (!isRecord(obj) || !Buffer.from(canon(obj)).equals(bytes)) fail('noncanonical operation encoding');
  return obj;
}
registerDecoder('json-effect-v1', canonicalJson, x => x);
registerDecoder('agent-action-v1', bytes => {
  const obj = canonicalJson(bytes);
  const required = ['operation','audience','resource','environment','amount_minor'];
  if (!deepEqual(Object.keys(obj).sort(), required.sort()) ||
      ['operation','audience','resource','environment'].some(k => typeof obj[k] !== 'string' || !obj[k]) ||
      !Number.isSafeInteger(obj.amount_minor) || obj.amount_minor < 0)
    fail('invalid agent action bytes');
  return obj;
}, x => x);
registerDecoder('delegated-action-v1', bytes => {
  const obj = canonicalJson(bytes);
  const required = ['delegation_id','action','resource','nonce','issued_at','amount_cents','audience'];
  if (!deepEqual(Object.keys(obj).sort(), required.sort()) ||
      ['delegation_id','action','resource','nonce','audience'].some(k => typeof obj[k] !== 'string' || !obj[k]) ||
      !Number.isSafeInteger(obj.amount_cents) || obj.amount_cents < 0 ||
      !Number.isSafeInteger(obj.issued_at)) fail('invalid delegated action bytes');
  return obj;
}, x => x);
export function decodeOperation(bytes, type = 'json-effect-v1') {
  const registry = DECODERS.get(type);
  if (!registry) fail('unknown independent decoder: ' + type);
  const executed = registry.decode(bytes);
  const retained = registry.observe(executed);
  if (!isRecord(retained) || !isRecord(executed)) fail('decoder returned invalid effect');
  return { executed, retained };
}
function hilbert(depth, index) {
  if (depth === 0) return [0,0];
  const s = 2 ** (depth - 1), unit = 4 ** (depth - 1);
  const quarter = Math.floor(index / unit), [x,y] = hilbert(depth-1, index%unit);
  if (quarter === 0) return [y,x];
  if (quarter === 1) return [x,y+s];
  if (quarter === 2) return [x+s,y+s];
  return [2*s-1-y,s-1-x];
}
const RINGS=new Map();
export function ring(depth=2) {
  if (!Number.isInteger(depth) || depth < 1 || depth > 5) fail('invalid ring depth');
  if(RINGS.has(depth)) return RINGS.get(depth);
  const n=2**depth, N=2*4**depth;
  const coordinates=Array.from({length:N},(_,j) => j < N/2
    ? hilbert(depth,j)
    : (() => {const [x,y]=hilbert(depth,N-1-j); return [2*n-1-x,y];})());
  RINGS.set(depth,coordinates);
  return coordinates;
}
export function winding(depth=2) {
  const C=ring(depth), N=C.length, width=2*(2**depth);
  let dx=0,dy=0;
  for(let i=0;i<N;i++) {
    const a=C[i],b=C[(i+1)%N],raw=b[0]-a[0];
    const x=raw===1-width ? 1 : raw===width-1 ? -1 : raw;
    if (Math.abs(x)+Math.abs(b[1]-a[1])!==1) fail('ring adjacency');
    dx+=x;dy+=b[1]-a[1];
  }
  if(dx!==width || dy!==0) fail('ring winding');
  return [1,-1];
}
export function geometryFromField(field, operationDigest = '00'.repeat(32), depth = 2) {
  const N=2*4**depth;
  if (!Array.isArray(field) || field.length!==N ||
      field.some(pair => !Array.isArray(pair) || pair.length!==2 ||
       pair.some(n => !Number.isSafeInteger(n) || Math.abs(n)>1_000_000)))
    fail('invalid integer state field');
  if (!/^[a-f0-9]{64}$/.test(operationDigest)) fail('invalid operation digest');
  const sum=[0,0];
  for(const [x,y] of field) {sum[0]+=x; sum[1]+=y;}
  const G=field.map(([x,y])=>[N*x-sum[0],N*y-sum[1]]);
  const M=G.map((_,i)=>[-G[N-1-i][0],G[N-1-i][1]]);
  const torsion=G.map(([x,y],i)=>[x-M[i][0],y-M[i][1]]);
  const drive=G.map(([x,y],i)=>[x+M[i][0],y+M[i][1]]);
  const j=BigInt('0x'+operationDigest)%BigInt(N);
  const idx=Number(j), q=Number(BigInt('0x'+operationDigest.slice(0,8))%32767n)+1;
  const state={depth,index:idx,mirror_index:N-1-idx,
    point:ring(depth)[idx],mirror_point:ring(depth)[N-1-idx],
    winding:winding(depth),denominator:2*N,
    field,mean_numerator:sum.map(x=>2*x),torsion_numerator:torsion,
    drive_numerator:drive,seam_divergence:[q,-q]};
  assertGeometry(state);
  return state;
}
export function geometryForBytes(bytes,depth=2) {
  if(!Buffer.isBuffer(bytes)||!bytes.length)fail('operation bytes required for field');
  const operationDigest=hash(bytes), dig=Buffer.from(operationDigest,'hex');
  const N=2*4**depth;
  const field=Array.from({length:N},(_,i)=>{
    const a=bytes[i%bytes.length],b=dig[(i*5)%32];
    return [a-128+(b&15),(a^b)-128];
  });
  return geometryFromField(field,operationDigest,depth);
}
export function assertGeometry(s) {
  if(!s || !Array.isArray(s.field) || !Array.isArray(s.torsion_numerator) ||
    !Array.isArray(s.drive_numerator)) fail('state missing');
  const N=s.field.length, D=2*N;
  if(s.denominator!==D || s.torsion_numerator.length!==N || s.drive_numerator.length!==N ||
    s.mirror_index!==N-1-s.index || !deepEqual(s.winding,[1,-1]) ||
    !deepEqual(s.seam_divergence,[s.seam_divergence?.[0],-s.seam_divergence?.[0]]))
    fail('ring or seam identity');
  const coord=ring(s.depth);
  if(!deepEqual(s.point,coord[s.index]) || !deepEqual(s.mirror_point,coord[s.mirror_index]))
    fail('Hilbert index mirror identity');
  const mt=[0,0],mk=[0,0],sum=[0,0];
  for(let i=0;i<N;i++) {
    const F=s.field[i],m=s.torsion_numerator[i],k=s.drive_numerator[i];
    if(![F,m,k].every(v=>Array.isArray(v)&&v.length===2&&v.every(Number.isSafeInteger)))
      fail('noninteger field');
    for(let d=0;d<2;d++) {
      const sign=d===0?-1:1;
      if(sign*s.torsion_numerator[N-1-i][d]!==-m[d]) fail('Mm != -m');
      if(sign*s.drive_numerator[N-1-i][d]!==k[d]) fail('Mk != k');
      if(D*F[d]!==m[d]+k[d]+s.mean_numerator[d]) fail('F != m + k + h');
      sum[d]+=F[d];mt[d]+=m[d];mk[d]+=k[d];
    }
  }
  if(!deepEqual(sum.map(x=>2*x),s.mean_numerator) ||
    mt.some(x=>x!==0) || mk.some(x=>x!==0)) fail('mean-zero identity');
  return true;
}
function evaluateRule(node, present, roster, depth=0) {
  if(depth>12 || !isRecord(node) || Object.keys(node).length!==1) fail('invalid monotone policy');
  const [kind,arg]=Object.entries(node)[0];
  if(kind==='const') {
    if(typeof arg!=='boolean') fail('invalid Boolean constant');
    return arg ? [new Set()] : [];
  }
  if(kind==='factor') {
    if(typeof arg!=='string' || !roster.includes(arg)) fail('unregistered policy factor');
    return present.has(arg) ? [new Set([arg])] : [];
  }
  if(kind==='all'||kind==='any') {
    if(!Array.isArray(arg)||!arg.length||arg.length>48) fail('invalid policy branches');
    let states=kind==='all' ? [new Set()] : [];
    for(const child of arg) {
      const part=evaluateRule(child,present,roster,depth+1);
      states=kind==='all' ? states.flatMap(a=>part.map(b=>new Set([...a,...b]))) : states.concat(part);
      if(states.length>4096) fail('policy proof bound');
    }
    return states;
  }
  if(kind==='at_least') {
    if(!isRecord(arg)||!Number.isInteger(arg.k)) fail('invalid threshold');
    const rules=arg.of==='active' ? roster.map(id=>({factor:id})) : arg.of;
    if(!Array.isArray(rules)||!rules.length||rules.length>48||arg.k<1||arg.k>rules.length)
      fail('invalid threshold branches');
    let states=[{count:0, ids:new Set()}];
    for(const child of rules) {
      const choices=evaluateRule(child,present,roster,depth+1),next=[...states];
      for(const s of states) for(const w of choices)
        if(s.count<arg.k && ![...w].some(id=>s.ids.has(id)))
          next.push({count:s.count+1, ids:new Set([...s.ids,...w])});
      if(next.length>4096) fail('policy proof bound');
      states=next;
    }
    return states.filter(s=>s.count>=arg.k).map(s=>s.ids);
  }
  fail('unknown policy operator');
}
const subset = (a,b) => (a&b)===a;
export function policyDual(policy,authorityIds) {
  if(!Array.isArray(authorityIds) || new Set(authorityIds).size!==authorityIds.length ||
     authorityIds.length>12 || authorityIds.some(id=>typeof id!=='string'||!id))
    fail('policy universe requires 0..12 distinct authorities');
  const roster=[...authorityIds].sort(),n=roster.length,limit=2**n;
  const accepted=Array.from({length:limit},(_,mask)=> {
    const present=new Set(roster.filter((_,i)=>mask&(2**i)));
    return evaluateRule(policy,present,roster).length>0;
  });
  for(let s=0;s<limit;s++) for(let i=0;i<n;i++) if(!(s&(2**i))&&accepted[s]&&!accepted[s|(2**i)])
    fail('policy is not monotone');
  const minimal=(values)=>values.flatMap((good,m)=>good&&
    !values.some((other,s)=>other&&s!==m&&subset(s,m))?[m]:[]);
  const winning=minimal(accepted);
  const blocking=minimal(accepted.map((_,lost)=>!accepted[(limit-1)^lost]));
  const toNames=mask=>roster.filter((_,i)=>mask&(2**i));
  return {authorities:roster,minimal_authorizing:winning.map(toNames),
    minimal_blocking:blocking.map(toNames),authorized_masks:accepted};
}
// Trit semantics: 0 = constant false, 1 = identity, 2 = constant true.
// compose(outer, inner) corresponds to function composition outer(inner(x)).
export function composeTrit(outer,inner) {
  if(![0,1,2].includes(outer)||![0,1,2].includes(inner))fail('invalid trit');
  return outer===1 ? inner : outer;
}
export function decisionTrit(checks) {
  let path=1;
  for(const check of checks) path=composeTrit(check?1:0,path);
  return composeTrit(path,2); // 0 = denied; 2 = granted; 1 = pending
}
export function preparePrimitive({ bytes, intended, type='json-effect-v1', audience,
  policy, authorityIds, session, epoch, expires, nonce }) {
  const {retained}=decodeOperation(bytes,type);
  const registry=DECODERS.get(type);
  if(!isRecord(intended) || !deepEqual(registry.observe(intended),retained))
    fail('semantic seam intent differs from independent byte decoder');
  if(typeof audience!=='string'||!audience||typeof session!=='string'||!session ||
    typeof epoch!=='string'||!epoch || !Number.isSafeInteger(expires) ||
    typeof nonce!=='string'||!nonce)fail('invalid transcript inputs');
  const geometry=geometryForBytes(bytes);
  const dual=policyDual(policy,authorityIds);
  const transcript={domain:'pricklypair.primitive.transcript.v1',
    type,operation_sha256:hash(bytes),retained_state:retained,
    observation_sha256:hash(canon(retained)),audience,policy_sha256:hash(canon(policy)),
    authority_epoch:epoch,session,expires,nonce,
    geometry_sha256:hash(canon(geometry))};
  const transcriptHash=hash(canon(transcript));
  return {geometry,dual,transcript,transcriptHash};
}
export function verifyPrimitive(input,approved,storedState=null) {
  const prepared=preparePrimitive(input);
  if(storedState!==null) {
    assertGeometry(storedState);
    if(!deepEqual(storedState,prepared.geometry)) fail('signed geometry state differs from operation bytes');
  }
  if (!Array.isArray(approved) || new Set(approved).size!==approved.length ||
      approved.some(id=>!prepared.dual.authorities.includes(id))) fail('invalid verified authority set');
  if(Math.floor(Date.now()/1000)>=input.expires)fail('transcript expired');
  const mask=prepared.dual.authorities.reduce((m,id,i)=>approved.includes(id)?m|(2**i):m,0);
  if(!prepared.dual.authorized_masks[mask]) fail('authorizing family not satisfied');
  const trit=decisionTrit([true,true,true,prepared.dual.authorized_masks[mask]]);
  if(trit!==2)fail('ternary authorization denied');
  return {schema:'pricklypair.primitive-verification.v1',
    transcript_sha256:prepared.transcriptHash,
    operation_sha256:prepared.transcript.operation_sha256,
    observation_sha256:prepared.transcript.observation_sha256,
    state_sha256:prepared.transcript.geometry_sha256,
    mirror:[prepared.geometry.index,prepared.geometry.mirror_index],
    winding:prepared.geometry.winding,denominator:prepared.geometry.denominator,
    seam_divergence:prepared.geometry.seam_divergence,
    policy: {authorities:prepared.dual.authorities,
      minimal_authorizing:prepared.dual.minimal_authorizing,
      minimal_blocking:prepared.dual.minimal_blocking},
    retained_state:prepared.transcript.retained_state,decision_trit:trit,
    verified_authorities:[...approved].sort()};
}
export function sessionPrimitiveArgs(session,authorityIds) {
  return {bytes:Buffer.from(session.operation_bytes,'base64url'),intended:JSON.parse(session.effect),
    type:session.operation_type,audience:session.audience,policy:JSON.parse(session.policy),
    authorityIds,session:session.id,epoch:session.authority_epoch,
    expires:session.expires,nonce:session.primitive_nonce};
}
