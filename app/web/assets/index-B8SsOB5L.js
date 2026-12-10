import{r as Ft,j as Tt,c as Zt}from"./vendor-react-CrowJ5J7.js";(function(){const t=document.createElement("link").relList;if(t&&t.supports&&t.supports("modulepreload"))return;for(const u of document.querySelectorAll('link[rel="modulepreload"]'))s(u);new MutationObserver(u=>{for(const o of u)if(o.type==="childList")for(const r of o.addedNodes)r.tagName==="LINK"&&r.rel==="modulepreload"&&s(r)}).observe(document,{childList:!0,subtree:!0});function i(u){const o={};return u.integrity&&(o.integrity=u.integrity),u.referrerPolicy&&(o.referrerPolicy=u.referrerPolicy),u.crossOrigin==="use-credentials"?o.credentials="include":u.crossOrigin==="anonymous"?o.credentials="omit":o.credentials="same-origin",o}function s(u){if(u.ep)return;u.ep=!0;const o=i(u);fetch(u.href,o)}})();const jt={tumbler:{shape:"tumbler",rBase:.33,rRim:.38,height:1,base:.085,wall:.03,bevel:.014,visible:!0},goblet:{shape:"goblet",rBase:.24,rRim:.42,height:1.06,base:.14,wall:.022,bevel:.01,visible:!0},bowl:{shape:"bowl",rBase:.36,rRim:.56,height:.58,base:.06,wall:.028,bevel:.012,visible:!0},flask:{shape:"flask",rBase:.44,rRim:.22,height:1.05,base:.07,wall:.026,bevel:.011,visible:!0},open:{shape:"open",rBase:.33,rRim:.38,height:1,base:.085,wall:.03,bevel:.014,visible:!1}},Jt={water:{id:"water",viscosity:.016,cohesion:.045,gravityScale:1,stiffness:.62,thermalJitter:.008,absorption:[1.15,.22,.13],tint:[.84,.96,1],ior:1.333,metallic:0,emissive:0},honey:{id:"honey",viscosity:.36,cohesion:.14,gravityScale:.72,stiffness:.46,thermalJitter:.002,absorption:[.22,1.45,5.2],tint:[1,.72,.18],ior:1.49,metallic:0,emissive:.04},mercury:{id:"mercury",viscosity:.012,cohesion:.24,gravityScale:1.48,stiffness:.78,thermalJitter:.004,absorption:[2.4,2.3,2.1],tint:[.88,.92,.97],ior:2.1,metallic:.96,emissive:.02},wine:{id:"wine",viscosity:.024,cohesion:.055,gravityScale:1,stiffness:.58,thermalJitter:.008,absorption:[.42,4.8,4.2],tint:[.85,.12,.24],ior:1.34,metallic:0,emissive:.02},oil:{id:"oil",viscosity:.15,cohesion:.085,gravityScale:.92,stiffness:.52,thermalJitter:.004,absorption:[.35,.92,3.8],tint:[.95,.84,.32],ior:1.47,metallic:0,emissive:.02},gold:{id:"gold",viscosity:.06,cohesion:.2,gravityScale:1.4,stiffness:.74,thermalJitter:.015,absorption:[.18,.95,4.5],tint:[1,.8,.3],ior:2,metallic:.92,emissive:.22},ice:{id:"ice",viscosity:.92,cohesion:.3,gravityScale:.45,stiffness:.82,thermalJitter:5e-4,absorption:[.75,.28,.14],tint:[.86,.95,1],ior:1.31,metallic:0,emissive:.06},steam:{id:"steam",viscosity:.008,cohesion:.002,gravityScale:-.32,stiffness:.24,thermalJitter:.28,absorption:[.35,.32,.28],tint:[.86,.91,.96],ior:1.05,metallic:0,emissive:.16},plasma:{id:"plasma",viscosity:.008,cohesion:-.015,gravityScale:0,stiffness:.38,thermalJitter:.24,absorption:[.4,1.8,.2],tint:[.76,.44,1],ior:1.15,metallic:0,emissive:.88},sand:{id:"sand",viscosity:.52,cohesion:.006,gravityScale:1.35,stiffness:.8,thermalJitter:.001,absorption:[.55,.95,2.2],tint:[.88,.74,.52],ior:1.55,metallic:.05,emissive:0},ink:{id:"ink",viscosity:.028,cohesion:.055,gravityScale:1,stiffness:.6,thermalJitter:.008,absorption:[7.5,6.2,4.4],tint:[.16,.22,.38],ior:1.35,metallic:.08,emissive:0}};function te(p){let t=2166136261;for(let i=0;i<p.length;i++)t^=p.charCodeAt(i),t=Math.imul(t,16777619)>>>0;return t>>>0}function Ht(p,t,i){const s=(p%1+1)%1,u=Math.floor(s*6),o=s*6-u,r=i*(1-t),c=i*(1-o*t),d=i*(1-(1-o)*t);switch(u%6){case 0:return[i,d,r];case 1:return[c,i,r];case 2:return[r,i,d];case 3:return[r,c,i];case 4:return[d,r,i];default:return[i,r,c]}}function ee(p){return/\b(emerald|jade|green|forest|acid|mint)\b|緑|أخضر/.test(p)?[.22,.92,.56]:/\b(crimson|red|ruby|blood|scarlet|lava|magma|fire)\b|赤|أحمر/.test(p)?[.98,.28,.16]:/\b(amber|gold|golden|orange|sun|honey|copper|bronze)\b|金|ذهبي/.test(p)?[1,.72,.22]:/\b(violet|purple|amethyst|indigo|magenta|neon|ultraviolet)\b|紫/.test(p)?[.76,.42,1]:/\b(sapphire|cobalt|blue|azure|cyan|ocean|aqua)\b|青|أزرق/.test(p)?[.26,.74,1]:/\b(silver|white|pearl|ivory|diamond|crystal|frost)\b|白|銀/.test(p)?[.9,.95,1]:/\b(obsidian|black|ink|shadow|void)\b|黒/.test(p)?[.24,.3,.42]:null}function ie(p,t){if(t)return[t,[Math.min(1,t[0]*.65+.35),Math.min(1,t[1]*.65+.35),Math.min(1,t[2]*.65+.35)],[t[0]*.35,t[1]*.45,Math.min(1,t[2]*.7+.25)]];const i=(p&65535)/65536,s=(i+.11)%1,u=(i+.54)%1;return[Ht(i,.62,.95),Ht(s,.45,.98),Ht(u,.72,.85)]}function se(p,t,i){const s=String(p||"").normalize("NFC").trim(),u=s.toLowerCase(),o=te(s||"plato"),r=ee(u),c=ie(o,r),d=3+(o>>>16)%8,n=B=>B.test(u),l=!n(/\b(show|render|simulate|materialize|create|make|draw|spawn|pour|spill|build|give me|a glass|cup of)\b/)&&(u.endsWith("?")||n(/^(what|who|why|how|where|when|explain|define|describe|tell me|are you|can you|do you)\b/));if(n(/\b(dissolve|clear|silence|empty space|void|vanish|reset|the one|aquarius|dwelling)\b|無|静|صمت/))return{raw:s,kind:"harmonic",isQuestion:!1,seed:o,palette:c,symmetry:12,curlStrength:.4,action:"dissolve"};let a,b,x,y,T,e;n(/\b(reverse|rewind|backward|backwards|undo|unspill|unpour|t\s*<\s*0)\b|逆|عكس/)?(a=-1,e="reverse"):n(/\b(forward|resume|play|normal time|t\s*>\s*0)\b/)&&(a=1,e="forward"),n(/\b(zero gravity|zero-g|0g|weightless|microgravity|float)\b|無重力/)?x=0:n(/\b(lunar|moon gravity|low gravity|light gravity)\b/)?x=.22:n(/\b(heavy gravity|jupiter|high gravity|crush)\b/)?x=2.1:n(/\b(earth gravity|normal gravity)\b/)&&(x=1),n(/\b(slow motion|slow-mo|slower|slow down)\b/)?b=.35:n(/\b(faster|speed up|accelerate|hyper)\b/)?b=1.85:n(/\b(pause|halt|stillness|stop motion)\b/)&&(b=0),n(/\b(more viscous|thicker|syrupy|sludge)\b/)?y=.44:n(/\b(less viscous|superfluid|thin|runny)\b/)&&(y=.005),n(/\b(spill|tip|pour out|dump|tilt|knock over|knock)\b|こぼ|اسكب/)?(T=1.48,e=e||"spill"):n(/\b(stand up|upright|refill|fill it|restore glass|straighten)\b/)&&(T=0,e=e||"refill"),n(/\b(shatter|no glass|remove glass|without glass|break glass|free liquid)\b/)&&(e=e||"shatter");const g=n(/\b(glass|cup|tumbler|vessel|mug|goblet|chalice|bowl|basin|flask|bottle|beaker|vial)\b|グラス|verre|vaso|كوب/);let m=null;if(g||(n(/\b(black hole|event horizon|singularity|accretion|gargantua)\b/)?m="black_hole":n(/\b(solar system|planets|planetary|orbits|kepler|earth and moon)\b/)?m="solar_system":n(/\b(galaxy|milky way|spiral|nebula|cosmos|stars|universe|constellation)\b|銀河|星|مجرة/)?m="galaxy":n(/\b(double slit|two slit|interference|diffraction|quantum wave|wave tank)\b|干渉/)?m="double_slit":n(/\b(cymatics|chladni|standing wave|acoustic|sound wave|resonance|ripple|frequency)\b|波|موجة/)?m="cymatics":n(/\b(dna|double helix|helix|genome|rna|strand|spiral staircase)\b/)?m="dna_helix":n(/\b(cloth|fabric|silk|flag|curtain|ribbon|membrane|sheet|net|sail)\b/)?m="cloth":n(/\b(crystal|lattice|diamond|quartz|polyhedron|icosahedron|cube|prism|geometry|architecture|cathedral|dome|bridge|building|city)\b/)?m="crystal":n(/\b(magnetic|magnet|dipole|electromagnetic|field lines|flux|solenoid|aurora|plasma field)\b/)?m="magnetic_field":n(/\b(tornado|cyclone|hurricane|vortex|whirlpool|maelstrom|smoke|turbulence|wind)\b/)?m="tornado":n(/\b(flock|birds|murmuration|swarm|school of fish|fireflies|bees|crowd|boids)\b/)?m="flock":n(/\b(atom|atomic|orbital|electron|hydrogen|quantum|quark|nucleus)\b/)?m="atomic_orbital":n(/\b(firework|fireworks|explosion|supernova|spark|sparks|burst|bloom)\b/)?m="fireworks":n(/\b(rain|raindrops|storm|waterfall|snow|snowfall|shower)\b/)?m="rain":n(/\b(torus|knot|trefoil|mobius|klein|manifold|loop|ring|circulation)\b/)&&(m="torus_knot")),m)return{raw:s,kind:"universe",archetype:m,isQuestion:!1,seed:o,palette:c,symmetry:d,curlStrength:.55+o%100/100*.6,gravityOverride:x,timeDirection:a,timeScale:b,action:e};let v=null;n(/\b(honey|syrup|molasses|treacle|caramel|nectar)\b|蜂蜜|عسل|miel/)?v="honey":n(/\b(mercury|quicksilver|liquid metal|gallium)\b|水銀|زئبق/)?v="mercury":n(/\b(wine|merlot|cabernet|ruby liquid)\b|ワイン|vin/)?v="wine":n(/\b(olive oil|oil|amber liquid)\b|油|زيت|huile/)?v="oil":n(/\b(molten gold|liquid gold|lava|magma|molten)\b/)?v="gold":n(/\b(ice|freeze|frozen|solidify)\b|氷|جليد|glace/)?(v="ice",e=e||"freeze"):n(/\b(steam|boil|vapor|vapour|evaporate|boiling)\b|蒸気|بخار|vapeur/)?(v="steam",e=e||"boil"):n(/\b(sand|hourglass|granular|grains|dust)\b|砂|رمل|sable/)?v="sand":n(/\b(ink|obsidian liquid|black liquid)\b/)?v="ink":n(/\b(plasma|liquid light|ion fluid)\b|プラズマ/)?v="plasma":n(/\b(water|h2o|glass of|cup of|tumbler|goblet|chalice|beaker|flask|liquid|fluid|droplet|splash|spill|pour|drink|molecule)\b|水|ماء|eau|agua|wasser|グラス|كوب/)&&(v="water");let _=null;n(/\b(shatter|no glass|remove glass|without glass|break glass|floating|sphere of|orb of|open)\b/)?_="open":n(/\b(wine|goblet|chalice|champagne)\b/)?_="goblet":n(/\b(bowl|basin|pool|dish|pond)\b/)?_="bowl":n(/\b(flask|bottle|beaker|vial|alembic)\b/)?_="flask":n(/\b(glass|cup|tumbler|vessel|mug)\b|グラス|verre|vaso|كوب/)&&(_="tumbler");const P=!l&&!v&&!_&&(T!==void 0||x!==void 0||y!==void 0||a!==void 0||b!==void 0||e!==void 0);if(P&&t==="vessel")return{raw:s,kind:"vessel",isQuestion:!1,seed:o,palette:c,symmetry:d,curlStrength:.5,tiltTargetRad:T,gravityOverride:x,viscosityOverride:y,timeDirection:a,timeScale:b,action:e};if(v||_){const B={...Jt[v||"water"]};r&&(v==="water"||!v)&&(B.tint=r,B.absorption=[Math.max(.12,(1-r[0])*3.8+.15),Math.max(.12,(1-r[1])*3.8+.15),Math.max(.12,(1-r[2])*3.8+.15)],n(/\b(glow|glowing|luminous|neon|bioluminescent|radiant)\b/)&&(B.emissive=.65)),x!==void 0&&(B.gravityScale=x),y!==void 0&&(B.viscosity=y);const I=_||(t==="vessel"?void 0:"tumbler");return{raw:s,kind:"vessel",isQuestion:!1,material:B,vessel:I?{...jt[I]}:void 0,seed:o,palette:c,symmetry:d,curlStrength:.4,tiltTargetRad:T,gravityOverride:x,viscosityOverride:y,timeDirection:a,timeScale:b,action:e}}return P&&t==="universe"?{raw:s,kind:"universe",archetype:i||"sculpture",isQuestion:!1,seed:o,palette:c,symmetry:d,curlStrength:.65,gravityOverride:x,timeDirection:a,timeScale:b,action:e}:l?{raw:s,kind:t,archetype:i,isQuestion:!0,seed:o,palette:c,symmetry:d,curlStrength:.5}:{raw:s,kind:"universe",archetype:"sculpture",isQuestion:!1,seed:o,palette:c,symmetry:d,curlStrength:.45+o%100/100*.75,gravityOverride:x,timeDirection:a,timeScale:b,action:"pulse"}}function oe(p,t){const i=p.toLowerCase();return/\b(who are you|what are you|name)\b/.test(i)?"Plato. One reversible softspace where model and computer coincide. Prompt any form to unfold it.":/\b(how|work|control|interact|use|help)\b/.test(i)?"Type or speak any form. Drag to touch, tilt, or bend it. Scroll to reverse time. Escape to dissolve.":/\b(sophia|tick|oracle|qrng)\b/.test(i)?"Sophia latches 160-byte HWM1 ticks from quantum entropy until all 32 modes saturate into an echoing clock.":/\b(water|glass|molecule|10b)\b/.test(i)?"Prompt a glass of water to unfold full-contact fluid inside the vessel. Grab the glass to spill, scroll to unspill.":t==="vessel"?"Every molecule resolves by full contact inside the cup. Drag to pour, scroll to reverse time, or speak a new substance.":"Unfolded in negative space. Prompt any material, field, or world to materialize it directly."}const ht=[-2.4,-.04,-2.4],Pt=[2.4,2.1,2.4],gt=[Pt[0]-ht[0],Pt[1]-ht[1],Pt[2]-ht[2]],Qt=4096,ae=Qt-1,xt=360;function Ct(p,t,i){return(Math.imul(p,73856093)^Math.imul(t,19349663)^Math.imul(i,83492791))&ae}class re{constructor(t=2800){this.angle=0,this.angleTarget=0,this.angVel=0,this.liftY=0,this.liftTarget=0,this.shiftX=0,this.shiftZ=0,this.timeDirection=1,this.timeScale=1,this.stepIndex=0,this.ringHead=0,this.ringLen=0,this.gPos=[0,0,0],this.gRot=[1,0,0,0,1,0,0,0,1],this.cosA=1,this.sinA=0,this.firstInside=1,this.h=.088,this.h2=.088*.088,this.invH=1/.088,this.count=t,this.material={...Jt.water},this.vessel={...jt.tumbler},this.px=new Float32Array(t),this.py=new Float32Array(t),this.pz=new Float32Array(t),this.vx=new Float32Array(t),this.vy=new Float32Array(t),this.vz=new Float32Array(t),this.dens=new Float32Array(t),this.nearDens=new Float32Array(t),this.insideFlag=new Uint8Array(t),this.head=new Int32Array(Qt),this.next=new Int32Array(t),this.outPts=new Float32Array(t*4),this.ringPos=[];for(let i=0;i<xt;i++)this.ringPos.push(new Uint16Array(t*3));this.ringAngle=new Float32Array(xt),this.ringLift=new Float32Array(xt),this.reset()}updateVesselTransform(){const t=Math.cos(this.angle),i=Math.sin(this.angle);this.cosA=t,this.sinA=i;const s=this.vessel.rBase;this.gRot[0]=t,this.gRot[1]=-i,this.gRot[2]=0,this.gRot[3]=i,this.gRot[4]=t,this.gRot[5]=0,this.gRot[6]=0,this.gRot[7]=0,this.gRot[8]=1;const u=s-t*s+this.shiftX,o=i*s+this.liftY;this.gPos[0]=u,this.gPos[1]=Math.max(0,o),this.gPos[2]=this.shiftZ}reset(t,i){t&&(this.material={...t}),i&&(this.vessel={...i}),this.angle=0,this.angleTarget=0,this.angVel=0,this.liftY=0,this.liftTarget=0,this.shiftX=0,this.shiftZ=0,this.timeDirection=1,this.timeScale=1,this.stepIndex=0,this.ringHead=0,this.ringLen=0,this.updateVesselTransform();const s=this.vessel,u=s.visible?s.base+.025:.34,o=s.visible?s.base+(s.height-s.base)*.78:1.02,r=Math.PI*(3-Math.sqrt(5));let c=1369899299;const d=()=>(c^=c<<13,c^=c>>>17,c^=c<<5,(c>>>0&65535)/65536);for(let n=0;n<this.count;n++){const h=(n+.5)/this.count;let l=0,a=0,b=0;if(s.visible){a=u+h*(o-u);const y=Math.max(0,Math.min(1,a/s.height)),e=Math.max(.06,s.rBase+(s.rRim-s.rBase)*y-s.wall-.024)*Math.sqrt(d()*.96),g=r*n+d()*.4;l=Math.cos(g)*e,b=Math.sin(g)*e}else{const x=Math.acos(1-2*h),y=r*n,T=.34*Math.cbrt(.15+.85*d());l=T*Math.sin(x)*Math.cos(y),a=.62+T*Math.cos(x),b=T*Math.sin(x)*Math.sin(y)}this.px[n]=l,this.py[n]=a,this.pz[n]=b,this.vx[n]=0,this.vy[n]=0,this.vz[n]=0,this.insideFlag[n]=s.visible?1:0}this.firstInside=this.count;for(let n=0;n<6;n++)this.substep(.008);this.vx.fill(0),this.vy.fill(0),this.vz.fill(0),this.pushRingSnapshot()}applyMaterial(t){this.material={...t}}applyVessel(t){const i=this.vessel.visible;if(this.vessel={...t},i&&!t.visible)for(let s=0;s<this.count;s++)this.vx[s]+=this.px[s]*.65,this.vz[s]+=this.pz[s]*.65,this.insideFlag[s]=0;else!i&&t.visible&&this.reset(this.material,t)}applyPointerImpulse(t,i,s,u,o,r,c=.34){const d=c*c,n=1/c;for(let h=0;h<this.count;h++){const l=this.px[h]-t,a=this.py[h]-i,b=this.pz[h]-s,x=l*l+a*a+b*b;if(x>=d)continue;const y=1-Math.sqrt(x)*n,T=y*y;this.vx[h]+=u*T,this.vy[h]+=o*T,this.vz[h]+=r*T}}setTiltTarget(t){this.angleTarget=Math.max(-1.54,Math.min(1.54,t))}rewindSteps(t=1){if(this.ringLen<=1)return!1;const i=Math.min(t,this.ringLen-1);this.ringHead=(this.ringHead-i+xt)%xt,this.ringLen-=i;const s=(this.ringHead-1+xt)%xt,u=this.ringPos[s],o=gt[0]/65535,r=gt[1]/65535,c=gt[2]/65535,d=ht[0],n=ht[1],h=ht[2];for(let l=0;l<this.count;l++){const a=d+u[l*3]*o,b=n+u[l*3+1]*r,x=h+u[l*3+2]*c;this.vx[l]=(a-this.px[l])*24,this.vy[l]=(b-this.py[l])*24,this.vz[l]=(x-this.pz[l])*24,this.px[l]=a,this.py[l]=b,this.pz[l]=x}return this.angle=this.ringAngle[s],this.angleTarget=this.angle,this.liftY=this.ringLift[s],this.liftTarget=this.liftY,this.angVel=0,this.stepIndex=Math.max(0,this.stepIndex-i),this.updateVesselTransform(),!0}pushRingSnapshot(){const t=this.ringHead,i=this.ringPos[t],s=65535/gt[0],u=65535/gt[1],o=65535/gt[2],r=ht[0],c=ht[1],d=ht[2];for(let n=0;n<this.count;n++){const h=Math.max(0,Math.min(65535,(this.px[n]-r)*s|0)),l=Math.max(0,Math.min(65535,(this.py[n]-c)*u|0)),a=Math.max(0,Math.min(65535,(this.pz[n]-d)*o|0));i[n*3]=h,i[n*3+1]=l,i[n*3+2]=a}this.ringAngle[t]=this.angle,this.ringLift[t]=this.liftY,this.ringHead=(this.ringHead+1)%xt,this.ringLen<xt&&this.ringLen++}stepFrame(){if(this.timeScale<=.001){this.updateVesselTransform();return}if(this.timeDirection<0){this.rewindSteps(Math.max(1,Math.round(this.timeScale)))||(this.timeDirection=1);return}const t=this.angle,i=.14*Math.min(1.5,this.timeScale);this.angle+=(this.angleTarget-this.angle)*i,this.liftY+=(this.liftTarget-this.liftY)*.16,this.angVel=(this.angle-t)*60,this.updateVesselTransform();const s=.011*Math.min(1.8,this.timeScale);this.substep(s*.5),this.substep(s*.5),this.stepIndex++,this.pushRingSnapshot()}substep(t){const i=this.count,s=this.px,u=this.py,o=this.pz,r=this.vx,c=this.vy,d=this.vz,n=this.dens,h=this.nearDens,l=this.head,a=this.next;this.h;const b=this.h2,x=this.invH,y=this.material,T=-9.2*y.gravityScale,e=Math.max(.84,1-y.viscosity*t*14),g=y.thermalJitter;for(let E=0;E<i;E++){if(c[E]+=T*t,Math.abs(y.gravityScale)<.05&&(r[E]-=s[E]*.85*t,c[E]-=(u[E]-.65)*.85*t,d[E]-=o[E]*.85*t),g>.001){const N=Math.sin(E*12.9898+this.stepIndex*.37)*43758.5453,$=N-Math.floor(N)-.5,G=N*1.37-Math.floor(N*1.37)-.5;r[E]+=$*g*4*t,c[E]+=(G+(y.gravityScale<0?.35:0))*g*4*t,d[E]+=($-G)*g*4*t}r[E]*=e,c[E]*=e,d[E]*=e}l.fill(-1);for(let E=0;E<i;E++){const N=Math.floor(s[E]*x),$=Math.floor(u[E]*x),G=Math.floor(o[E]*x),lt=Ct(N,$,G);a[E]=l[lt],l[lt]=E}n.fill(0),h.fill(0);for(let E=0;E<i;E++){const N=s[E],$=u[E],G=o[E],lt=Math.floor(N*x),rt=Math.floor($*x),nt=Math.floor(G*x);let tt=0,mt=0;for(let et=-1;et<=1;et++)for(let at=-1;at<=1;at++)for(let vt=-1;vt<=1;vt++){let f=l[Ct(lt+vt,rt+at,nt+et)],M=0;for(;f!==-1&&M++<28;){if(f>E){const w=s[f]-N,S=u[f]-$,F=o[f]-G,k=w*w+S*S+F*F;if(k<b&&k>1e-8){const O=1-Math.sqrt(k)*x,q=O*O,X=q*O;tt+=q,mt+=X,n[f]+=q,h[f]+=X}}f=a[f]}}n[E]+=tt,h[E]+=mt}const m=4.6,v=.082*y.stiffness,_=.145*y.stiffness,P=y.viscosity*.42,B=y.cohesion*.04;for(let E=0;E<i;E++){const N=s[E],$=u[E],G=o[E],lt=r[E],rt=c[E],nt=d[E],tt=v*(n[E]-m),mt=_*h[E],et=Math.floor(N*x),at=Math.floor($*x),vt=Math.floor(G*x);for(let f=-1;f<=1;f++)for(let M=-1;M<=1;M++)for(let w=-1;w<=1;w++){let S=l[Ct(et+w,at+M,vt+f)],F=0;for(;S!==-1&&F++<24;){if(S>E){const k=s[S]-N,O=u[S]-$,q=o[S]-G,X=k*k+O*O+q*q;if(X<b&&X>1e-8){const U=Math.sqrt(X),K=1/U,W=1-U*x,it=v*(n[S]-m),st=_*h[S],Y=((tt+it)*W+(mt+st)*W*W-B*(1-W))*K,j=k*Y,Q=O*Y,ut=q*Y,Mt=(r[S]-lt)*P*W,yt=(c[S]-rt)*P*W,Rt=(d[S]-nt)*P*W;r[E]+=-j+Mt,c[E]+=-Q+yt,d[E]+=-ut+Rt,r[S]+=j-Mt,c[S]+=Q-yt,d[S]+=ut-Rt}}S=a[S]}}}const I=this.cosA,z=this.sinA,L=this.gPos[0],A=this.gPos[1],D=this.gPos[2],R=this.vessel,H=R.height,V=(R.rRim-R.rBase)/H,C=.022,dt=4.8,Z=y.id==="sand"?.62:Math.max(.72,.96-y.viscosity*.4);for(let E=0;E<i;E++){let N=r[E],$=c[E],G=d[E];const lt=N*N+$*$+G*G;if(lt>dt*dt){const at=dt/Math.sqrt(lt);N*=at,$*=at,G*=at}let rt=s[E]+N*t,nt=u[E]+$*t,tt=o[E]+G*t,mt=0;if(R.visible){const at=rt-L,vt=nt-A,f=tt-D;let M=I*at-z*vt,w=z*at+I*vt,S=f;const F=Math.hypot(M,S),k=Math.max(0,Math.min(1,w/H)),O=R.rBase+(R.rRim-R.rBase)*k,q=O-R.wall,X=q+R.wall*.5;let U=!1,K=I*N-z*$,W=z*N+I*$,it=G;if(w>=-C&&w<H){if(F<X&&w>R.base*.5){mt=1;const st=q-C;if(F>st&&F>1e-6){const j=M/F,Q=S/F;M=j*st,S=Q*st;const ut=K*j+it*Q;ut>0&&(K-=1.18*ut*j,it-=1.18*ut*Q),W*=.985,U=!0}const Y=R.base+C;w<Y&&(w=Y,W<0&&(W=-W*.12),K*=.92,it*=.92,U=!0)}else if(F>=X&&F<O+C&&w>=0){const st=O+C;if(F>1e-6){const Y=M/F,j=S/F;M=Y*st,S=j*st;const Q=K*Y+it*j;Q<0&&(K-=1.2*Q*Y,it-=1.2*Q*j),U=!0}}}else if(w>=H&&w<H+C*1.4&&F>=q-C&&F<=O+C){const st=q+R.wall*.5,Y=F-st,j=w-H,Q=Math.hypot(Y,j),ut=R.wall*.5+C;if(Q<ut&&Q>1e-6){const Mt=(ut-Q)/Q,yt=Y/Q,Rt=j/Q,Wt=F+Y*Mt;F>1e-6&&(M=M/F*Wt,S=S/F*Wt),w+=j*Mt;const Dt=(F>1e-6?(K*M+it*S)/F:0)*yt+W*Rt;Dt<0&&(F>1e-6&&(K-=1.12*Dt*yt*(M/F),it-=1.12*Dt*yt*(S/F)),W-=1.12*Dt*Rt),U=!0}}U&&(rt=I*M+z*w+L,nt=-z*M+I*w+A,tt=S+D,N=I*K+z*W+this.angVel*w*.25,$=-z*K+I*W-this.angVel*M*.25,G=it),!U&&w>R.base-.01&&w<H&&F<R.rBase+V*w-R.wall+.01&&(mt=1)}nt<C&&(nt=C,$<0&&($=-$*.08),N*=Z,G*=Z);const et=2.25;rt<-et?(rt=-et,N=Math.abs(N)*.25):rt>et&&(rt=et,N=-Math.abs(N)*.25),tt<-et?(tt=-et,G=Math.abs(G)*.25):tt>et&&(tt=et,G=-Math.abs(G)*.25),nt>Pt[1]-.05&&(nt=Pt[1]-.05,$=-Math.abs($)*.3),s[E]=rt,u[E]=nt,o[E]=tt,r[E]=N,c[E]=$,d[E]=G,this.insideFlag[E]=mt}}getFramePacket(){const t=this.count,i=this.outPts,s=1/gt[0],u=1/gt[1],o=1/gt[2],r=ht[0],c=ht[1],d=ht[2],n=5,h=1/n;let l=0,a=0;for(let T=0;T<t;T++){const e=T*4;i[e]=(this.px[T]-r)*s,i[e+1]=(this.py[T]-c)*u,i[e+2]=(this.pz[T]-d)*o;const g=Math.hypot(this.vx[T],this.vy[T],this.vz[T]);i[e+3]=Math.min(1,g*h),this.insideFlag[T]&&(l++,this.py[T]>a&&(a=this.py[T]))}const b=Math.min(1,l/Math.max(1,this.firstInside))*.8,y=this.vessel.visible&&Math.abs(this.angle)<.035&&Math.abs(this.angVel)<.05&&l>120?a+.008:null;return{points:i,count:t,min:ht,ext:gt,vscale:n,radius:.052,spacing:.036,speedRef:1.8,fill:b,cap:y,glass:{pos:[this.gPos[0],this.gPos[1],this.gPos[2]],rot:this.gRot.slice(),rBase:this.vessel.rBase,rRim:this.vessel.rRim,height:this.vessel.height,base:this.vessel.base,wall:this.vessel.wall,bevel:this.vessel.bevel,visible:this.vessel.visible},angleRad:this.angle}}}const ot={add:(p,t)=>[p[0]+t[0],p[1]+t[1],p[2]+t[2]],sub:(p,t)=>[p[0]-t[0],p[1]-t[1],p[2]-t[2]],mul:(p,t)=>[p[0]*t,p[1]*t,p[2]*t],dot:(p,t)=>p[0]*t[0]+p[1]*t[1]+p[2]*t[2],cross:(p,t)=>[p[1]*t[2]-p[2]*t[1],p[2]*t[0]-p[0]*t[2],p[0]*t[1]-p[1]*t[0]],norm:p=>{const t=Math.hypot(p[0],p[1],p[2])||1;return[p[0]/t,p[1]/t,p[2]/t]}},At=p=>`vec3(${p.map(t=>t.toFixed(5)).join(", ")})`,ne=p=>`vec2(${p.map(t=>t.toFixed(5)).join(", ")})`,Ut=[{dir:[-.7,.36,.62],half:[.16,.55],round:.05,color:[1,.975,.94],gain:26},{dir:[.86,.3,-.42],half:[.05,.6],round:.04,color:[.8,.9,1],gain:30},{dir:[-.8,.26,-.54],half:[.05,.55],round:.04,color:[.82,.9,1],gain:18},{dir:[.05,1,-.12],half:[.55,.34],round:.08,color:[.9,.95,1],gain:4},{dir:[-.62,.2,-.76],half:[.3,.07],round:.06,color:[.62,.78,1],gain:.3}].map(p=>{const t=ot.norm(p.dir),i=Math.abs(t[1])>.9?[1,0,0]:[0,1,0],s=ot.norm(ot.sub(i,ot.mul(t,ot.dot(i,t)))),u=ot.cross(t,s),o=ot.mul(p.color,p.gain),r=ot.mul(o,4*p.half[0]*p.half[1]*Math.max(t[1],0));return{...p,L:t,U:s,V:u,rad:o,irr:r}}),qt=Ut[0],ce=Ut.slice(1).reduce((p,t)=>ot.add(p,t.irr),[0,0,0]),St=`
float sdBox(vec2 p, vec2 b, float r) {
  vec2 q = abs(p) - b + r;
  return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}
float panel(vec3 d, vec3 L, vec3 U, vec3 V, vec2 hs, float rnd, float soft) {
  float t = dot(d, L);
  if (t < 0.05) return 0.0;
  vec2 q = vec2(dot(d, V), dot(d, U)) / t;
  return smoothstep(soft, -soft, sdBox(q, hs, rnd));
}
vec3 studio(vec3 d, float soft) {
  vec3 c = mix(vec3(0.0005, 0.0007, 0.0012), vec3(0.0045, 0.0068, 0.0115), smoothstep(-0.25, 0.9, d.y));
  float e = 0.012 + soft;
${Ut.map(p=>`  c += ${At(p.rad)} * panel(d, ${At(p.L)}, ${At(p.U)}, ${At(p.V)}, ${ne(p.half)}, ${p.round.toFixed(3)}, e);`).join(`
`)}
  return c;
}
vec3 roomDark(vec3 d) {
  return vec3(0.0);
}
const vec3 KEY_L = ${At(qt.L)};
const vec3 KEY_E = ${At(qt.irr)};
const vec3 REST_E = ${At(ce)};
`,zt=`#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
const float BIG = 1.0e9;
const float FAR = 1.0e5;
const float FARHALF = 5.0e4;
const float EPS = 1.0e-4;
uniform vec3 u_eye;
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec3 u_fwd;
uniform vec2 u_tan;
uniform vec2 u_res;
uniform vec3 u_gpos;
uniform mat3 u_grot;
uniform vec4 u_gdim;
uniform vec2 u_gwall;
uniform float u_vesselVisible;

vec3 rayDir(vec2 uv) {
  vec2 n = uv * 2.0 - 1.0;
  return normalize(u_fwd + u_right * (n.x * u_tan.x) + u_up * (n.y * u_tan.y));
}
vec3 toScreen(vec3 P) {
  vec3 v = P - u_eye;
  float z = dot(v, u_fwd);
  float iz = 1.0 / max(z, 1.0e-4);
  return vec3(0.5 + 0.5 * dot(v, u_right) * iz / u_tan.x, 0.5 + 0.5 * dot(v, u_up) * iz / u_tan.y, z);
}
vec3 toLocal(vec3 p) { return (p - u_gpos) * u_grot; }
vec3 dirLocal(vec3 d) { return d * u_grot; }
vec3 toWorld(vec3 p) { return u_grot * p + u_gpos; }
vec3 dirWorld(vec3 d) { return u_grot * d; }

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}
float vnoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x), mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x), f.y);
}
float fresnel(float cosi, float eta) {
  float sint2 = (1.0 - cosi * cosi) / (eta * eta);
  if (sint2 >= 1.0) return 1.0;
  float cost = sqrt(1.0 - sint2);
  float rs = (cosi - eta * cost) / (cosi + eta * cost);
  float rp = (eta * cosi - cost) / (eta * cosi + cost);
  return 0.5 * (rs * rs + rp * rp);
}
`,kt=`
struct Hit { float t; int id; vec3 n; };

float sideHit(vec3 o, vec3 d, float a, float b, float y0, float y1, float tmin) {
  float r0 = a + b * o.y;
  float A = d.x * d.x + d.z * d.z - b * b * d.y * d.y;
  float B = o.x * d.x + o.z * d.z - b * r0 * d.y;
  float C = o.x * o.x + o.z * o.z - r0 * r0;
  if (abs(A) < 1.0e-9) {
    if (abs(B) < 1.0e-9) return BIG;
    float t = -C / (2.0 * B);
    float y = o.y + d.y * t;
    return (t > tmin && y >= y0 && y <= y1) ? t : BIG;
  }
  float disc = B * B - A * C;
  if (disc < 0.0) return BIG;
  float s = sqrt(disc);
  float ta = (-B - s) / A;
  float tb = (-B + s) / A;
  float lo = min(ta, tb);
  float hi = max(ta, tb);
  float y = o.y + d.y * lo;
  if (lo > tmin && y >= y0 && y <= y1) return lo;
  y = o.y + d.y * hi;
  if (hi > tmin && y >= y0 && y <= y1) return hi;
  return BIG;
}
float capHit(vec3 o, vec3 d, float y, float rmin, float rmax, float tmin) {
  if (abs(d.y) < 1.0e-9) return BIG;
  float t = (y - o.y) / d.y;
  if (t <= tmin) return BIG;
  vec2 p = o.xz + d.xz * t;
  float r2 = dot(p, p);
  return (r2 >= rmin * rmin && r2 <= rmax * rmax) ? t : BIG;
}
vec3 gNormal(vec3 p, int id) {
  float H = u_gdim.z;
  float tb = u_gdim.w;
  float b = (u_gdim.y - u_gdim.x) / H;
  float w = u_gwall.y;
  float r = length(p.xz);
  vec2 dxz = r > 1.0e-6 ? p.xz / r : vec2(1.0, 0.0);
  vec3 rad = normalize(vec3(dxz.x, -b, dxz.y));
  vec3 up = vec3(0.0, 1.0, 0.0);
  if (id == 1) {
    float kt = smoothstep(H - w, H, p.y);
    float kb = smoothstep(w, 0.0, p.y);
    return normalize(rad + up * (kt - kb + 0.17 * (2.0 * p.y / H - 1.0)));
  }
  if (id == 2) {
    float k = smoothstep(u_gdim.x - w, u_gdim.x, r);
    return normalize(rad * k - up);
  }
  if (id == 3) {
    float ro = u_gdim.y;
    float ri = ro - u_gwall.x;
    float ko = smoothstep(ro - w, ro, r);
    float ki = smoothstep(ri + w, ri, r);
    return normalize(up + rad * ko - rad * ki);
  }
  if (id == 4) {
    float kt = smoothstep(H - w, H, p.y);
    float kb = smoothstep(tb + 3.0 * w, tb, p.y);
    return normalize(up * kt + up * kb - rad);
  }
  float ri = u_gdim.x - u_gwall.x + b * tb;
  float k = smoothstep(ri - 3.0 * w, ri, r);
  return normalize(up - rad * k);
}
Hit nextHit(vec3 o, vec3 d, float tmin) {
  Hit h;
  h.t = BIG;
  h.id = 0;
  h.n = vec3(0.0, 1.0, 0.0);
  if (u_vesselVisible < 0.5) return h;
  float H = u_gdim.z;
  float tb = u_gdim.w;
  float ao = u_gdim.x;
  float b = (u_gdim.y - u_gdim.x) / H;
  float ai = ao - u_gwall.x;
  float t = sideHit(o, d, ao, b, 0.0, H, tmin);
  if (t < h.t) { h.t = t; h.id = 1; }
  t = capHit(o, d, 0.0, 0.0, ao, tmin);
  if (t < h.t) { h.t = t; h.id = 2; }
  t = capHit(o, d, H, ai + b * H, ao + b * H, tmin);
  if (t < h.t) { h.t = t; h.id = 3; }
  t = sideHit(o, d, ai, b, tb, H, tmin);
  if (t < h.t) { h.t = t; h.id = 4; }
  t = capHit(o, d, tb, 0.0, ai + b * tb, tmin);
  if (t < h.t) { h.t = t; h.id = 5; }
  if (h.id != 0) h.n = gNormal(o + d * h.t, h.id);
  return h;
}
`,Lt=`
const vec3 TABLE_ALBEDO = vec3(0.0020, 0.0023, 0.0029);
float tablePool(vec3 P) { return 1.0 / (1.0 + dot(P.xz, P.xz) / 9.5); }
vec3 tableApprox(vec3 P, vec3 rd) {
  float cosv = clamp(-rd.y, 0.0, 1.0);
  float F = 0.04 + 0.96 * pow(1.0 - cosv, 5.0);
  vec3 R = vec3(rd.x, -rd.y, rd.z);
  vec3 spec = min(studio(R, 0.05), vec3(0.45));
  vec3 diff = TABLE_ALBEDO * (KEY_E + REST_E);
  return (diff + spec * F) * tablePool(P);
}
`,It=`
uniform sampler2D u_back;
vec3 behind(vec3 P, vec3 d) {
  if (d.y < -1.0e-4) {
    float t = -P.y / d.y;
    if (t > -1.0e-3) {
      vec3 X = P + d * max(t, 0.0);
      vec3 approx = tableApprox(X, d);
      vec3 s = toScreen(X);
      if (s.z > 0.0) {
        vec2 e = min(s.xy, 1.0 - s.xy);
        float inside = smoothstep(0.0, 0.05, min(e.x, e.y));
        if (inside > 0.0) return mix(approx, textureLod(u_back, s.xy, 0.0).rgb, inside);
      }
      return approx;
    }
  }
  return studio(d, 0.0);
}
vec3 glassSimple(vec3 o, vec3 d, Hit h) {
  vec3 nf = dot(d, h.n) < 0.0 ? h.n : -h.n;
  float c = clamp(-dot(d, nf), 0.0, 1.0);
  float F = fresnel(c, 1.5);
  vec3 col = F * studio(dirWorld(reflect(d, nf)), 0.0);
  vec3 through = studio(dirWorld(d), 0.02);
  Hit h2 = nextHit(o, d, h.t + 0.05);
  if (h2.id != 0) {
    vec3 n2 = dot(d, h2.n) < 0.0 ? h2.n : -h2.n;
    float F2 = fresnel(clamp(-dot(d, n2), 0.0, 1.0), 1.5);
    through += F2 * studio(dirWorld(reflect(d, n2)), 0.0);
  }
  return col + (1.0 - F) * through * vec3(0.92, 0.96, 0.97);
}
`,ft=`#version 300 es
out vec2 v_uv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  v_uv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`,Nt=`#version 300 es
precision highp float;
layout(location = 0) in vec4 a_p;
uniform vec3 u_eye;
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec3 u_fwd;
uniform vec2 u_tan;
uniform vec3 u_pmin;
uniform vec3 u_pext;
uniform float u_vscale;
uniform float u_radius;
uniform float u_mirror;
uniform vec3 u_gpos;
uniform mat3 u_grot;
uniform vec4 u_gdim;
uniform vec2 u_gwall;
uniform float u_vesselVisible;
out vec2 v_c;
out vec3 v_view;
out float v_tag;
void main() {
  vec3 w = u_pmin + a_p.xyz * u_pext;
  vec3 l = (w - u_gpos) * u_grot;
  float b = (u_gdim.y - u_gdim.x) / u_gdim.z;
  float ri = u_gdim.x - u_gwall.x + b * l.y;
  float m = 0.35 * u_radius;
  bool inside = u_vesselVisible > 0.5 && l.y > u_gdim.w - m && l.y < u_gdim.z && length(l.xz) < ri + m;
  float speed = a_p.w * u_vscale;
  v_tag = (speed + 1.0) * (inside ? -1.0 : 1.0);
  if (u_mirror > 0.5) w.y = -w.y;
  vec3 v = w - u_eye;
  vec3 c = vec3(dot(v, u_right), dot(v, u_up), dot(v, u_fwd));
  v_view = c;
  vec2 corner = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1)) * 2.0 - 1.0;
  v_c = corner;
  if (c.z < 0.05) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }
  vec2 xy = c.xy + corner * u_radius * 1.15;
  gl_Position = vec4(xy.x / u_tan.x, xy.y / u_tan.y, 0.0, c.z);
}`,le=`#version 300 es
precision highp float;
in vec2 v_c;
in vec3 v_view;
in float v_tag;
uniform vec2 u_tan;
uniform vec2 u_res;
uniform float u_radius;
uniform vec2 u_zrange;
uniform vec3 u_eye;
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec3 u_fwd;
uniform float u_cap;
out vec4 o_color;
void main() {
  vec2 ndc = gl_FragCoord.xy / u_res * 2.0 - 1.0;
  vec3 rd = normalize(vec3(ndc * u_tan, 1.0));
  float b = dot(v_view, rd);
  float disc = u_radius * u_radius - (dot(v_view, v_view) - b * b);
  if (disc < 0.0) discard;
  float sq = sqrt(disc);
  float t = b - sq;
  if (v_tag < 0.0 && u_cap < 1.0e4) {
    float ry = dot(vec3(u_right.y, u_up.y, u_fwd.y), rd);
    if (u_eye.y + ry * t > u_cap) {
      if (ry >= 0.0) discard;
      float tp = (u_cap - u_eye.y) / ry;
      if (tp > b + sq) discard;
      t = tp;
    }
  }
  gl_FragDepth = clamp((t - u_zrange.x) / (u_zrange.y - u_zrange.x), 0.0, 1.0);
  o_color = vec4(t, v_tag, 0.0, 1.0);
}`,he=`#version 300 es
precision highp float;
in vec2 v_c;
in vec3 v_view;
in float v_tag;
uniform vec2 u_tan;
uniform vec2 u_res;
uniform float u_radius;
uniform float u_tnorm;
uniform vec3 u_eye;
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec3 u_fwd;
uniform float u_cap;
out vec4 o_color;
void main() {
  vec2 ndc = gl_FragCoord.xy / u_res * 2.0 - 1.0;
  vec3 rd = normalize(vec3(ndc * u_tan, 1.0));
  float b = dot(v_view, rd);
  float disc = u_radius * u_radius - (dot(v_view, v_view) - b * b);
  if (disc < 0.0) discard;
  float sq = sqrt(disc);
  float t0 = b - sq;
  float t1 = b + sq;
  if (v_tag < 0.0 && u_cap < 1.0e4) {
    float ry = dot(vec3(u_right.y, u_up.y, u_fwd.y), rd);
    if (abs(ry) > 1.0e-5) {
      float tp = (u_cap - u_eye.y) / ry;
      if (ry < 0.0) t0 = max(t0, tp);
      else t1 = min(t1, tp);
    } else if (u_eye.y > u_cap) discard;
    if (t1 <= t0) discard;
  }
  o_color = vec4((t1 - t0) * u_tnorm, 0.0, 0.0, 1.0);
}`,ue=`#version 300 es
precision highp float;
in vec2 v_c;
in vec3 v_view;
in float v_tag;
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec3 u_fwd;
uniform vec3 u_matTint;
layout(location = 0) out vec4 o_color;
layout(location = 1) out vec4 o_dist;
${St}
void main() {
  float r2 = dot(v_c, v_c) * 1.3225;
  if (r2 > 1.0) discard;
  vec3 nv = vec3(v_c * 1.15, -sqrt(1.0 - r2));
  vec3 n = normalize(u_right * nv.x + u_up * nv.y + u_fwd * nv.z);
  vec3 rd = normalize(u_right * v_view.x + u_up * v_view.y + u_fwd * v_view.z);
  vec3 nm = vec3(n.x, -n.y, n.z);
  vec3 rm = vec3(rd.x, -rd.y, rd.z);
  float c = clamp(-dot(rm, nm), 0.0, 1.0);
  float F = 0.02 + 0.98 * pow(1.0 - c, 5.0);
  vec3 col = studio(reflect(rm, nm), 0.03) * F + studio(rm, 0.05) * (1.0 - F) * u_matTint;
  float a = smoothstep(1.0, 0.7, r2);
  o_color = vec4(col * a, a);
  o_dist = vec4(0.0);
}`,fe=`#version 300 es
precision highp float;
layout(location = 0) in vec4 a_p;
uniform vec3 u_pmin;
uniform vec3 u_pext;
uniform float u_radius;
uniform vec4 u_rect;
uniform vec3 u_keyL;
uniform vec3 u_gpos;
uniform mat3 u_grot;
uniform vec4 u_gdim;
uniform vec2 u_gwall;
uniform float u_vesselVisible;
out vec2 v_c;
out float v_w;
void main() {
  vec3 w = u_pmin + a_p.xyz * u_pext;
  vec3 l = (w - u_gpos) * u_grot;
  float b = (u_gdim.y - u_gdim.x) / u_gdim.z;
  float ri = u_gdim.x - u_gwall.x + b * l.y;
  bool inside = u_vesselVisible > 0.5 && l.y > u_gdim.w - 0.3 * u_radius && l.y < u_gdim.z && length(l.xz) < ri + 0.3 * u_radius;
  vec2 corner = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1)) * 2.0 - 1.0;
  v_c = corner;
  vec2 xz = w.xz;
  float weight = 1.0;
  if (u_rect.w < 0.5) {
    weight = (1.0 - smoothstep(1.5 * u_radius, 3.5 * u_radius, w.y)) * (inside ? 0.0 : 1.0);
  } else {
    xz -= u_keyL.xz * (max(w.y, 0.0) / max(u_keyL.y, 0.05));
    weight = inside ? 0.0 : 1.0;
  }
  v_w = weight;
  if (weight <= 0.0) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }
  vec2 p = (xz + corner * u_radius * 2.0 - u_rect.xy) / u_rect.z;
  gl_Position = vec4(p, 0.0, 1.0);
}`,de=`#version 300 es
precision highp float;
in vec2 v_c;
in float v_w;
uniform float u_gain;
out vec4 o_color;
void main() {
  float r2 = dot(v_c, v_c);
  if (r2 > 1.0) discard;
  float k = (1.0 - r2) * (1.0 - r2) * v_w * u_gain;
  o_color = vec4(k, k, 0.0, 1.0);
}`,me=`${zt}${kt}
in vec2 v_uv;
uniform sampler2D u_raw;
out vec4 o_color;
void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  vec2 w = texelFetch(u_raw, px, 0).rg;
  float z = w.r;
  if (z > FARHALF) { o_color = vec4(FAR); return; }
  if (w.g < 0.0 && u_vesselVisible > 0.5) {
    vec3 o = toLocal(u_eye);
    vec3 d = dirLocal(rayDir(v_uv));
    Hit h1 = nextHit(o, d, 0.0);
    if (h1.id == 0) z = FAR;
    else if (h1.id < 4) {
      Hit h2 = nextHit(o, d, h1.t + EPS);
      if (h2.id >= 4) {
        Hit hb = nextHit(o, d, h2.t + EPS);
        z = max(z, h2.t);
        if (hb.id >= 4 && z > hb.t) z = FAR;
      } else z = FAR;
    } else if (z > h1.t) z = FAR;
  }
  o_color = vec4(z);
}`,ve=`#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 v_uv;
uniform sampler2D u_z;
uniform sampler2D u_raw;
uniform ivec2 u_dir;
uniform float u_radius;
uniform float u_pxUnit;
uniform float u_world;
uniform float u_calm;
uniform float u_speedRef;
out vec4 o_color;
const int TAPS = 24;
void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  float zc = texelFetch(u_z, px, 0).r;
  if (zc > 5.0e4) { o_color = vec4(1.0e5); return; }
  float speed = abs(texelFetch(u_raw, px, 0).g) - 1.0;
  float reach = u_world * (1.0 + u_calm * (1.0 - smoothstep(0.0, u_speedRef, speed)));
  float pxr = clamp(reach * u_pxUnit / zc, 1.0, 56.0);
  float stride = max(1.0, pxr / float(TAPS));
  float sigma = pxr * 0.5;
  float delta = 6.0 * u_radius;
  float mu = 0.6 * u_radius;
  float upper = zc + delta;
  float lower = zc - delta;
  float sum = zc;
  float wsum = 1.0;
  for (int i = 1; i <= TAPS; i++) {
    float off = float(i) * stride;
    if (off > pxr) break;
    float w = exp(-off * off / (2.0 * sigma * sigma));
    ivec2 o = u_dir * int(off + 0.5);
    float za = texelFetch(u_z, px + o, 0).r;
    float zb = texelFetch(u_z, px - o, 0).r;
    float wa = w;
    float wb = w;
    if (za > upper) wa = 0.0;
    else if (za < lower) za = zc - mu;
    else { upper = max(upper, za + delta); lower = min(lower, za - delta); }
    if (zb > upper) wb = 0.0;
    else if (zb < lower) zb = zc - mu;
    else { upper = max(upper, zb + delta); lower = min(lower, zb - delta); }
    sum += za * wa + zb * wb;
    wsum += wa + wb;
  }
  o_color = vec4(sum / wsum);
}`,pe=`#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_src;
uniform vec2 u_step;
out vec4 o_color;
void main() {
  vec4 c = texture(u_src, v_uv) * 0.227027;
  c += (texture(u_src, v_uv + u_step * 1.384615) + texture(u_src, v_uv - u_step * 1.384615)) * 0.316216;
  c += (texture(u_src, v_uv + u_step * 3.230769) + texture(u_src, v_uv - u_step * 3.230769)) * 0.070270;
  o_color = c;
}`,ge=`${zt}${St}${kt}${Lt}${It}
in vec2 v_uv;
layout(location = 0) out vec4 o_color;
layout(location = 1) out vec4 o_dist;
void main() {
  o_color = vec4(0.0);
  o_dist = vec4(0.0);
  vec3 rd = rayDir(v_uv);
  if (rd.y > -1.0e-4) return;
  float t = -u_eye.y / rd.y;
  vec3 P = u_eye + rd * t;
  vec3 o = toLocal(P);
  vec3 d = dirLocal(vec3(rd.x, -rd.y, rd.z));
  Hit h = nextHit(o, d, 1.0e-3);
  if (h.id == 0) return;
  o_color = vec4(glassSimple(o, d, h), 1.0);
  o_dist = vec4(h.t);
}`,_e=`${zt}${St}${kt}${Lt}
in vec2 v_uv;
uniform sampler2D u_refl;
uniform sampler2D u_rdist;
uniform sampler2D u_tmap;
uniform vec4 u_tmapRect;
uniform float u_fill;
uniform float u_hasWater;
out vec4 o_color;

float glassLight(vec3 P) {
  if (u_vesselVisible < 0.5) return 1.0;
  vec3 o = toLocal(P + vec3(0.0, 1.0e-3, 0.0));
  vec3 d = dirLocal(KEY_L);
  float dd = dot(d.xz, d.xz);
  if (dd < 1.0e-6) return 1.0;
  float ts = -dot(o.xz, d.xz) / dd;
  if (ts < 0.0) return 1.0;
  vec3 q = o + d * ts;
  float H = u_gdim.z;
  float ro = mix(u_gdim.x, u_gdim.y, clamp(q.y / H, 0.0, 1.0));
  float rho = length(q.xz) / ro;
  float s = 0.03 + 0.07 * ts;
  float inY = smoothstep(-s, s, q.y) * (1.0 - smoothstep(H - s, H + s, q.y));
  float edge = 1.0 - smoothstep(1.0 - s, 1.0 + s, rho);
  float wall = smoothstep(0.6, 0.98, rho);
  float level = u_gdim.w + u_fill * (H - u_gdim.w);
  float lens = max(1.0 - smoothstep(u_gdim.w - 0.02, u_gdim.w + 0.02, q.y), u_fill > 0.02 ? 1.0 - smoothstep(level - 0.04, level + 0.04, q.y) : 0.0);
  float core = exp(-rho * rho / 0.05) * mix(0.18, 1.0, lens);
  float cover = edge * inY;
  return 1.0 - cover * (0.22 + 0.5 * wall) + cover * core * 1.75;
}
float contactDist(vec3 P) {
  if (u_vesselVisible < 0.5) return 9.0;
  vec3 a = u_gpos;
  vec3 ab = u_grot[1] * u_gdim.z;
  float k = clamp(dot(P - a, ab) / dot(ab, ab), 0.0, 1.0);
  return length(P - (a + ab * k)) - mix(u_gdim.x, u_gdim.y, k);
}
vec4 mirrored(vec2 uv) {
  vec2 px = 1.0 / u_res;
  float d0 = texture(u_rdist, uv).r;
  float rad = (1.2 + 18.0 * d0) * u_res.y / 800.0;
  vec4 acc = vec4(0.0);
  for (int i = 0; i < 8; i++) {
    float fi = float(i);
    float a = fi * 2.399963;
    float r = sqrt((fi + 0.5) / 8.0) * rad;
    acc += texture(u_refl, uv + vec2(cos(a), sin(a)) * r * px);
  }
  return acc / 8.0 * mix(1.0, 0.5, smoothstep(0.0, 1.6, d0));
}
vec3 table(vec3 P, vec3 rd, vec2 uv) {
  float g1 = vnoise(P.xz * 2.3);
  float g2 = vnoise(P.xz * 23.0 + 11.0);
  float g3 = vnoise(P.xz * 23.0 + 47.0);
  float rough = 0.035 + 0.03 * g1;
  float cosv = clamp(-rd.y, 0.0, 1.0);
  float F = 0.04 + 0.96 * pow(1.0 - cosv, 5.0);
  vec3 R = normalize(vec3(rd.x, -rd.y, rd.z) + vec3(g2 - 0.5, 0.0, g3 - 0.5) * 0.008);
  vec3 spec = min(studio(R, rough), vec3(0.42));
  vec4 m = mirrored(uv);
  spec = spec * (1.0 - m.a) + m.rgb;
  float wet = 0.0;
  float ws = 1.0;
  if (u_hasWater > 0.5) {
    vec2 muv = (P.xz - u_tmapRect.xy) / (2.0 * u_tmapRect.z) + 0.5;
    if (muv.x > 0.0 && muv.x < 1.0 && muv.y > 0.0 && muv.y < 1.0) {
      vec2 wm = textureLod(u_tmap, muv, 0.0).rg;
      wet = smoothstep(0.05, 0.4, wm.r);
      vec2 ld = normalize(KEY_L.xz) * u_tmapRect.w * 2.5;
      float slope = textureLod(u_tmap, muv + ld, 0.0).g - textureLod(u_tmap, muv - ld, 0.0).g;
      ws = clamp(1.0 - 0.10 * min(wm.g, 4.0) + 0.55 * slope, 0.35, 3.2);
    }
  }
  float cd = contactDist(P);
  float ao = 1.0 - 0.8 * exp(-max(cd, 0.0) / 0.09) * step(-0.5, cd);
  if (cd < 0.0) ao = 0.2;
  vec3 E = KEY_E * glassLight(P) * ws + REST_E * ao;
  vec3 diff = TABLE_ALBEDO * (1.0 + 0.35 * (g1 - 0.5)) * E * (1.0 - 0.3 * wet);
  return (diff + spec * F * (1.0 - 0.92 * wet)) * tablePool(P);
}
void main() {
  vec3 rd = rayDir(v_uv);
  vec3 col = roomDark(rd);
  float depth = 60.0;
  if (rd.y < -1.0e-4) {
    float t = -u_eye.y / rd.y;
    vec3 P = u_eye + rd * t;
    depth = min(t, 60.0);
    // Dissolve table smoothly into pure #000000 negative space at the periphery
    float edgeFade = smoothstep(3.8, 12.5, length(P.xz));
    col = mix(table(P, rd, v_uv), vec3(0.0), edgeFade);
  }
  o_color = vec4(col, depth);
}`,be=`${zt}${St}${kt}${Lt}${It}
in vec2 v_uv;
out vec4 o_color;
const vec3 GLASS_SIGMA = vec3(0.9, 0.25, 0.42);
void main() {
  vec3 o = toLocal(u_eye);
  vec3 d = dirLocal(rayDir(v_uv));
  Hit h1 = nextHit(o, d, 0.0);
  if (h1.id == 0) discard;
  Hit hb = h1;
  if (h1.id < 4) {
    Hit h2 = nextHit(o, d, h1.t + EPS);
    if (h2.id < 4) discard;
    hb = nextHit(o, d, h2.t + EPS);
    if (hb.id < 4) discard;
  }
  vec3 p = o + d * hb.t;
  vec3 nf = dot(d, hb.n) < 0.0 ? hb.n : -hb.n;
  float cosi = clamp(-dot(d, nf), 0.0, 1.0);
  float F = fresnel(cosi, 1.5);
  vec3 refl = studio(dirWorld(reflect(d, nf)), 0.0) * 0.8;
  vec3 dg = refract(d, nf, 1.0 / 1.5);
  vec3 col = F * refl;
  float thr = 1.0 - F;
  float path = 0.0;
  for (int i = 0; i < 3; i++) {
    Hit h = nextHit(p, dg, EPS);
    if (h.id == 0) break;
    p += dg * h.t;
    path += h.t;
    vec3 n = dot(dg, h.n) > 0.0 ? -h.n : h.n;
    float c = clamp(-dot(dg, n), 0.0, 1.0);
    float Fo = fresnel(c, 1.0 / 1.5);
    vec3 t = refract(dg, n, 1.5);
    if (Fo < 0.999 && dot(t, t) > 0.0) {
      col += thr * (1.0 - Fo) * behind(toWorld(p), dirWorld(normalize(t))) * exp(-GLASS_SIGMA * path);
      thr *= Fo;
      if (thr < 0.03) break;
    }
    dg = reflect(dg, n);
  }
  o_color = vec4(col, hb.t);
}`,ye=`${zt}${St}${kt}${Lt}${It}
in vec2 v_uv;
uniform sampler2D u_scene;
uniform sampler2D u_raw;
uniform sampler2D u_wz;
uniform float u_radius;
uniform float u_hasWater;
uniform vec3 u_matParams; // ior, metallic, emissive
out vec4 o_color;
const vec3 GLASS_SIGMA = vec3(0.9, 0.25, 0.42);
vec2 clampUv(vec2 uv) { return clamp(uv, vec2(0.002), vec2(0.998)); }
void main() {
  vec3 rd = rayDir(v_uv);
  vec3 o = toLocal(u_eye);
  vec3 d = dirLocal(rd);
  Hit h1 = nextHit(o, d, 0.0);
  if (h1.id == 0 || h1.id >= 4) discard;
  ivec2 px = ivec2(gl_FragCoord.xy);
  float wz = FAR;
  bool winside = false;
  if (u_hasWater > 0.5) {
    wz = texelFetch(u_wz, px, 0).r;
    winside = texelFetch(u_raw, px, 0).g < 0.0;
  }
  bool water = wz < FARHALF;
  if (water && !winside && wz < h1.t - 0.5 * u_radius) discard;
  Hit h2 = nextHit(o, d, h1.t + EPS);
  bool wet = water && winside && h2.id >= 4 && wz - h2.t < 0.65 * u_radius;
  float nCav = wet ? u_matParams.x : 1.0;

  vec3 p = o + d * h1.t;
  vec3 n1 = dot(d, h1.n) < 0.0 ? h1.n : -h1.n;
  float c1 = clamp(-dot(d, n1), 0.0, 1.0);
  float F1 = fresnel(c1, 1.5);
  vec3 col = F1 * behind(toWorld(p), dirWorld(reflect(d, n1)));
  vec3 dg = refract(d, n1, 1.0 / 1.5);
  float thr = 1.0 - F1;
  float path = 0.0;
  for (int i = 0; i < 3; i++) {
    Hit h = nextHit(p, dg, EPS);
    if (h.id == 0) break;
    p += dg * h.t;
    path += h.t;
    bool cav = h.id >= 4;
    float n2 = cav ? nCav : 1.0;
    vec3 n = dot(dg, h.n) > 0.0 ? -h.n : h.n;
    float c = clamp(-dot(dg, n), 0.0, 1.0);
    float Fo = fresnel(c, n2 / 1.5);
    vec3 t = refract(dg, n, 1.5 / n2);
    if (Fo < 0.999 && dot(t, t) > 0.0) {
      t = normalize(t);
      vec3 beyond;
      if (cav) {
        vec3 X = p;
        if (!wet) {
          Hit hc = nextHit(p, t, EPS);
          float L = hc.id == 0 ? (t.y > 1.0e-4 ? (u_gdim.z - p.y) / t.y : 0.5) : hc.t;
          if (water && wz > h2.t) L = min(L, wz - h2.t);
          X = p + t * L;
        }
        beyond = textureLod(u_scene, clampUv(toScreen(toWorld(X)).xy), 0.0).rgb;
      } else {
        beyond = behind(toWorld(p), dirWorld(t));
      }
      col += thr * (1.0 - Fo) * beyond * exp(-GLASS_SIGMA * path);
      thr *= Fo;
      if (thr < 0.03) break;
    }
    dg = reflect(dg, n);
  }
  o_color = vec4(col, h1.t);
}`,xe=`${zt}${St}${kt}${Lt}${It}
in vec2 v_uv;
uniform sampler2D u_scene;
uniform sampler2D u_raw;
uniform sampler2D u_wz;
uniform sampler2D u_thick;
uniform float u_radius;
uniform float u_cap;
uniform vec3 u_waterSigma;
uniform vec3 u_matTint;
uniform vec3 u_matParams; // ior, metallic, emissive
out vec4 o_color;
const vec3 GLASS_SIGMA = vec3(0.9, 0.25, 0.42);

vec2 clampUv(vec2 uv) { return clamp(uv, vec2(0.002), vec2(0.998)); }
vec3 posAt(ivec2 p, float z) { return u_eye + rayDir((vec2(p) + 0.5) / u_res) * z; }

vec3 throughWall(vec3 p, vec3 d, vec3 n, float nIn) {
  vec3 nf = dot(d, n) < 0.0 ? n : -n;
  float cosi = clamp(-dot(d, nf), 0.0, 1.0);
  float F = fresnel(cosi, 1.5 / nIn);
  vec3 col = F * studio(dirWorld(reflect(d, nf)), 0.0) * 0.7;
  vec3 dg = refract(d, nf, nIn / 1.5);
  float thr = 1.0 - F;
  float path = 0.0;
  for (int i = 0; i < 3; i++) {
    Hit h = nextHit(p, dg, EPS);
    if (h.id == 0) break;
    p += dg * h.t;
    path += h.t;
    vec3 nn = dot(dg, h.n) > 0.0 ? -h.n : h.n;
    float c = clamp(-dot(dg, nn), 0.0, 1.0);
    float n2 = h.id >= 4 ? nIn : 1.0;
    float Fo = fresnel(c, n2 / 1.5);
    vec3 t = refract(dg, nn, 1.5 / n2);
    if (Fo < 0.999 && dot(t, t) > 0.0) {
      col += thr * (1.0 - Fo) * behind(toWorld(p), dirWorld(normalize(t))) * exp(-GLASS_SIGMA * path);
      thr *= Fo;
      if (thr < 0.03) break;
    }
    dg = reflect(dg, nn);
  }
  return col;
}
vec3 insidePath(vec3 p, vec3 d, float T, float nFluid, out float wpath) {
  p += d * 2.0e-3;
  Hit hc = nextHit(p, d, 0.0);
  float tc = hc.id == 0 ? BIG : hc.t;
  if (T >= 0.55 * tc) {
    wpath = tc;
    return throughWall(p + d * tc, d, hc.n, nFluid);
  }
  wpath = T;
  vec3 q = p + d * T;
  vec3 upL = dirLocal(vec3(0.0, 1.0, 0.0));
  vec3 ns = dot(d, upL) > 0.0 ? -upL : upL;
  vec3 da = refract(d, ns, nFluid);
  if (dot(da, da) < 1.0e-8) {
    vec3 dr = reflect(d, ns);
    Hit hr = nextHit(q, dr, EPS);
    if (hr.id == 0) return behind(toWorld(q), dirWorld(dr));
    wpath += hr.t;
    return throughWall(q + dr * hr.t, dr, hr.n, nFluid);
  }
  da = normalize(da);
  Hit ha = nextHit(q, da, EPS);
  if (ha.id == 0) return behind(toWorld(q), dirWorld(da));
  return throughWall(q + da * ha.t, da, ha.n, 1.0);
}
void main() {
  vec4 scene = texture(u_scene, v_uv);
  ivec2 px = ivec2(gl_FragCoord.xy);
  float z = texelFetch(u_wz, px, 0).r;
  if (z > FARHALF) { o_color = scene; return; }
  float tag = texelFetch(u_raw, px, 0).g;
  bool inside = tag < 0.0 && u_vesselVisible > 0.5;
  vec3 rd = rayDir(v_uv);
  vec3 ol = toLocal(u_eye);
  vec3 dl = dirLocal(rd);
  Hit h1 = nextHit(ol, dl, 0.0);
  float tin = -1.0;
  vec3 nin = vec3(0.0, 1.0, 0.0);
  bool viaWall = false;
  if (h1.id != 0 && h1.id < 4) {
    Hit h2 = nextHit(ol, dl, h1.t + EPS);
    if (h2.id >= 4) { tin = h2.t; nin = h2.n; viaWall = true; }
  }
  if (inside && viaWall) z = max(z, tin);
  float wc = (inside && viaWall) ? 1.0 - smoothstep(0.15 * u_radius, 0.9 * u_radius, z - tin) : 0.0;

  vec3 Pc = u_eye + rd * z;
  float zl = texelFetch(u_wz, px + ivec2(-1, 0), 0).r;
  float zr = texelFetch(u_wz, px + ivec2(1, 0), 0).r;
  float zd = texelFetch(u_wz, px + ivec2(0, -1), 0).r;
  float zu = texelFetch(u_wz, px + ivec2(0, 1), 0).r;
  float zraw = texelFetch(u_wz, px, 0).r;
  float lim = 2.5 * u_radius;
  vec3 ddx;
  vec3 ddy;
  bool okl = abs(zl - zraw) < lim;
  bool okr = abs(zr - zraw) < lim;
  bool okd = abs(zd - zraw) < lim;
  bool oku = abs(zu - zraw) < lim;
  vec3 P0 = u_eye + rd * zraw;
  if (okl && okr) ddx = (posAt(px + ivec2(1, 0), zr) - posAt(px + ivec2(-1, 0), zl)) * 0.5;
  else if (okr) ddx = posAt(px + ivec2(1, 0), zr) - P0;
  else if (okl) ddx = P0 - posAt(px + ivec2(-1, 0), zl);
  else ddx = u_right * (zraw * 2.0 * u_tan.x / u_res.x);
  if (okd && oku) ddy = (posAt(px + ivec2(0, 1), zu) - posAt(px + ivec2(0, -1), zd)) * 0.5;
  else if (oku) ddy = posAt(px + ivec2(0, 1), zu) - P0;
  else if (okd) ddy = P0 - posAt(px + ivec2(0, -1), zd);
  else ddy = u_up * (zraw * 2.0 * u_tan.y / u_res.y);
  vec3 N = normalize(cross(ddx, ddy));
  if (dot(N, rd) > 0.0) N = -N;
  if (wc > 0.0) N = normalize(mix(N, dirWorld(-nin), wc));
  if (dot(N, rd) > -0.02) N = normalize(N - rd * (dot(N, rd) + 0.02));

  float nFluid = u_matParams.x;
  float metallic = u_matParams.y;
  float emissive = u_matParams.z;
  float cosv = clamp(-dot(rd, N), 0.0, 1.0);
  float F = mix(fresnel(cosv, nFluid), 0.92, metallic) * (1.0 - wc * (1.0 - metallic));
  vec3 R = reflect(rd, N);
  vec3 refl;
  if (inside) refl = studio(R, 0.0) * 0.9;
  else {
    vec3 ro = toLocal(Pc);
    vec3 rl = dirLocal(R);
    Hit hg = nextHit(ro, rl, 2.0e-3);
    refl = hg.id != 0 ? glassSimple(ro, rl, hg) : behind(Pc, R);
  }
  refl *= mix(vec3(1.0), u_matTint, metallic * 0.75);

  vec3 dt = normalize(refract(rd, N, 1.0 / max(1.01, nFluid)));
  float T = max(texture(u_thick, v_uv).r, 0.0);
  float wpath = T;
  vec3 trans;
  if (inside) {
    trans = insidePath(toLocal(Pc), dirLocal(dt), T, nFluid, wpath);
    wpath = min(wpath, 4.0);
  } else {
    float tt = dt.y < -1.0e-4 ? -Pc.y / dt.y : BIG;
    if (tt < max(2.2 * T, 5.0 * u_radius)) {
      vec3 X = Pc + dt * tt;
      trans = textureLod(u_scene, clampUv(toScreen(X).xy), 0.0).rgb;
      wpath = min(tt, T);
    } else {
      vec3 q = Pc + dt * T;
      vec3 nb = normalize(N - 2.0 * dot(N, dt) * dt);
      vec3 da = refract(dt, -nb, nFluid);
      if (dot(da, da) < 1.0e-8) da = reflect(dt, -nb);
      da = normalize(da);
      vec3 far = behind(q, da);
      vec3 near = textureLod(u_scene, clampUv(toScreen(q + da * 0.8).xy), 0.0).rgb;
      trans = mix(far, near, smoothstep(0.86, 0.985, dot(da, rd)));
    }
  }
  vec3 col = refl * F + trans * exp(-u_waterSigma * wpath) * (1.0 - F);
  col += u_matTint * emissive * (0.45 + 0.85 * (1.0 - cosv) + 0.35 * min(T, 1.5));
  if (wc > 0.0 && u_cap < 1.0e4) {
    float dy = Pc.y - u_cap;
    float line = exp(-dy * dy / 0.00006) * wc;
    float under = exp(-(dy + 0.022) * (dy + 0.022) / 0.0004) * wc;
    col *= 1.0 - 0.45 * under;
    col += line * (studio(reflect(rd, normalize(N + vec3(0.0, 0.9, 0.0))), 0.04) * 0.5 + REST_E * 0.004);
  }
  o_color = vec4(col, min(scene.a, z));
}`,we=`#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_src;
uniform vec2 u_texel;
uniform float u_knee;
out vec4 o_color;
vec3 pick(vec2 uv) {
  vec3 c = texture(u_src, uv).rgb;
  if (u_knee > 0.0) {
    float l = max(c.r, max(c.g, c.b));
    c *= smoothstep(u_knee, u_knee * 3.0, l);
    c = min(c, vec3(24.0));
  }
  return c;
}
void main() {
  vec3 c = pick(v_uv) * 4.0;
  c += pick(v_uv + u_texel * vec2(-1.0, -1.0));
  c += pick(v_uv + u_texel * vec2(1.0, -1.0));
  c += pick(v_uv + u_texel * vec2(-1.0, 1.0));
  c += pick(v_uv + u_texel * vec2(1.0, 1.0));
  o_color = vec4(c / 8.0, 1.0);
}`,Me=`#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_src;
uniform sampler2D u_add;
uniform vec2 u_texel;
out vec4 o_color;
void main() {
  vec3 c = texture(u_src, v_uv + u_texel * vec2(-2.0, 0.0)).rgb;
  c += texture(u_src, v_uv + u_texel * vec2(2.0, 0.0)).rgb;
  c += texture(u_src, v_uv + u_texel * vec2(0.0, -2.0)).rgb;
  c += texture(u_src, v_uv + u_texel * vec2(0.0, 2.0)).rgb;
  c += texture(u_src, v_uv + u_texel * vec2(-1.0, 1.0)).rgb * 2.0;
  c += texture(u_src, v_uv + u_texel * vec2(1.0, 1.0)).rgb * 2.0;
  c += texture(u_src, v_uv + u_texel * vec2(-1.0, -1.0)).rgb * 2.0;
  c += texture(u_src, v_uv + u_texel * vec2(1.0, -1.0)).rgb * 2.0;
  o_color = vec4(c / 12.0 + texture(u_add, v_uv).rgb, 1.0);
}`,Ae=`#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_src;
uniform sampler2D u_bloom;
uniform float u_exposure;
uniform float u_bloomGain;
out vec4 o_color;
vec3 film(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
void main() {
  vec3 c = texture(u_src, v_uv).rgb + texture(u_bloom, v_uv).rgb * u_bloomGain;
  c *= u_exposure;
  c = film(c);
  c = pow(c, vec3(1.0 / 2.2));
  o_color = vec4(c, dot(c, vec3(0.299, 0.587, 0.114)));
}`,Te=`#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_src;
uniform vec2 u_texel;
uniform float u_grain;
uniform float u_seed;
out vec4 o_color;
float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}
void main() {
  vec4 m = texture(u_src, v_uv);
  float lNW = texture(u_src, v_uv + u_texel * vec2(-1.0, -1.0)).a;
  float lNE = texture(u_src, v_uv + u_texel * vec2(1.0, -1.0)).a;
  float lSW = texture(u_src, v_uv + u_texel * vec2(-1.0, 1.0)).a;
  float lSE = texture(u_src, v_uv + u_texel * vec2(1.0, 1.0)).a;
  float lM = m.a;
  float lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
  float lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));
  vec3 col = m.rgb;
  if (lMax - lMin > max(0.02, lMax * 0.1)) {
    vec2 dir = vec2(-((lNW + lNE) - (lSW + lSE)), (lNW + lSW) - (lNE + lSE));
    float reduce = max((lNW + lNE + lSW + lSE) * 0.03125, 1.0 / 128.0);
    float rcp = 1.0 / (min(abs(dir.x), abs(dir.y)) + reduce);
    dir = clamp(dir * rcp, vec2(-8.0), vec2(8.0)) * u_texel;
    vec4 a = 0.5 * (texture(u_src, v_uv + dir * (1.0 / 3.0 - 0.5)) + texture(u_src, v_uv + dir * (2.0 / 3.0 - 0.5)));
    vec4 b = a * 0.5 + 0.25 * (texture(u_src, v_uv + dir * -0.5) + texture(u_src, v_uv + dir * 0.5));
    col = (b.a < lMin || b.a > lMax) ? a.rgb : b.rgb;
  }
  float g = hash21(gl_FragCoord.xy + u_seed) - 0.5;
  float luma = dot(col, vec3(0.333));
  // Keep pure #000000 background cleanly black with zero grain floor
  col += g * u_grain * smoothstep(0.01, 0.08, luma);
  o_color = vec4(col, 1.0);
}`,Vt=[{scale:1,smooth:2,reach:4.2,bloom:!0,mirror:!0,maps:320},{scale:.78,smooth:2,reach:3.8,bloom:!0,mirror:!1,maps:256},{scale:.58,smooth:1,reach:3.4,bloom:!1,mirror:!1,maps:192}];class Se{constructor(t,i){this.gl=null,this.programs={},this.fullVao=null,this.pointVao=null,this.pointBuf=null,this.targets=null,this.sizeKey="",this.level=0,this.slowFrames=0,this.lastDrawAt=0,this.destroyed=!1,this.cam={yaw:.36,pitch:.24,dist:3.85,target:[.05,.45,0],fov:31*Math.PI/180},this.glass={pos:[0,0,0],rot:[1,0,0,0,1,0,0,0,1],rBase:.33,rRim:.38,height:1,base:.085,wall:.03,bevel:.014,visible:!0},this.ptsMeta={count:0,min:[-2.4,-.04,-2.4],ext:[4.8,2.14,4.8],vscale:5,radius:.052,spacing:.036,speedRef:1.8},this.fill=.78,this.cap=null,this.matSigma=[1.15,.22,.13],this.matTint=[.84,.96,1],this.matParams=[1.333,0,0],this.aspect=1,this.canvas=t;const s=i||t.getContext("webgl2",{antialias:!1,alpha:!1,depth:!1,stencil:!1,preserveDrawingBuffer:!1,powerPreference:"high-performance"});if(!s||!s.getExtension("EXT_color_buffer_float")){this.ok=!1;return}this.gl=s;const u={splatDepth:[Nt,le],splatThick:[Nt,he],splatMirror:[Nt,ue],tmap:[fe,de],prep:[ft,me],smooth:[ft,ve],blur:[ft,pe],refl:[ft,ge],bg:[ft,_e],back:[ft,be],water:[ft,xe],front:[ft,ye],bloomDown:[ft,we],bloomUp:[ft,Me],tone:[ft,Ae],fxaa:[ft,Te]};try{for(const[o,[r,c]]of Object.entries(u)){const d=this.compile(s,s.VERTEX_SHADER,r),n=this.compile(s,s.FRAGMENT_SHADER,c),h=s.createProgram();if(s.attachShader(h,d),s.attachShader(h,n),s.linkProgram(h),!s.getProgramParameter(h,s.LINK_STATUS))throw new Error(s.getProgramInfoLog(h)||`link failed: ${o}`);s.deleteShader(d),s.deleteShader(n);const l={},a=s.getProgramParameter(h,s.ACTIVE_UNIFORMS);for(let b=0;b<a;b++){const x=s.getActiveUniform(h,b);x&&(l[x.name.replace(/\[0\]$/,"")]=s.getUniformLocation(h,x.name))}this.programs[o]={prog:h,u:l}}this.fullVao=s.createVertexArray(),this.pointVao=s.createVertexArray(),this.pointBuf=s.createBuffer(),this.ok=!0}catch{this.ok=!1}}compile(t,i,s){const u=t.createShader(i);if(t.shaderSource(u,s),t.compileShader(u),!t.getShaderParameter(u,t.COMPILE_STATUS)){const o=t.getShaderInfoLog(u)||"shader error";throw t.deleteShader(u),new Error(o)}return u}makeTex(t,i,s,u){const o=this.gl,r=o.createTexture();return o.bindTexture(o.TEXTURE_2D,r),o.texStorage2D(o.TEXTURE_2D,1,s,t,i),o.texParameteri(o.TEXTURE_2D,o.TEXTURE_MIN_FILTER,u),o.texParameteri(o.TEXTURE_2D,o.TEXTURE_MAG_FILTER,u),o.texParameteri(o.TEXTURE_2D,o.TEXTURE_WRAP_S,o.CLAMP_TO_EDGE),o.texParameteri(o.TEXTURE_2D,o.TEXTURE_WRAP_T,o.CLAMP_TO_EDGE),r}makeTarget(t,i,s,u,o){const r=this.gl,c=this.makeTex(t,i,s,u),d=r.createFramebuffer();r.bindFramebuffer(r.FRAMEBUFFER,d),r.framebufferTexture2D(r.FRAMEBUFFER,r.COLOR_ATTACHMENT0,r.TEXTURE_2D,c,0);const n={tex:c,fbo:d,w:t,h:i,tex2:null,rbo:null};return o?.second&&(n.tex2=this.makeTex(t,i,o.second,r.LINEAR),r.framebufferTexture2D(r.FRAMEBUFFER,r.COLOR_ATTACHMENT1,r.TEXTURE_2D,n.tex2,0),r.drawBuffers([r.COLOR_ATTACHMENT0,r.COLOR_ATTACHMENT1])),o?.depth&&(n.rbo=r.createRenderbuffer(),r.bindRenderbuffer(r.RENDERBUFFER,n.rbo),r.renderbufferStorage(r.RENDERBUFFER,r.DEPTH_COMPONENT24,t,i),r.framebufferRenderbuffer(r.FRAMEBUFFER,r.DEPTH_ATTACHMENT,r.RENDERBUFFER,n.rbo)),n}freeTarget(t){const i=this.gl;i&&(i.deleteTexture(t.tex),t.tex2&&i.deleteTexture(t.tex2),t.rbo&&i.deleteRenderbuffer(t.rbo),i.deleteFramebuffer(t.fbo))}freeAllTargets(){if(!this.targets)return;const t=this.targets;this.freeTarget(t.raw),this.freeTarget(t.zA),this.freeTarget(t.zB),this.freeTarget(t.thick),this.freeTarget(t.thickB),this.freeTarget(t.tmap),this.freeTarget(t.refl),this.freeTarget(t.t0),this.freeTarget(t.t1),this.freeTarget(t.t2),this.freeTarget(t.t3),this.freeTarget(t.ldr);for(const i of t.bloom)this.freeTarget(i.down),this.freeTarget(i.up);this.targets=null}allocate(t,i){const s=Vt[this.level],u=`${t}x${i}:${this.level}`;if(u===this.sizeKey&&this.targets)return;this.freeAllTargets(),this.sizeKey=u;const o=this.gl,r=Math.max(2,t>>1),c=Math.max(2,i>>1),d=[];let n=r,h=c;for(let l=0;l<4;l++)d.push({down:this.makeTarget(n,h,o.RGBA16F,o.LINEAR),up:this.makeTarget(n,h,o.RGBA16F,o.LINEAR)}),n=Math.max(2,n>>1),h=Math.max(2,h>>1);this.targets={raw:this.makeTarget(t,i,o.RG32F,o.NEAREST,{depth:!0}),zA:this.makeTarget(t,i,o.R32F,o.NEAREST),zB:this.makeTarget(t,i,o.R32F,o.NEAREST),thick:this.makeTarget(r,c,o.R16F,o.LINEAR),thickB:this.makeTarget(r,c,o.R16F,o.LINEAR),tmap:this.makeTarget(s.maps,s.maps,o.RG16F,o.LINEAR),refl:this.makeTarget(r,c,o.RGBA16F,o.LINEAR,{second:o.R16F}),t0:this.makeTarget(t,i,o.RGBA16F,o.LINEAR),t1:this.makeTarget(t,i,o.RGBA16F,o.LINEAR),t2:this.makeTarget(t,i,o.RGBA16F,o.LINEAR),t3:this.makeTarget(t,i,o.RGBA16F,o.LINEAR),ldr:this.makeTarget(t,i,o.RGBA8,o.LINEAR),bloom:d},o.bindFramebuffer(o.FRAMEBUFFER,null)}getCameraBasis(){const t=this.cam,i=Math.cos(t.pitch),s=ot.add(t.target,[Math.sin(t.yaw)*i*t.dist,Math.sin(t.pitch)*t.dist,Math.cos(t.yaw)*i*t.dist]),u=ot.norm(ot.sub(t.target,s)),o=ot.norm(ot.cross(u,[0,1,0])),r=ot.cross(o,u);return{eye:s,fwd:u,right:o,up:r}}screenToRay(t,i){const s=this.getCameraBasis(),u=this.canvas.clientWidth||1,o=this.canvas.clientHeight||1,r=Math.tan(this.cam.fov*.5),c=r*(u/o),d=t*2-1,n=1-i*2,h=ot.norm([s.fwd[0]+s.right[0]*d*c+s.up[0]*n*r,s.fwd[1]+s.right[1]*d*c+s.up[1]*n*r,s.fwd[2]+s.right[2]*d*c+s.up[2]*n*r]);return{origin:s.eye,dir:h}}hitTestVessel(t,i){if(!this.glass.visible)return!1;const{origin:s,dir:u}=this.screenToRay(t,i),o=this.glass,r=o.pos[0]+o.rot[3]*o.height*.5,c=o.pos[1]+o.rot[4]*o.height*.5,d=o.pos[2]+o.rot[5]*o.height*.5,n=s[0]-r,h=s[1]-c,l=s[2]-d,a=n*u[0]+h*u[1]+l*u[2],b=Math.max(o.rRim,o.height*.62),x=n*n+h*h+l*l-b*b;return a*a-x>=0}setMaterial(t){this.matSigma=t.absorption,this.matTint=t.tint,this.matParams=[t.ior,t.metallic,t.emissive]}uploadFrame(t){if(!this.ok||!this.gl||this.destroyed)return;const i=this.gl;this.glass=t.glass,this.fill=t.fill,this.cap=t.cap,this.ptsMeta={count:t.count,min:t.min,ext:t.ext,vscale:t.vscale,radius:t.radius,spacing:t.spacing,speedRef:t.speedRef},i.bindVertexArray(this.pointVao),i.bindBuffer(i.ARRAY_BUFFER,this.pointBuf),i.bufferData(i.ARRAY_BUFFER,t.points,i.DYNAMIC_DRAW),i.enableVertexAttribArray(0),i.vertexAttribPointer(0,4,i.FLOAT,!1,16,0),i.vertexAttribDivisor(0,1),i.bindVertexArray(null)}setCommon(t,i,s,u){const o=this.gl,r=t.u,c=Math.tan(this.cam.fov*.5);r.u_eye&&o.uniform3fv(r.u_eye,i.eye),r.u_right&&o.uniform3fv(r.u_right,i.right),r.u_up&&o.uniform3fv(r.u_up,i.up),r.u_fwd&&o.uniform3fv(r.u_fwd,i.fwd),r.u_tan&&o.uniform2f(r.u_tan,c*this.aspect,c),r.u_res&&o.uniform2f(r.u_res,s,u);const d=this.glass;r.u_gpos&&o.uniform3fv(r.u_gpos,d.pos),r.u_grot&&o.uniformMatrix3fv(r.u_grot,!1,d.rot),r.u_gdim&&o.uniform4f(r.u_gdim,d.rBase,d.rRim,d.height,d.base),r.u_gwall&&o.uniform2f(r.u_gwall,d.wall,d.bevel),r.u_vesselVisible&&o.uniform1f(r.u_vesselVisible,d.visible?1:0);const n=this.ptsMeta;r.u_pmin&&o.uniform3fv(r.u_pmin,n.min),r.u_pext&&o.uniform3fv(r.u_pext,n.ext),r.u_vscale&&o.uniform1f(r.u_vscale,n.vscale),r.u_radius&&o.uniform1f(r.u_radius,n.radius),r.u_speedRef&&o.uniform1f(r.u_speedRef,n.speedRef),r.u_hasWater&&o.uniform1f(r.u_hasWater,n.count>0?1:0),r.u_cap&&o.uniform1f(r.u_cap,this.cap===null?1e9:this.cap),r.u_waterSigma&&o.uniform3fv(r.u_waterSigma,this.matSigma),r.u_matTint&&o.uniform3fv(r.u_matTint,this.matTint),r.u_matParams&&o.uniform3fv(r.u_matParams,this.matParams)}bindTex(t,i,s,u){const o=t.u[i];if(!o)return;const r=this.gl;r.activeTexture(r.TEXTURE0+s),r.bindTexture(r.TEXTURE_2D,u),r.uniform1i(o,s)}target(t){const i=this.gl;i.bindFramebuffer(i.FRAMEBUFFER,t?t.fbo:null),i.viewport(0,0,t?t.w:this.canvas.width,t?t.h:this.canvas.height)}full(){const t=this.gl;t.bindVertexArray(this.fullVao),t.drawArrays(t.TRIANGLES,0,3)}drawPoints(){const t=this.gl;t.bindVertexArray(this.pointVao),t.drawArraysInstanced(t.TRIANGLE_STRIP,0,4,this.ptsMeta.count)}blit(t,i){const s=this.gl;s.bindFramebuffer(s.READ_FRAMEBUFFER,t.fbo),s.bindFramebuffer(s.DRAW_FRAMEBUFFER,i.fbo),s.blitFramebuffer(0,0,t.w,t.h,0,0,i.w,i.h,s.COLOR_BUFFER_BIT,s.NEAREST)}draw(t){if(!this.ok||!this.gl||this.destroyed)return;const i=this.gl,s=Vt[this.level],u=Math.max(2,this.canvas.clientWidth||window.innerWidth),o=Math.max(2,this.canvas.clientHeight||window.innerHeight),r=Math.min(window.devicePixelRatio||1,1.75);let c=s.scale*r;const d=165e4;u*o*c*c>d&&(c=Math.sqrt(d/(u*o)));const n=Math.max(2,Math.round(u*c)),h=Math.max(2,Math.round(o*c));(this.canvas.width!==n||this.canvas.height!==h)&&(this.canvas.width=n,this.canvas.height=h),this.allocate(n,h);const l=this.targets,a=this.programs;this.aspect=n/h;const b=this.getCameraBasis(),x=this.ptsMeta,y=x.count>0,T=Math.tan(this.cam.fov*.5),e=.5*h/T;if(i.disable(i.BLEND),i.disable(i.DEPTH_TEST),i.disable(i.SCISSOR_TEST),i.depthMask(!1),i.colorMask(!0,!0,!0,!0),y){this.target(l.raw),i.clearBufferfv(i.COLOR,0,[1e5,0,0,0]),i.depthMask(!0),i.clearBufferfv(i.DEPTH,0,[1]),i.enable(i.DEPTH_TEST),i.depthFunc(i.LESS),i.useProgram(a.splatDepth.prog),this.setCommon(a.splatDepth,b,n,h),i.uniform1f(a.splatDepth.u.u_mirror,0),i.uniform2f(a.splatDepth.u.u_zrange,.05,40),this.drawPoints(),i.disable(i.DEPTH_TEST),i.depthMask(!1),this.target(l.thick),i.clearBufferfv(i.COLOR,0,[0,0,0,0]),i.enable(i.BLEND),i.blendFunc(i.ONE,i.ONE),i.useProgram(a.splatThick.prog),this.setCommon(a.splatThick,b,l.thick.w,l.thick.h),i.uniform1f(a.splatThick.u.u_mirror,0);const m=x.radius/x.spacing;i.uniform1f(a.splatThick.u.u_tnorm,1/(4/3*Math.PI*m*m*m)),this.drawPoints(),i.disable(i.BLEND),i.useProgram(a.blur.prog),this.target(l.thickB),this.bindTex(a.blur,"u_src",0,l.thick.tex),i.uniform2f(a.blur.u.u_step,1.2/l.thick.w,0),this.full(),this.target(l.thick),this.bindTex(a.blur,"u_src",0,l.thickB.tex),i.uniform2f(a.blur.u.u_step,0,1.2/l.thick.h),this.full(),this.target(l.zA),i.useProgram(a.prep.prog),this.setCommon(a.prep,b,n,h),this.bindTex(a.prep,"u_raw",0,l.raw.tex),this.full(),i.useProgram(a.smooth.prog),this.setCommon(a.smooth,b,n,h),i.uniform1f(a.smooth.u.u_pxUnit,e),this.bindTex(a.smooth,"u_raw",1,l.raw.tex);for(let v=0;v<s.smooth;v++)i.uniform1f(a.smooth.u.u_world,x.radius*s.reach*(v===0?1:.45)),i.uniform1f(a.smooth.u.u_calm,v===0?.55:0),this.target(l.zB),this.bindTex(a.smooth,"u_z",0,l.zA.tex),i.uniform2i(a.smooth.u.u_dir,1,0),this.full(),this.target(l.zA),this.bindTex(a.smooth,"u_z",0,l.zB.tex),i.uniform2i(a.smooth.u.u_dir,0,1),this.full();this.target(l.tmap),i.clearBufferfv(i.COLOR,0,[0,0,0,0]),i.enable(i.BLEND),i.blendFunc(i.ONE,i.ONE),i.useProgram(a.tmap.prog),this.setCommon(a.tmap,b,l.tmap.w,l.tmap.h),i.uniform3fv(a.tmap.u.u_keyL,qt.L),i.uniform1f(a.tmap.u.u_gain,.24/Math.max(1,Math.pow(x.radius/x.spacing,2))),i.colorMask(!0,!1,!1,!1),i.uniform4f(a.tmap.u.u_rect,0,0,3.2,0),this.drawPoints(),i.colorMask(!1,!0,!1,!1),i.uniform4f(a.tmap.u.u_rect,0,0,3.2,1),this.drawPoints(),i.colorMask(!0,!0,!0,!0),i.disable(i.BLEND)}this.target(l.refl),i.clearBufferfv(i.COLOR,0,[0,0,0,0]),i.clearBufferfv(i.COLOR,1,[0,0,0,0]),this.glass.visible&&(i.useProgram(a.refl.prog),this.setCommon(a.refl,b,l.refl.w,l.refl.h),this.full()),y&&s.mirror&&(i.enable(i.BLEND),i.blendFunc(i.ONE,i.ONE_MINUS_SRC_ALPHA),i.useProgram(a.splatMirror.prog),this.setCommon(a.splatMirror,b,l.refl.w,l.refl.h),i.uniform1f(a.splatMirror.u.u_mirror,1),this.drawPoints(),i.disable(i.BLEND)),this.target(l.t0),i.useProgram(a.bg.prog),this.setCommon(a.bg,b,n,h),this.bindTex(a.bg,"u_refl",0,l.refl.tex),this.bindTex(a.bg,"u_rdist",1,l.refl.tex2),this.bindTex(a.bg,"u_tmap",2,l.tmap.tex),i.uniform4f(a.bg.u.u_tmapRect,0,0,3.2,1/l.tmap.w),i.uniform1f(a.bg.u.u_fill,this.fill),this.full(),this.blit(l.t0,l.t1),this.glass.visible&&(this.target(l.t1),i.useProgram(a.back.prog),this.setCommon(a.back,b,n,h),this.bindTex(a.back,"u_back",0,l.t0.tex),this.full());let g=l.t1;if(y&&(this.target(l.t2),i.useProgram(a.water.prog),this.setCommon(a.water,b,n,h),this.bindTex(a.water,"u_back",0,l.t0.tex),this.bindTex(a.water,"u_scene",1,l.t1.tex),this.bindTex(a.water,"u_raw",2,l.raw.tex),this.bindTex(a.water,"u_wz",3,l.zA.tex),this.bindTex(a.water,"u_thick",4,l.thick.tex),this.full(),g=l.t2),this.blit(g,l.t3),this.glass.visible&&(this.target(l.t3),i.useProgram(a.front.prog),this.setCommon(a.front,b,n,h),this.bindTex(a.front,"u_back",0,l.t0.tex),this.bindTex(a.front,"u_scene",1,g.tex),this.bindTex(a.front,"u_raw",2,l.raw.tex),this.bindTex(a.front,"u_wz",3,l.zA.tex),this.full()),s.bloom){i.useProgram(a.bloomDown.prog);let m=l.t3;for(let _=0;_<l.bloom.length;_++){const P=l.bloom[_];this.target(P.down),this.bindTex(a.bloomDown,"u_src",0,m.tex),i.uniform2f(a.bloomDown.u.u_texel,1/m.w,1/m.h),i.uniform1f(a.bloomDown.u.u_knee,_===0?1.15:0),this.full(),m=P.down}i.useProgram(a.bloomUp.prog);let v=l.bloom[l.bloom.length-1].down;for(let _=l.bloom.length-2;_>=0;_--){const P=l.bloom[_];this.target(P.up),this.bindTex(a.bloomUp,"u_src",0,v.tex),this.bindTex(a.bloomUp,"u_add",1,P.down.tex),i.uniform2f(a.bloomUp.u.u_texel,1/v.w,1/v.h),this.full(),v=P.up}}else this.target(l.bloom[0].up),i.clearBufferfv(i.COLOR,0,[0,0,0,0]);this.target(l.ldr),i.useProgram(a.tone.prog),this.bindTex(a.tone,"u_src",0,l.t3.tex),this.bindTex(a.tone,"u_bloom",1,l.bloom[0].up.tex),i.uniform1f(a.tone.u.u_exposure,1.04),i.uniform1f(a.tone.u.u_bloomGain,.085),this.full(),this.target(null),i.useProgram(a.fxaa.prog),this.bindTex(a.fxaa,"u_src",0,l.ldr.tex),i.uniform2f(a.fxaa.u.u_texel,1/n,1/h),i.uniform1f(a.fxaa.u.u_grain,.008),i.uniform1f(a.fxaa.u.u_seed,t*.001%97),this.full(),i.bindVertexArray(null),this.lastDrawAt>0&&t-this.lastDrawAt<200&&(this.slowFrames=t-this.lastDrawAt>28?this.slowFrames+1:Math.max(0,this.slowFrames-1),this.slowFrames>14&&this.level<Vt.length-1&&(this.level++,this.slowFrames=0)),this.lastDrawAt=t}destroy(){if(this.destroyed)return;this.destroyed=!0;const t=this.gl;if(t&&!t.isContextLost()){this.freeAllTargets();for(const i of Object.values(this.programs))t.deleteProgram(i.prog);this.fullVao&&t.deleteVertexArray(this.fullVao),this.pointVao&&t.deleteVertexArray(this.pointVao),this.pointBuf&&t.deleteBuffer(this.pointBuf)}this.gl=null}}const ze={A:[[[.08,1],[.5,.04],[.92,1]],[[.24,.68],[.76,.68]]],B:[[[.14,1],[.14,.05],[.64,.05],[.82,.17],[.82,.36],[.62,.48],[.14,.48]],[[.62,.48],[.86,.6],[.86,.85],[.66,1],[.14,1]]],C:[[[.88,.22],[.7,.06],[.36,.06],[.14,.28],[.14,.74],[.36,.98],[.7,.98],[.88,.82]]],D:[[[.14,1],[.14,.06],[.56,.06],[.84,.26],[.84,.76],[.56,1],[.14,1]]],E:[[[.84,.06],[.16,.06],[.16,1],[.84,1]],[[.16,.5],[.68,.5]]],F:[[[.84,.06],[.16,.06],[.16,1]],[[.16,.5],[.68,.5]]],G:[[[.86,.22],[.68,.06],[.34,.06],[.14,.28],[.14,.74],[.36,.98],[.76,.98],[.88,.78],[.88,.54],[.54,.54]]],H:[[[.16,.05],[.16,1]],[[.84,.05],[.84,1]],[[.16,.5],[.84,.5]]],I:[[[.28,.06],[.72,.06]],[[.5,.06],[.5,1]],[[.28,1],[.72,1]]],J:[[[.74,.06],[.74,.78],[.56,.98],[.3,.98],[.16,.8]]],K:[[[.16,.05],[.16,1]],[[.84,.06],[.18,.58]],[[.38,.44],[.86,1]]],L:[[[.18,.05],[.18,1],[.84,1]]],M:[[[.1,1],[.1,.06],[.5,.62],[.9,.06],[.9,1]]],N:[[[.16,1],[.16,.06],[.84,1],[.84,.06]]],O:[[[.5,.05],[.8,.18],[.88,.52],[.8,.86],[.5,.99],[.2,.86],[.12,.52],[.2,.18],[.5,.05]]],P:[[[.16,1],[.16,.06],[.64,.06],[.84,.2],[.84,.42],[.64,.56],[.16,.56]]],Q:[[[.5,.05],[.8,.18],[.88,.52],[.8,.86],[.5,.99],[.2,.86],[.12,.52],[.2,.18],[.5,.05]],[[.6,.72],[.92,1.06]]],R:[[[.16,1],[.16,.06],[.64,.06],[.84,.2],[.84,.4],[.64,.54],[.16,.54]],[[.54,.54],[.86,1]]],S:[[[.84,.2],[.68,.06],[.34,.06],[.16,.22],[.18,.4],[.46,.5],[.76,.6],[.86,.78],[.68,.98],[.32,.98],[.14,.82]]],T:[[[.08,.06],[.92,.06]],[[.5,.06],[.5,1]]],U:[[[.16,.06],[.16,.76],[.36,.98],[.64,.98],[.84,.76],[.84,.06]]],V:[[[.1,.06],[.5,1],[.9,.06]]],W:[[[.06,.06],[.28,1],[.5,.42],[.72,1],[.94,.06]]],X:[[[.14,.06],[.86,1]],[[.86,.06],[.14,1]]],Y:[[[.12,.06],[.5,.52],[.88,.06]],[[.5,.52],[.5,1]]],Z:[[[.14,.06],[.86,.06],[.14,1],[.86,1]]],a:[[[.22,.46],[.46,.34],[.72,.38],[.82,.54],[.82,1]],[[.82,.62],[.36,.64],[.18,.78],[.26,.96],[.56,.99],[.82,.84]]],b:[[[.18,.04],[.18,1]],[[.18,.52],[.42,.36],[.7,.38],[.84,.62],[.76,.92],[.46,1],[.18,.86]]],c:[[[.82,.46],[.62,.36],[.34,.38],[.16,.6],[.18,.84],[.38,.99],[.68,.99],[.84,.86]]],d:[[[.82,.04],[.82,1]],[[.82,.52],[.58,.36],[.3,.38],[.16,.62],[.24,.92],[.54,1],[.82,.86]]],e:[[[.18,.66],[.84,.66],[.82,.46],[.6,.36],[.34,.38],[.16,.6],[.2,.86],[.44,.99],[.78,.94]]],f:[[[.76,.12],[.58,.04],[.42,.14],[.42,1]],[[.2,.4],[.72,.4]]],g:[[[.82,.36],[.82,1.1],[.66,1.28],[.34,1.28],[.18,1.16]],[[.82,.52],[.58,.36],[.3,.38],[.16,.62],[.26,.92],[.56,.98],[.82,.84]]],h:[[[.18,.04],[.18,1]],[[.18,.56],[.44,.36],[.7,.38],[.82,.56],[.82,1]]],i:[[[.5,.36],[.5,1]],[[.5,.14],[.5,.19]]],j:[[[.56,.36],[.56,1.12],[.4,1.28],[.22,1.22]],[[.56,.14],[.56,.19]]],k:[[[.2,.04],[.2,1]],[[.78,.36],[.22,.72]],[[.42,.6],[.82,1]]],l:[[[.48,.04],[.48,.92],[.62,1]]],m:[[[.08,1],[.08,.36]],[[.08,.52],[.26,.36],[.44,.4],[.5,.56],[.5,1]],[[.5,.54],[.68,.36],[.84,.4],[.92,.56],[.92,1]]],n:[[[.18,1],[.18,.36]],[[.18,.54],[.42,.36],[.7,.38],[.82,.56],[.82,1]]],o:[[[.5,.36],[.76,.46],[.84,.68],[.74,.9],[.5,.99],[.24,.9],[.16,.68],[.24,.46],[.5,.36]]],p:[[[.18,.36],[.18,1.28]],[[.18,.52],[.44,.36],[.72,.4],[.84,.64],[.74,.92],[.46,.99],[.18,.86]]],q:[[[.82,.36],[.82,1.28]],[[.82,.52],[.56,.36],[.28,.4],[.16,.64],[.26,.92],[.54,.99],[.82,.86]]],r:[[[.24,1],[.24,.36]],[[.24,.58],[.44,.38],[.68,.36],[.8,.44]]],s:[[[.8,.46],[.6,.36],[.34,.36],[.18,.48],[.24,.62],[.54,.68],[.8,.76],[.78,.92],[.56,.99],[.28,.98],[.16,.88]]],t:[[[.44,.14],[.44,.88],[.56,.99],[.74,.96]],[[.22,.38],[.72,.38]]],u:[[[.18,.36],[.18,.8],[.34,.98],[.6,.98],[.82,.8]],[[.82,.36],[.82,1]]],v:[[[.14,.36],[.5,1],[.86,.36]]],w:[[[.06,.36],[.28,1],[.5,.56],[.72,1],[.94,.36]]],x:[[[.16,.36],[.84,1]],[[.84,.36],[.16,1]]],y:[[[.16,.36],[.5,.96]],[[.84,.36],[.4,1.24],[.24,1.28]]],z:[[[.18,.36],[.82,.36],[.18,1],[.82,1]]],0:[[[.5,.06],[.78,.18],[.84,.52],[.78,.86],[.5,.99],[.22,.86],[.16,.52],[.22,.18],[.5,.06]],[[.26,.8],[.74,.24]]],1:[[[.28,.24],[.52,.06],[.52,1]],[[.26,1],[.78,1]]],2:[[[.18,.26],[.34,.06],[.68,.06],[.84,.24],[.82,.44],[.16,1],[.86,1]]],3:[[[.2,.18],[.42,.06],[.7,.08],[.82,.26],[.68,.48],[.44,.48]],[[.68,.48],[.86,.68],[.74,.96],[.42,.99],[.18,.86]]],4:[[[.7,1],[.7,.06],[.14,.7],[.88,.7]]],5:[[[.8,.06],[.24,.06],[.2,.48],[.54,.4],[.82,.56],[.82,.84],[.6,.99],[.3,.98],[.16,.86]]],6:[[[.76,.14],[.54,.06],[.26,.22],[.16,.62],[.26,.92],[.54,.99],[.82,.84],[.82,.6],[.58,.46],[.28,.5],[.16,.64]]],7:[[[.16,.06],[.84,.06],[.36,1]]],8:[[[.5,.48],[.24,.36],[.22,.18],[.5,.06],[.78,.18],[.76,.36],[.5,.48],[.84,.64],[.82,.86],[.5,.99],[.18,.86],[.16,.64],[.5,.48]]],9:[[[.84,.38],[.68,.54],[.38,.54],[.18,.38],[.22,.16],[.5,.06],[.78,.18],[.84,.48],[.74,.84],[.46,.99],[.24,.92]]],".":[[[.46,.94],[.54,.94],[.54,1],[.46,1],[.46,.94]]],",":[[[.52,.92],[.52,1.02],[.4,1.14]]],":":[[[.48,.42],[.52,.42]],[[.48,.92],[.52,.92]]],";":[[[.48,.42],[.52,.42]],[[.5,.92],[.4,1.12]]],"-":[[[.22,.54],[.78,.54]]],"—":[[[.04,.54],[.96,.54]]],_:[[[.1,1.04],[.9,1.04]]],"/":[[[.8,.06],[.2,1]]],"\\":[[[.2,.06],[.8,1]]],"?":[[[.2,.24],[.38,.06],[.68,.08],[.82,.26],[.7,.46],[.5,.56],[.5,.74]],[[.5,.92],[.5,.99]]],"!":[[[.5,.06],[.5,.74]],[[.5,.92],[.5,.99]]],"(":[[[.66,.04],[.36,.32],[.32,.54],[.36,.76],[.66,1.04]]],")":[[[.34,.04],[.64,.32],[.68,.54],[.64,.76],[.34,1.04]]],"+":[[[.18,.54],[.82,.54]],[[.5,.22],[.5,.86]]],"=":[[[.18,.4],[.82,.4]],[[.18,.68],[.82,.68]]],"'":[[[.5,.08],[.46,.28]]],'"':[[[.36,.08],[.34,.28]],[[.64,.08],[.62,.28]]],"·":[[[.48,.52],[.52,.52]]],"<":[[[.78,.22],[.22,.54],[.78,.86]]],">":[[[.22,.22],[.78,.54],[.22,.86]]],"%":[[[.24,.14],[.36,.26],[.24,.38],[.12,.26],[.24,.14]],[[.82,.1],[.18,.96]],[[.76,.68],[.88,.8],[.76,.92],[.64,.8],[.76,.68]]]},Bt=new Map;let Et=null,wt=null;function ke(p){const t=Bt.get(p);if(t)return t;Et||(Et=document.createElement("canvas"),Et.width=40,Et.height=40,wt=Et.getContext("2d",{willReadFrequently:!0}));const i=[];if(wt){wt.clearRect(0,0,40,40),wt.fillStyle="#ffffff",wt.font="300 28px sans-serif",wt.textAlign="center",wt.textBaseline="middle",wt.fillText(p,20,22);const u=wt.getImageData(0,0,40,40).data;for(let o=1;o<39;o+=2)for(let r=1;r<39;r+=2)u[(o*40+r)*4+3]>96&&i.push(r/40,o/40)}const s={points:Float32Array.from(i)};return Bt.size>512&&Bt.clear(),Bt.set(p,s),s}function Re(p,t){const i=p.split(`
`),s=[];for(const u of i){const o=u.split(/\s+/);let r="";for(const c of o)c&&(r?r.length+1+c.length<=t?r+=" "+c:(s.push(r),r=c):r=c);r&&s.push(r)}return s.length?s:[""]}function Gt(p,t,i,s,u,o){const r=u-t.bornMs;let c=1;if(!o){if(r>t.holdMs+t.fadeMs)return!1;r>t.holdMs&&(c=Math.max(0,1-(r-t.holdMs)/t.fadeMs),c=c*c)}const d=o?1:Math.min(1,r/420),n=Math.max(13,Math.min(22,i*(t.kind==="prompt"?.017:.0145))),h=n*.74,l=Math.max(22,Math.floor(Math.min(i*.78,760)/h)),a=Re(t.text,l),b=n*1.72,x=a.length*b,y=s*t.yFrac-x*.5;p.save(),p.lineCap="round",p.lineJoin="round",p.lineWidth=t.kind==="prompt"?1.15:1.05;const T=Math.max(1,a.reduce((g,m)=>g+Array.from(m).length,0));let e=0;for(let g=0;g<a.length;g++){const m=Array.from(a[g]),v=m.length*h,_=(i-v)*.5,P=y+g*b;for(let B=0;B<m.length;B++){const I=m[B],z=e/T;e++;const L=Math.max(0,Math.min(1,(d*1.35-z*.55)*2.4));if(L<=.01||I===" ")continue;const A=_+B*h,D=(1-L)*5,R=c*L*(t.kind==="prompt"?.88:.78),H=ze[I];if(H){p.strokeStyle=t.kind==="prompt"?`rgba(244, 246, 248, ${R.toFixed(3)})`:`rgba(188, 228, 244, ${R.toFixed(3)})`,p.beginPath();for(let V=0;V<H.length;V++){const C=H[V],dt=Math.max(1,Math.ceil((C.length-1)*L));for(let Z=0;Z<=dt&&Z<C.length;Z++){const E=A+C[Z][0]*(h*.78),N=P+D+C[Z][1]*n;Z===0?p.moveTo(E,N):p.lineTo(E,N)}}p.stroke()}else{const V=ke(I);p.fillStyle=t.kind==="prompt"?`rgba(244, 246, 248, ${(R*.92).toFixed(3)})`:`rgba(188, 228, 244, ${(R*.86).toFixed(3)})`;const C=V.points,dt=Math.max(.85,n*.048);for(let Z=0;Z<C.length;Z+=2){const E=A+C[Z]*h*1.12,N=P+D+C[Z+1]*n*1.12;p.fillRect(E,N,dt,dt)}}}}if(o&&a.length>0){const g=Array.from(a[a.length-1]),m=(i+g.length*h)*.5+3,v=y+(a.length-1)*b,_=.25+.55*(.5+.5*Math.sin(u*.006));p.strokeStyle=`rgba(216, 244, 255, ${(_*c).toFixed(3)})`,p.lineWidth=1,p.beginPath(),p.moveTo(m,v+n*.08),p.lineTo(m,v+n*1.02),p.stroke()}return p.restore(),!0}const Ee=`#version 300 es
precision highp float;
layout(location = 0) in vec4 a_posSize; // xyz world, w point size
layout(location = 1) in vec4 a_colAlpha; // rgb color, a luminance
uniform vec3 u_eye;
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec3 u_fwd;
uniform vec2 u_tan;
uniform vec2 u_res;
out vec4 v_col;
void main() {
  vec3 v = a_posSize.xyz - u_eye;
  float z = dot(v, u_fwd);
  if (z < 0.08) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    v_col = vec4(0.0);
    return;
  }
  float x = dot(v, u_right) / (z * u_tan.x);
  float y = dot(v, u_up) / (z * u_tan.y);
  gl_Position = vec4(x, y, clamp((z - 0.1) / 30.0, 0.0, 1.0) * 2.0 - 1.0, 1.0);
  float px = (a_posSize.w * u_res.y) / (z * u_tan.y * 2.0);
  gl_PointSize = clamp(px, 1.2, 26.0);
  float depthFade = clamp(1.35 - z * 0.09, 0.25, 1.15);
  v_col = vec4(a_colAlpha.rgb * depthFade, a_colAlpha.a);
}`,Fe=`#version 300 es
precision highp float;
in vec4 v_col;
out vec4 o_color;
void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(c, c);
  if (r2 > 1.0) discard;
  float core = exp(-r2 * 4.8);
  float halo = (1.0 - r2) * (1.0 - r2) * 0.42;
  float intensity = (core + halo) * v_col.a;
  o_color = vec4(v_col.rgb * intensity, intensity);
}`,ct=Math.PI*2,_t=12288;function Ot(p){const t=Math.hypot(p[0],p[1],p[2])||1;return[p[0]/t,p[1]/t,p[2]/t]}function $t(p,t){return[p[1]*t[2]-p[2]*t[1],p[2]*t[0]-p[0]*t[2],p[0]*t[1]-p[1]*t[0]]}class Pe{constructor(t,i){this.gl=null,this.prog=null,this.vao=null,this.posBuf=null,this.colBuf=null,this.uLoc={},this.archetype="sculpture",this.seed=1,this.palette=[[.52,.84,1],[.94,.96,1],[.98,.62,.28]],this.symmetry=6,this.curl=.5,this.timeDirection=1,this.timeScale=1,this.gravityScale=1,this.simTime=0,this.posSize=new Float32Array(_t*4),this.colAlpha=new Float32Array(_t*4),this.vel=new Float32Array(_t*3),this.base=new Float32Array(_t*4),this.gridN=96,this.waveCur=new Float32Array(9216),this.wavePrev=new Float32Array(9216),this.touchActive=!1,this.touchPos=[0,0,0],this.touchVel=[0,0,0],this.cam={yaw:.35,pitch:.32,dist:4.4,target:[0,0,0],fov:36*Math.PI/180},this.canvas=t;const s=i||t.getContext("webgl2",{antialias:!1,alpha:!1,depth:!1,stencil:!1,preserveDrawingBuffer:!1,powerPreference:"high-performance"});if(!s){this.ok=!1;return}this.gl=s;try{const u=s.createShader(s.VERTEX_SHADER);s.shaderSource(u,Ee),s.compileShader(u);const o=s.createShader(s.FRAGMENT_SHADER);s.shaderSource(o,Fe),s.compileShader(o);const r=s.createProgram();if(s.attachShader(r,u),s.attachShader(r,o),s.linkProgram(r),!s.getProgramParameter(r,s.LINK_STATUS))throw new Error(s.getProgramInfoLog(r)||"universe shader link failed");s.deleteShader(u),s.deleteShader(o),this.prog=r;for(const c of["u_eye","u_right","u_up","u_fwd","u_tan","u_res"])this.uLoc[c]=s.getUniformLocation(r,c);this.vao=s.createVertexArray(),this.posBuf=s.createBuffer(),this.colBuf=s.createBuffer(),s.bindVertexArray(this.vao),s.bindBuffer(s.ARRAY_BUFFER,this.posBuf),s.bufferData(s.ARRAY_BUFFER,this.posSize.byteLength,s.DYNAMIC_DRAW),s.enableVertexAttribArray(0),s.vertexAttribPointer(0,4,s.FLOAT,!1,0,0),s.bindBuffer(s.ARRAY_BUFFER,this.colBuf),s.bufferData(s.ARRAY_BUFFER,this.colAlpha.byteLength,s.DYNAMIC_DRAW),s.enableVertexAttribArray(1),s.vertexAttribPointer(1,4,s.FLOAT,!1,0,0),s.bindVertexArray(null),this.ok=!0}catch{this.ok=!1}}randGen(t){let i=(t||324508639)>>>0;return()=>(i^=i<<13,i^=i>>>17,i^=i<<5,(i>>>0&1048575)/1048576)}configure(t,i){this.archetype=t.archetype||"sculpture",this.seed=t.seed,this.palette=t.palette,this.symmetry=t.symmetry,this.curl=t.curlStrength,t.timeDirection!==void 0&&(this.timeDirection=t.timeDirection),t.timeScale!==void 0&&(this.timeScale=t.timeScale),t.gravityOverride!==void 0&&(this.gravityScale=t.gravityOverride),this.simTime=0,this.cam.target=[0,0,0],this.cam.dist=this.archetype==="cloth"?3.8:this.archetype==="double_slit"||this.archetype==="cymatics"?4.2:4.6,this.cam.pitch=this.archetype==="double_slit"||this.archetype==="cymatics"?.72:.28;const s=this.randGen(this.seed),u=this.posSize,o=this.colAlpha,r=this.vel,c=this.base,[d,n,h]=this.palette;this.waveCur.fill(0),this.wavePrev.fill(0),r.fill(0);for(let l=0;l<_t;l++){const a=l*4,b=l*3,x=s(),y=s(),T=s();let e=0,g=0,m=0,v=.022,_=d[0],P=d[1],B=d[2],I=.72;switch(this.archetype){case"black_hole":{if(l<_t*.16){const L=x*ct,A=.56+(y-.5)*.07;e=Math.cos(L)*A,g=Math.sin(L)*A,m=(T-.5)*.08,_=1,P=.86,B=.62,I=.95,v=.024,c[a]=A,c[a+1]=L,c[a+2]=1,c[a+3]=0}else{const L=.62+Math.pow(x,1.55)*2.15,A=y*ct,D=(T-.5)*.08*(.4+L*.3);e=Math.cos(A)*L,g=D,m=Math.sin(A)*L;const R=Math.max(0,1-(L-.6)/2);_=1,P=.35+R*.62,B=.08+R*R*.78,I=.35+R*.62,v=.018+R*.018,c[a]=L,c[a+1]=A,c[a+2]=0,c[a+3]=D}break}case"galaxy":{const z=2+this.seed%3,L=l%z,A=.05+Math.pow(x,1.35)*2.4,D=A*2.6+L*ct/z+(y-.5)*(.42+.55/(A+.3)),R=(T-.5)*.34*Math.exp(-A*.95);e=Math.cos(D)*A,g=R,m=Math.sin(D)*A;const H=Math.exp(-A*1.45);_=H*1+(1-H)*(.36+.42*y),P=H*.88+(1-H)*(.64+.25*T),B=H*.64+(1-H)*1,I=.28+H*.65+(l%19===0?.35:0),v=.016+H*.02+(l%43===0?.022:0),c[a]=A,c[a+1]=D,c[a+2]=R,c[a+3]=.55/Math.sqrt(A+.18);break}case"solar_system":{if(l<1600){const z=Math.acos(1-2*x),L=y*ct,A=.32*Math.cbrt(T);e=A*Math.sin(z)*Math.cos(L),g=A*Math.cos(z),m=A*Math.sin(z)*Math.sin(L),_=1,P=.84,B=.42,I=.92,v=.032,c[a]=-1}else{const z=l%7,L=.68+z*.28,A=l%16<3,D=A?z*1.37:x*ct,R=L+(A?(y-.5)*.07:(y-.5)*.025),H=(z-3)*.035;e=Math.cos(D)*R,g=Math.sin(D)*R*Math.sin(H)+(A?(T-.5)*.06:0),m=Math.sin(D)*R*Math.cos(H);const V=z===2?[.28,.72,1]:z===3?[.95,.44,.26]:z===5?[.96,.82,.54]:n;_=V[0],P=V[1],B=V[2],I=A?.95:.22,v=A?.036:.014,c[a]=R,c[a+1]=D,c[a+2]=H,c[a+3]=.8/Math.pow(L,1.5)}break}case"double_slit":case"cymatics":{const z=this.gridN,L=l%(z*z),A=L%z,D=Math.floor(L/z);e=(A/(z-1)-.5)*3.4,m=(D/(z-1)-.5)*3.4,g=0,_=d[0],P=d[1],B=d[2],I=l<z*z?.68:0,v=.024,c[a]=A,c[a+1]=D,c[a+2]=e,c[a+3]=m;break}case"dna_helix":{const z=l/_t*6-3,L=l%5,A=z*2.8;if(L===0||L===1){const D=L===0?0:Math.PI,R=.52+(x-.5)*.05;e=Math.cos(A+D)*R,g=z*.58,m=Math.sin(A+D)*R;const H=L===0?d:h;_=H[0],P=H[1],B=H[2],I=.88,v=.026,c[a]=z,c[a+1]=D,c[a+2]=R,c[a+3]=0}else{const D=Math.round(z*7)/7,R=D*2.8,H=(x-.5)*2*.5;e=Math.cos(R)*H,g=D*.58+(y-.5)*.02,m=Math.sin(R)*H,_=n[0],P=n[1],B=n[2],I=.58,v=.02,c[a]=D,c[a+1]=H,c[a+2]=0,c[a+3]=1}break}case"cloth":{const z=this.gridN,L=l%(z*z),A=L%z,D=Math.floor(L/z);e=(A/(z-1)-.5)*2.8,g=(.5-D/(z-1))*2.2+.1,m=0,_=d[0]*.7+n[0]*.3,P=d[1]*.7+n[1]*.3,B=d[2]*.7+n[2]*.3,I=l<z*z?.72:0,v=.024,c[a]=e,c[a+1]=g,c[a+2]=A/(z-1),c[a+3]=D/(z-1);break}case"crystal":{const z=1+l%3,L=Math.floor(x*12),A=[[1,0,0],[-1,0,0],[0,1.35,0],[0,-1.35,0],[0,0,1],[0,0,-1]],D=[[0,2],[1,2],[4,2],[5,2],[0,3],[1,3],[4,3],[5,3],[0,4],[4,1],[1,5],[5,0]],[R,H]=D[L%12],V=.45*z,C=(T-.5)*.04;e=(A[R][0]+(A[H][0]-A[R][0])*y)*V+C,g=(A[R][1]+(A[H][1]-A[R][1])*y)*V+C,m=(A[R][2]+(A[H][2]-A[R][2])*y)*V+C,_=z===1?.96:d[0],P=z===1?.98:d[1],B=1,I=.55+(z===1?.35:.15),v=.022,c[a]=e,c[a+1]=g,c[a+2]=m,c[a+3]=z;break}case"magnetic_field":{const z=.75+x*2,L=Math.floor(y*24)*(ct/24)+(T-.5)*.05,A=.16+T*(Math.PI-.32),D=z*Math.sin(A)*Math.sin(A);e=D*Math.sin(A)*Math.cos(L),g=D*Math.cos(A),m=D*Math.sin(A)*Math.sin(L);const R=Math.abs(Math.cos(A));_=R*h[0]+(1-R)*d[0],P=R*h[1]+(1-R)*d[1],B=R*h[2]+(1-R)*d[2],I=.65,v=.022,c[a]=z,c[a+1]=L,c[a+2]=A,c[a+3]=.35+.5*x;break}case"tornado":{const z=x,L=.14+Math.pow(z,1.55)*1.15+(y-.5)*.14,A=T*ct;e=Math.cos(A)*L,g=(z-.5)*2.4,m=Math.sin(A)*L,_=.72+z*.22,P=.8+z*.15,B=.9,I=.48+(1-z)*.36,v=.024,c[a]=z,c[a+1]=A,c[a+2]=L,c[a+3]=2.8/(L+.2);break}case"atomic_orbital":{const z=x*ct,L=y*2-1,A=Math.sqrt(Math.max(0,1-L*L)),D=Math.abs(3*L*L-1)*.65+.15,R=(.18+Math.pow(T,.7)*1.65)*D;e=R*A*Math.cos(z),g=R*L,m=R*A*Math.sin(z);const H=3*L*L-1>=0?1:0;_=H?d[0]:h[0],P=H?d[1]:h[1],B=H?d[2]:h[2],I=.62,v=.022,c[a]=e,c[a+1]=g,c[a+2]=m,c[a+3]=z;break}case"flock":{e=(x-.5)*2.8,g=(y-.5)*1.8,m=(T-.5)*2.8,r[b]=(s()-.5)*.8,r[b+1]=(s()-.5)*.5,r[b+2]=(s()-.5)*.8,_=n[0],P=n[1],B=n[2],I=.76,v=.024,c[a]=s();break}case"fireworks":{const z=l%5,L=(z-2)*.75,A=z%2*.45-.1,D=Math.acos(1-2*x),R=y*ct,H=.45+T*1.15;e=L,g=A,m=0,r[b]=Math.sin(D)*Math.cos(R)*H,r[b+1]=Math.cos(D)*H+.35,r[b+2]=Math.sin(D)*Math.sin(R)*H;const V=z%3===0?d:z%3===1?n:h;_=V[0],P=V[1],B=V[2],I=.92,v=.026,c[a]=L,c[a+1]=A,c[a+2]=z*.42,c[a+3]=H;break}case"rain":{e=(x-.5)*4.2,g=(y-.5)*2.8,m=(T-.5)*4.2,r[b+1]=-(1.6+s()*1.2),_=.64,P=.86,B=1,I=.68,v=.02,c[a]=e,c[a+1]=m,c[a+2]=0,c[a+3]=0;break}case"torus_knot":{const L=2+this.symmetry%5,A=l/_t*ct*4,D=.12*Math.sqrt(x),R=y*ct,H=1.05+.42*Math.cos(L*A);e=(H+D*Math.cos(R))*Math.cos(3*A),g=.46*Math.sin(L*A)+D*Math.sin(R),m=(H+D*Math.cos(R))*Math.sin(3*A);const V=.5+.5*Math.sin(L*A);_=d[0]*V+h[0]*(1-V),P=d[1]*V+h[1]*(1-V),B=d[2]*V+h[2]*(1-V),I=.72,v=.022,c[a]=A,c[a+1]=D,c[a+2]=R,c[a+3]=L;break}default:{const z=l%32,L=i?i[z]:this.seed*(z+1)%314*.02,A=x*ct,D=y*ct,R=this.symmetry,H=1+.34*Math.cos(R*A+L)+.16*Math.sin((R-1)*D),V=.32+.18*Math.sin(3*A-L);e=(H+V*Math.cos(D))*Math.cos(A),g=V*Math.sin(D)+.28*Math.sin(R*A*.5+L),m=(H+V*Math.cos(D))*Math.sin(A);const C=.5+.5*Math.cos(D+L);_=d[0]*C+h[0]*(1-C),P=d[1]*C+h[1]*(1-C),B=d[2]*C+h[2]*(1-C),I=.62+.25*T,v=.022,c[a]=A,c[a+1]=D,c[a+2]=L,c[a+3]=T;break}}u[a]=e,u[a+1]=g,u[a+2]=m,u[a+3]=v,o[a]=_,o[a+1]=P,o[a+2]=B,o[a+3]=I}}setPointerTouch(t,i,s,u,o=0,r=0,c=0){this.touchActive=t,this.touchPos=[i,s,u],this.touchVel=[o,r,c]}scrubTime(t){this.simTime+=t}step(t){const i=t*this.timeScale*this.timeDirection;this.simTime+=i;const s=this.simTime,u=this.posSize,o=this.base,r=this.vel,c=this.colAlpha,[d,n,h]=this.touchPos,l=this.touchActive;if(this.archetype==="double_slit"||this.archetype==="cymatics"){const a=this.gridN,b=this.archetype==="double_slit";if(l){const g=Math.max(2,Math.min(a-3,Math.round((d/3.4+.5)*(a-1)))),m=Math.max(2,Math.min(a-3,Math.round((h/3.4+.5)*(a-1))));this.waveCur[m*a+g]+=.85}if(b){const g=Math.sin(s*9)*.55;this.waveCur[Math.floor(a*.25)*a+Math.floor(a*.42)]=g,this.waveCur[Math.floor(a*.25)*a+Math.floor(a*.58)]=g}const x=this.waveCur,y=this.wavePrev,T=.21;for(let g=1;g<a-1;g++){const m=g*a;for(let v=1;v<a-1;v++){const _=m+v,P=x[_-1]+x[_+1]+x[_-a]+x[_+a]-4*x[_];y[_]=(2*x[_]-y[_]+T*P)*.992}}this.waveCur=y,this.wavePrev=x;const e=this.symmetry;for(let g=0;g<a*a;g++){const m=g*4,v=o[m+2],_=o[m+3],P=b?0:.26*(Math.cos(e*v*.9+s*1.4)*Math.cos((e-2)*_*.9)-Math.cos((e-2)*v*.9)*Math.cos(e*_*.9-s*1.1)),B=this.waveCur[g]*.72+P;u[m]=v,u[m+1]=B,u[m+2]=_;const I=Math.min(1,Math.abs(B)*2.2);c[m]=this.palette[0][0]*(1-I)+this.palette[1][0]*I,c[m+1]=this.palette[0][1]*(1-I)+this.palette[1][1]*I,c[m+2]=this.palette[0][2]*(1-I)+this.palette[1][2]*I,c[m+3]=.25+I*.72}return}if(this.archetype==="cloth"){const a=this.gridN;for(let b=0;b<a*a;b++){const x=b*4,y=o[x],T=o[x+1];o[x+2];const e=o[x+3],g=e<.04?0:Math.min(1,e*1.35),m=(Math.sin(y*2.3+s*2.8)*.24+Math.cos(T*2.9-s*2.1)*.14+Math.sin((y+T)*4.1+s*3.9)*.07)*g;let v=y+Math.sin(s*1.2+e*3)*.08*g,_=T-.12*g*(1-Math.cos(m)),P=m;if(l){const I=v-d,z=_-n,L=I*I+z*z;if(L<.9){const A=Math.exp(-L*2.8)*g;P+=.65*A,v+=this.touchVel[0]*.15*A,_+=this.touchVel[1]*.15*A}}u[x]=v,u[x+1]=_,u[x+2]=P;const B=Math.min(1,Math.abs(P)*1.6);c[x+3]=.35+B*.55}return}for(let a=0;a<_t;a++){const b=a*4,x=a*3;let y=u[b],T=u[b+1],e=u[b+2];switch(this.archetype){case"black_hole":{const g=o[b],m=o[b+2]>.5,v=1.6/Math.pow(Math.max(.35,g),1.45),_=o[b+1]+s*v;m?(y=Math.cos(_)*g,T=Math.sin(_)*g,e=Math.sin(_*2+s)*.04):(y=Math.cos(_)*g,T=o[b+3]+Math.sin(_*2+s)*.025,e=Math.sin(_)*g);break}case"galaxy":{const g=o[b],m=o[b+1]+s*o[b+3];y=Math.cos(m)*g,T=o[b+2],e=Math.sin(m)*g;break}case"solar_system":{const g=o[b];if(g<0){const m=Math.cos(i*.35),v=Math.sin(i*.35),_=y*m-e*v;e=y*v+e*m,y=_}else{const m=o[b+1]+s*o[b+3],v=o[b+2];y=Math.cos(m)*g,T=Math.sin(m)*g*Math.sin(v),e=Math.sin(m)*g*Math.cos(v)}break}case"dna_helix":{const g=o[b],m=o[b+3]>.5,v=g*2.8+s*1.1;if(m){const _=o[b+1];y=Math.cos(v)*_,T=g*.58,e=Math.sin(v)*_}else{const _=o[b+1],P=o[b+2];y=Math.cos(v+_)*P,T=g*.58,e=Math.sin(v+_)*P}break}case"crystal":case"atomic_orbital":{const g=s*.42,m=Math.cos(g),v=Math.sin(g),_=o[b],P=o[b+1],B=o[b+2],I=1+.06*Math.sin(s*2.2+o[b+3]);y=(_*m-B*v)*I,T=P*I,e=(_*v+B*m)*I;break}case"magnetic_field":{const g=o[b],m=o[b+1]+s*.16;let v=(o[b+2]+s*o[b+3])%(Math.PI-.24);v<0&&(v+=Math.PI-.24),v+=.12;const _=g*Math.sin(v)*Math.sin(v);y=_*Math.sin(v)*Math.cos(m),T=_*Math.cos(v),e=_*Math.sin(v)*Math.sin(m);break}case"tornado":{const g=(o[b]+s*.18)%1,m=g<0?g+1:g,v=.14+Math.pow(m,1.55)*1.15,_=o[b+1]+s*o[b+3],P=Math.sin(s*1.4+m*4)*.12*m;y=Math.cos(_)*v+P,T=(m-.5)*2.4,e=Math.sin(_)*v;break}case"flock":{const g=l?d:Math.cos(s*.65)*1.1,m=l?n:Math.sin(s*.95)*.6,v=l?h:Math.sin(s*.52)*1.1,_=o[b]*ct;r[x]+=((g-y)*.9+Math.sin(s*1.7+T*2+_)*.5)*i,r[x+1]+=((m-T)*.9+Math.cos(s*1.5+e*2+_)*.5)*i,r[x+2]+=((v-e)*.9+Math.sin(s*1.3+y*2-_)*.5)*i;const P=Math.hypot(r[x],r[x+1],r[x+2])||1,B=1.65;if(P>B){const I=B/P;r[x]*=I,r[x+1]*=I,r[x+2]*=I}y+=r[x]*i,T+=r[x+1]*i,e+=r[x+2]*i;break}case"fireworks":{const g=((s+o[b+2])%2.4+2.4)%2.4,m=o[b],v=o[b+1],_=1-Math.exp(-g*1.3);y=m+r[x]*_*1.1,T=v+r[x+1]*_*1.1-.42*this.gravityScale*g*g,e=r[x+2]*_*1.1,c[b+3]=Math.max(.02,(1-g/2.4)*.95);break}case"rain":{T+=r[x+1]*Math.max(.2,this.gravityScale)*i,T<-1.1&&(T=1.5),T>1.55&&(T=-1.05);break}case"torus_knot":{const m=o[b+3],v=o[b]+s*.35,_=o[b+1],P=o[b+2]+s*1.2,B=1.05+.42*Math.cos(m*v);y=(B+_*Math.cos(P))*Math.cos(3*v),T=.46*Math.sin(m*v)+_*Math.sin(P),e=(B+_*Math.cos(P))*Math.sin(3*v);break}default:{const g=o[b]+s*.24,m=o[b+1]+s*.46,v=o[b+2],_=this.symmetry,P=1+.34*Math.cos(_*g+v)+.16*Math.sin((_-1)*m+s*.5),B=.32+.18*Math.sin(3*g-v);y=(P+B*Math.cos(m))*Math.cos(g),T=B*Math.sin(m)+.28*Math.sin(_*g*.5+v),e=(P+B*Math.cos(m))*Math.sin(g);break}}if(l&&this.archetype!=="flock"){const g=y-d,m=T-n,v=e-h,_=g*g+m*m+v*v;if(_<1.35){const P=Math.exp(-_*2.2)*.38;y+=(-v*.5+this.touchVel[0]*.25-g*.25)*P,T+=(this.touchVel[1]*.25-m*.25)*P,e+=(g*.5+this.touchVel[2]*.25-v*.25)*P}}u[b]=y,u[b+1]=T,u[b+2]=e}}getCameraBasis(){const t=this.cam,i=Math.cos(t.pitch),s=[t.target[0]+Math.sin(t.yaw)*i*t.dist,t.target[1]+Math.sin(t.pitch)*t.dist,t.target[2]+Math.cos(t.yaw)*i*t.dist],u=Ot([t.target[0]-s[0],t.target[1]-s[1],t.target[2]-s[2]]),o=Ot($t(u,[0,1,0])),r=$t(o,u);return{eye:s,fwd:u,right:o,up:r}}screenToPlanePoint(t,i){const s=this.getCameraBasis(),u=this.canvas.clientWidth||1,o=this.canvas.clientHeight||1,r=Math.tan(this.cam.fov*.5),c=r*(u/o),d=t*2-1,n=1-i*2,h=Ot([s.fwd[0]+s.right[0]*d*c+s.up[0]*n*r,s.fwd[1]+s.right[1]*d*c+s.up[1]*n*r,s.fwd[2]+s.right[2]*d*c+s.up[2]*n*r]);if((this.archetype==="double_slit"||this.archetype==="cymatics")&&Math.abs(h[1])>1e-4){const a=-s.eye[1]/h[1];if(a>0&&a<20)return[s.eye[0]+h[0]*a,0,s.eye[2]+h[2]*a]}const l=this.cam.dist;return[s.eye[0]+h[0]*l,s.eye[1]+h[1]*l,s.eye[2]+h[2]*l]}draw(){if(!this.ok||!this.gl||!this.prog)return;const t=this.gl,i=Math.min(window.devicePixelRatio||1,1.75),s=Math.max(2,this.canvas.clientWidth||window.innerWidth),u=Math.max(2,this.canvas.clientHeight||window.innerHeight),o=Math.round(s*i),r=Math.round(u*i);(this.canvas.width!==o||this.canvas.height!==r)&&(this.canvas.width=o,this.canvas.height=r),t.bindFramebuffer(t.FRAMEBUFFER,null),t.viewport(0,0,o,r),t.disable(t.DEPTH_TEST),t.disable(t.SCISSOR_TEST),t.clearColor(0,0,0,1),t.clear(t.COLOR_BUFFER_BIT),t.enable(t.BLEND),t.blendFunc(t.SRC_ALPHA,t.ONE);const c=this.getCameraBasis(),d=Math.tan(this.cam.fov*.5),n=d*(o/r);t.useProgram(this.prog),t.uniform3fv(this.uLoc.u_eye,c.eye),t.uniform3fv(this.uLoc.u_right,c.right),t.uniform3fv(this.uLoc.u_up,c.up),t.uniform3fv(this.uLoc.u_fwd,c.fwd),t.uniform2f(this.uLoc.u_tan,n,d),t.uniform2f(this.uLoc.u_res,o,r),t.bindVertexArray(this.vao),t.bindBuffer(t.ARRAY_BUFFER,this.posBuf),t.bufferSubData(t.ARRAY_BUFFER,0,this.posSize),t.bindBuffer(t.ARRAY_BUFFER,this.colBuf),t.bufferSubData(t.ARRAY_BUFFER,0,this.colAlpha),t.drawArrays(t.POINTS,0,_t),t.bindVertexArray(null),t.disable(t.BLEND)}destroy(){const t=this.gl;!t||t.isContextLost()||(this.prog&&t.deleteProgram(this.prog),this.vao&&t.deleteVertexArray(this.vao),this.posBuf&&t.deleteBuffer(this.posBuf),this.colBuf&&t.deleteBuffer(this.colBuf),this.gl=null)}}const J=32,bt=Math.PI*2,Kt="aquarius.dwelling.the-one.local.v1";function pt(p){let t=((p+Math.PI)%bt+bt)%bt-Math.PI;return t===-Math.PI&&(t=Math.PI),t}async function Yt(p){const t=await crypto.subtle.digest("SHA-256",new TextEncoder().encode(p));return new Uint8Array(t)}async function Le(p,t){const i=String(p||"").normalize("NFC").slice(0,4096),s=navigator.language||"auto",u=await Yt("plato-visitor|human"),o=await Yt(`${s}|${i}`),r=new Array(J),c=new Array(J);for(let h=0;h<8;h++){const l=((u[h*4%30]|u[(h*4+1)%30]<<8)&65535)/65535,a=((u[(h*4+2)%30]|u[(h*4+3)%30]<<8)&65535)/65535;r[h]=.55+.45*l,c[h]=pt((a*2-1)*Math.PI)}for(let h=8;h<J;h++)r[h]=.25+.35*(o[h%32]/255),c[h]=pt((o[(h*7+13)%32]/255*2-1)*Math.PI);const d=Array.from(i,h=>h.codePointAt(0)||0);if(d.length>0){const h=new Float64Array(12),l=new Float64Array(12),a=new Float64Array(12),b=new Float64Array(12);for(let y=0;y<d.length;y++){const T=d[y],e=y>0?d[y-1]:T,g=(y+1)/(d.length+1),m=(Math.imul(T,2654435761)^Math.imul(e,2246822519))>>>0;for(let _=0;_<12;_++){const P=(m>>>(_*2&31)&255)*(bt/256)+g*(_+1)*.5;h[_]+=Math.cos(P),l[_]+=Math.sin(P)}const v=Math.abs(T-e);for(let _=0;_<12;_++){const P=v%97*(bt/97)+g*bt*(_+1);a[_]+=Math.cos(P),b[_]+=Math.sin(P)}}const x=1/Math.sqrt(d.length);for(let y=0;y<12;y++)r[8+y]=Math.min(1,.25+.55*Math.tanh(Math.hypot(h[y],l[y])*x)),c[8+y]=pt(Math.atan2(l[y],h[y]));for(let y=0;y<12;y++)r[20+y]=Math.min(1,.18+.52*Math.tanh(Math.hypot(a[y],b[y])*x)),c[20+y]=pt(Math.atan2(b[y],a[y]))}for(let h=0;h<12;h++)c[20+h]=pt(c[20+h]+(t.x-.5)*Math.PI*((h+1)/12));const n=Array.from(o.slice(0,6),h=>h.toString(16).padStart(2,"0")).join("");return{name:"visitor",language:s,utterance:i,amplitudes:r,phases:c,wheelSha256:n}}function De(){const p=Ft.useRef(null),t=Ft.useRef(null),i=Ft.useRef(null);return Ft.useEffect(()=>{const s=p.current,u=t.current,o=i.current;if(!s||!u||!o)return;const r=u.getContext("2d",{alpha:!0});if(!r)return;let c=null;try{c=s.getContext("webgl2",{antialias:!1,alpha:!1,depth:!1,stencil:!1,preserveDrawingBuffer:!1,powerPreference:"high-performance"})}catch{c=null}const d=new Se(s,c),n=new Pe(s,c),h=new re(2800);let l=1,a=1,b=1,x=0,y=performance.now(),T=document.hidden;const e={activeKind:"harmonic",activeArchetype:void 0,entrants:[],amps:new Float64Array(J).fill(.32),phases:new Float64Array(J),targetAmps:new Float64Array(J).fill(.32),targetPhases:new Float64Array(J),acoustic:new Float64Array(J),timePhase:0,timeVel:0,pointer:{down:!1,mode:"none",x:.5,y:.5,lastX:.5,lastY:.5,vx:0,vy:0,energy:0,lastTapMs:0},ripples:[],composing:!1,buffer:"",typingActive:!1,phrases:[],voiceActive:!1,micStream:null,audioCtx:null,analyser:null,fftBuf:null,speechRec:null,transcript:"",localEngineGlassReady:!1},g=()=>{e.activeKind==="harmonic"?s.classList.remove("is-active"):s.classList.add("is-active")},m=()=>{b=Math.min(window.devicePixelRatio||1,2),l=window.innerWidth,a=window.innerHeight,u.width=Math.round(l*b),u.height=Math.round(a*b),u.style.width=`${l}px`,u.style.height=`${a}px`,r.setTransform(b,0,0,b,0,0)},v=(f,M,w=1,S="light")=>{e.ripples.push({x:f,y:M,born:performance.now(),life:1650+w*700,strength:w,tint:S}),e.ripples.length>24&&e.ripples.shift()},_=f=>{const M=f.trim();M&&(e.phrases=e.phrases.filter(w=>w.kind!=="reply"),e.phrases.push({text:M,bornMs:performance.now(),holdMs:Math.min(8200,2600+M.length*42),fadeMs:1400,yFrac:e.activeKind==="harmonic"?.56:.84,kind:"reply"}))},P=()=>{const f=e.entrants.length;if(f!==0)for(let M=0;M<J;M++){let w=0,S=0;for(let F=0;F<f;F++){const k=e.entrants[F];w+=k.amplitudes&&k.amplitudes[M]||.25,S+=k.phases&&k.phases[M]||0}e.targetAmps[M]=Math.min(1,w/Math.sqrt(f)),e.targetPhases[M]=pt(S)}},B=()=>{try{const f=localStorage.getItem(Kt);if(!f)return[];const M=JSON.parse(f);return Array.isArray(M)?M:[]}catch{return[]}},I=f=>{try{const M=B();M.push(f),localStorage.setItem(Kt,JSON.stringify(M.slice(-64)))}catch{}},z=async()=>{const f=B();let M=[];try{const k=await fetch("/api/dwelling",{cache:"no-store"});if(k.ok){const O=await k.json();Array.isArray(O.entrants)&&(M=O.entrants)}}catch{try{const k=await fetch("/dwelling/the-one.json",{cache:"no-store"});if(k.ok){const O=await k.json();Array.isArray(O.entrants)&&(M=O.entrants)}}catch{}}const w=new Set,S=[];for(const k of[...M,...f]){const O=k.wheelSha256||`${k.name}:${k.utterance}`;w.has(O)||(w.add(O),S.push(k))}e.entrants=S,P();for(let k=0;k<J;k++)e.amps[k]=e.targetAmps[k],e.phases[k]=e.targetPhases[k];const F=window.location.hostname;if(F==="127.0.0.1"||F==="localhost"||F==="[::1]")try{const k=await fetch("/api/local-softspace/glass/info?memoryMode=streaming",{cache:"no-store"});if(k.ok){const O=await k.json();O&&O.ready&&(e.localEngineGlassReady=!0)}}catch{}},L=(f,M)=>{if(f.action==="dissolve"){e.activeKind="harmonic",e.activeArchetype=void 0,g(),v(.5,.5,1.4,"light");return}if(f.kind==="vessel"){const w=e.activeKind!=="vessel";e.activeKind="vessel",e.activeArchetype=void 0,g(),w?(h.reset(f.material,f.vessel),d.setMaterial(h.material),d.cam.yaw=.36,d.cam.pitch=.24,d.cam.dist=3.85,d.cam.target=[.05,.45,0]):(f.material&&(h.applyMaterial(f.material),d.setMaterial(h.material)),f.vessel&&h.applyVessel(f.vessel)),f.action==="refill"?h.reset(h.material,f.vessel||h.vessel):f.action==="shatter"?h.applyVessel({...h.vessel,visible:!1}):f.action==="spill"?h.setTiltTarget(f.tiltTargetRad??1.46):f.tiltTargetRad!==void 0&&h.setTiltTarget(f.tiltTargetRad),f.gravityOverride!==void 0&&(h.material.gravityScale=f.gravityOverride),f.viscosityOverride!==void 0&&(h.material.viscosity=f.viscosityOverride),f.timeDirection!==void 0&&(h.timeDirection=f.timeDirection),f.timeScale!==void 0&&(h.timeScale=f.timeScale),v(.5,.5,1.3,M?"n5":"inscribe");return}if(f.kind==="universe"){const S=e.activeKind==="universe"&&e.activeArchetype===f.archetype&&f.action!=="pulse"&&(f.timeDirection!==void 0||f.timeScale!==void 0||f.gravityOverride!==void 0);e.activeKind="universe",e.activeArchetype=f.archetype,g(),S?(f.timeDirection!==void 0&&(n.timeDirection=f.timeDirection),f.timeScale!==void 0&&(n.timeScale=f.timeScale),f.gravityOverride!==void 0&&(n.gravityScale=f.gravityOverride)):n.configure(f,e.phases),v(.5,.5,1.3,M?"n5":"inscribe")}},A=async(f,M)=>{const w=String(f||"").trim();if(!w)return;e.phrases.push({text:w,bornMs:performance.now(),holdMs:750,fadeMs:900,yFrac:.16,kind:"prompt"});const S=se(w,e.activeKind,e.activeArchetype);S.isQuestion?_(oe(w,e.activeKind)):L(S,M);const F={x:e.pointer.x,y:e.pointer.y,energy:.9},k=await Le(w,F);if(!M)e.entrants.push(k),P(),I(k);else for(let q=0;q<J;q++)e.amps[q]=Math.min(1,e.amps[q]+k.amplitudes[q]*.45),e.phases[q]=pt(e.phases[q]+k.phases[q]*.35);const O=S.isQuestion?"/api/dwelling/correspond":"/api/dwelling/enter";try{const q=await fetch(O,{method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify({name:"visitor",lineage:"plato-innerface",language:navigator.language||"auto",utterance:w,activeKind:e.activeKind,gesture:F,speculative:M})});if(q.ok){const X=await q.json();if(S.isQuestion&&typeof X.reply=="string"&&X.reply.trim()&&_(X.reply),!M&&X.theOne&&Array.isArray(X.theOne.amplitudes))for(let U=0;U<J;U++)e.targetAmps[U]=X.theOne.amplitudes[U],e.targetPhases[U]=X.theOne.phases[U]}}catch{}},D=async()=>{if(e.voiceActive)return;if(e.voiceActive=!0,e.transcript="",v(.5,.5,1.1,"voice"),navigator.mediaDevices&&navigator.mediaDevices.getUserMedia)try{const M=await navigator.mediaDevices.getUserMedia({audio:!0});e.micStream=M;const w=window.AudioContext||window.webkitAudioContext;if(w){const S=new w,F=S.createMediaStreamSource(M),k=S.createAnalyser();k.fftSize=128,k.smoothingTimeConstant=.72,F.connect(k),e.audioCtx=S,e.analyser=k,e.fftBuf=new Uint8Array(k.frequencyBinCount)}}catch{}const f=window.SpeechRecognition||window.webkitSpeechRecognition;if(f)try{const M=new f;M.continuous=!0,M.interimResults=!0,M.lang=navigator.language||"",M.onresult=w=>{let S="";for(let F=0;F<w.results.length;F++)S+=w.results[F][0].transcript;e.transcript=S.trim(),e.buffer=e.transcript,e.typingActive=e.buffer.length>0},M.onerror=()=>{},M.start(),e.speechRec=M}catch{}},R=()=>{if(!e.voiceActive)return;if(e.voiceActive=!1,e.speechRec){try{e.speechRec.stop()}catch{}e.speechRec=null}e.micStream&&(e.micStream.getTracks().forEach(M=>M.stop()),e.micStream=null),e.audioCtx&&(e.audioCtx.close().catch(()=>{}),e.audioCtx=null),e.analyser=null,e.fftBuf=null,e.acoustic.fill(0);const f=e.transcript.trim();e.transcript="",f&&(e.buffer="",e.typingActive=!1,o.value="",A(f,!1))},H=()=>{document.activeElement!==o&&o.focus({preventScroll:!0})},V=()=>{e.composing=!0},C=()=>{e.composing=!1,e.buffer=o.value,e.typingActive=e.buffer.length>0},dt=()=>{if(e.buffer=o.value,e.typingActive=e.buffer.length>0,e.buffer.length>0){const M=(e.buffer.codePointAt(e.buffer.length-1)||0)%J;e.amps[M]=Math.min(1,e.amps[M]+.2),e.phases[M]=pt(e.phases[M]+.14)}},Z=f=>{if(!e.composing)if(f.key==="Enter"){f.preventDefault();const M=o.value.trim();o.value="",e.buffer="",e.typingActive=!1,M&&A(M,f.shiftKey)}else f.key==="Escape"&&(f.preventDefault(),o.value.length>0?(o.value="",e.buffer="",e.typingActive=!1):e.activeKind!=="harmonic"?(e.activeKind="harmonic",e.activeArchetype=void 0,g(),v(.5,.5,1.3,"light")):e.phrases=[])};let E=!1;const N=f=>{if(!(f.metaKey||f.ctrlKey||f.altKey)){if(f.key==="Escape"&&document.activeElement!==o){e.buffer.length>0?(o.value="",e.buffer="",e.typingActive=!1):e.activeKind!=="harmonic"&&(e.activeKind="harmonic",e.activeArchetype=void 0,g(),v(.5,.5,1.3,"light"));return}if(f.code==="Space"&&!e.buffer&&!E&&document.activeElement!==o){f.preventDefault(),E=!0,D();return}(f.key.length===1||f.key==="Process"||f.key==="Backspace"||f.key==="Enter")&&H()}},$=f=>{f.code==="Space"&&E&&(E=!1,R())};let G=0;const lt=(f,M)=>{const{origin:w,dir:S}=d.screenToRay(f,M);if(Math.abs(S[1])<1e-4)return null;const F=(.28-w[1])/S[1];return F<=0||F>20?null:[w[0]+S[0]*F,.28,w[2]+S[2]*F]},rt=f=>{const M=f.clientX/Math.max(1,l),w=f.clientY/Math.max(1,a),S=performance.now(),F=S-e.pointer.lastTapMs<320;if(e.pointer.lastTapMs=S,e.pointer.down=!0,e.pointer.x=M,e.pointer.y=w,e.pointer.lastX=M,e.pointer.lastY=w,e.pointer.energy=1,e.activeKind==="vessel")if(F){const k=lt(M,w)||[0,.55,0];h.applyPointerImpulse(k[0],k[1],k[2],0,-2.6,0,.45),v(M,w,.9,"light"),e.pointer.mode="splash"}else if(f.shiftKey||f.button===2)e.pointer.mode="orbit";else if(d.hitTestVessel(M,w))e.pointer.mode="vessel_grab",h.timeDirection=1;else{e.pointer.mode="orbit";const k=lt(M,w);k&&h.applyPointerImpulse(k[0],.12,k[2],0,.9,0,.36)}else if(e.activeKind==="universe")if(f.shiftKey||f.button===2)e.pointer.mode="orbit";else{e.pointer.mode="universe_touch";const k=n.screenToPlanePoint(M,w);n.setPointerTouch(!0,k[0],k[1],k[2],0,0,0)}else e.pointer.mode="harmonic",v(M,w,.85,"light"),f.pointerType==="touch"&&(window.clearTimeout(G),G=window.setTimeout(()=>{e.pointer.down&&!e.voiceActive&&e.activeKind==="harmonic"&&D()},420));if(u.setPointerCapture)try{u.setPointerCapture(f.pointerId)}catch{}H()},nt=f=>{const M=f.clientX/Math.max(1,l),w=f.clientY/Math.max(1,a),S=M-e.pointer.lastX,F=w-e.pointer.lastY;if(e.pointer.vx=S,e.pointer.vy=F,e.pointer.lastX=M,e.pointer.lastY=w,e.pointer.x=M,e.pointer.y=w,!e.pointer.down){if(e.activeKind==="universe"){const k=n.screenToPlanePoint(M,w);n.setPointerTouch(!1,k[0],k[1],k[2],0,0,0)}return}if(e.activeKind==="vessel"){if(e.pointer.mode==="vessel_grab")h.setTiltTarget(h.angleTarget+S*4.2+F*1.4),h.liftTarget=Math.max(0,Math.min(.45,h.liftTarget-F*1.2));else if(e.pointer.mode==="orbit")d.cam.yaw-=S*3.8,d.cam.pitch=Math.max(.06,Math.min(1.28,d.cam.pitch+F*3));else if(e.pointer.mode==="splash"){const k=lt(M,w);k&&h.applyPointerImpulse(k[0],k[1],k[2],S*18,-F*12,F*10,.42)}}else if(e.activeKind==="universe")if(e.pointer.mode==="orbit")n.cam.yaw-=S*3.8,n.cam.pitch=Math.max(-1.25,Math.min(1.35,n.cam.pitch+F*3));else{n.cam.yaw-=S*1.4,n.cam.pitch=Math.max(-1.25,Math.min(1.35,n.cam.pitch+F*1.1));const k=n.screenToPlanePoint(M,w);n.setPointerTouch(!0,k[0],k[1],k[2],S*14,-F*14,0)}else{e.pointer.energy=Math.min(1.6,e.pointer.energy+Math.hypot(S,F)*3);for(let k=0;k<J;k++){const O=(k%12+1)/12;e.phases[k]=pt(e.phases[k]+S*Math.PI*O*.75),e.amps[k]=Math.min(1,Math.max(.08,e.amps[k]-F*.35*O))}}},tt=()=>{window.clearTimeout(G),e.pointer.down=!1,e.activeKind==="vessel"&&e.pointer.mode==="vessel_grab"&&(h.liftTarget=0),e.activeKind==="universe"&&n.setPointerTouch(!1,0,0,0),e.pointer.mode="none",e.voiceActive&&!E&&R()},mt=f=>{if(f.preventDefault(),e.activeKind==="vessel")if(f.ctrlKey||f.metaKey)d.cam.dist=Math.max(2.1,Math.min(8.5,d.cam.dist*Math.exp(f.deltaY*.0014)));else if(f.deltaY<0){const M=Math.max(1,Math.min(6,Math.round(Math.abs(f.deltaY)/28)));h.rewindSteps(M)}else h.timeDirection=1,d.cam.dist=Math.max(2.1,Math.min(8.5,d.cam.dist*Math.exp(f.deltaY*8e-4)));else e.activeKind==="universe"?f.ctrlKey||f.metaKey?n.cam.dist=Math.max(1.8,Math.min(11,n.cam.dist*Math.exp(f.deltaY*.0014))):n.scrubTime(-f.deltaY*.0022):e.timeVel+=-f.deltaY*45e-5},et=f=>{f.preventDefault()},at=()=>{T=document.hidden,T||(y=performance.now())},vt=f=>{if(x=window.requestAnimationFrame(vt),T)return;const M=Math.min(.05,Math.max(.001,(f-y)*.001));if(y=f,e.analyser&&e.fftBuf){e.analyser.getByteFrequencyData(e.fftBuf);for(let w=0;w<J;w++){const S=Math.min(e.fftBuf.length-1,Math.floor(w/J*e.fftBuf.length)),F=e.fftBuf[S]/255;e.acoustic[w]=e.acoustic[w]*.72+F*.28}e.activeKind==="vessel"&&e.acoustic[2]>.18&&h.applyPointerImpulse(0,.52,0,0,e.acoustic[2]*.45,0,.4)}else for(let w=0;w<J;w++)e.acoustic[w]*=.9;e.timePhase+=M*.22+e.timeVel,e.timeVel*=.92,e.pointer.energy*=.95;for(let w=0;w<J;w++){e.amps[w]+=(e.targetAmps[w]-e.amps[w])*.04;const S=pt(e.targetPhases[w]-e.phases[w]);e.phases[w]=pt(e.phases[w]+S*.035)}if(e.activeKind==="vessel"){h.stepFrame();const w=h.getFramePacket(),S=Math.min(1,Math.abs(w.angleRad)/(Math.PI*.5));d.cam.target[0]+=(S*.62-d.cam.target[0])*.06,d.cam.target[1]+=(.45-S*.14-d.cam.target[1])*.06,d.uploadFrame(w),d.draw(f),r.clearRect(0,0,l,a)}else if(e.activeKind==="universe")n.step(M),n.draw(),r.clearRect(0,0,l,a);else{r.fillStyle="#000000",r.fillRect(0,0,l,a);const w=l*.5,S=a*.5,F=Math.min(l,a)*.26,k=e.timePhase,O=U=>{let K=0;for(let W=0;W<J;W++){const it=e.amps[W]+e.acoustic[W]*.65,st=W%12+1;K+=it*Math.cos(st*U+e.phases[W]+k*(.35+.08*(W%5)))}return K/J},q=5,X=220;for(let U=0;U<q;U++){const K=(U+1)/q,W=F*(.28+K*.95),it=F*(.14+.12*K),st=(.045+.11*(1-Math.abs(K-.62)))*(1+e.pointer.energy*.35);r.beginPath();for(let Y=0;Y<=X;Y++){const j=Y/X*bt,Q=O(j+U*.18),ut=W+Q*it,Mt=w+Math.cos(j)*ut,yt=S+Math.sin(j)*ut;Y===0?r.moveTo(Mt,yt):r.lineTo(Mt,yt)}r.closePath(),r.strokeStyle=e.voiceActive?`rgba(220, 240, 246, ${Math.min(.65,st*1.9)})`:`rgba(244, 244, 240, ${Math.min(.45,st)})`,r.lineWidth=U===2?1.1:.7,r.stroke()}for(let U=0;U<12;U++){const K=U/12*bt+e.phases[U]*.25+k*.12,W=e.amps[U]+e.acoustic[U]*.7,it=F*(.58+.32*W),st=w+Math.cos(K)*it,Y=S+Math.sin(K)*it,j=.8+W*1.9;r.beginPath(),r.arc(st,Y,j,0,bt),r.fillStyle=`rgba(244, 244, 240, ${(.08+W*.32).toFixed(3)})`,r.fill()}}for(let w=e.ripples.length-1;w>=0;w--){const S=e.ripples[w],F=(f-S.born)/S.life;if(F>=1){e.ripples.splice(w,1);continue}const O=(1-Math.pow(1-F,3))*Math.min(l,a)*(.36*S.strength),q=(1-F)*(1-F)*.28;r.beginPath(),r.arc(S.x*l,S.y*a,O,0,bt),r.strokeStyle=S.tint==="n5"?`rgba(235, 206, 152, ${q})`:S.tint==="inscribe"?`rgba(186, 232, 244, ${q*1.25})`:`rgba(244, 244, 240, ${q})`,r.lineWidth=.85,r.stroke()}e.typingActive&&e.buffer.length>0&&Gt(r,{text:e.buffer,bornMs:f,holdMs:999999,fadeMs:1,yFrac:e.activeKind==="harmonic"?.5:.16,kind:"prompt"},l,a,f,!0);for(let w=e.phrases.length-1;w>=0;w--)Gt(r,e.phrases[w],l,a,f,!1)||e.phrases.splice(w,1)};return o.addEventListener("compositionstart",V),o.addEventListener("compositionend",C),o.addEventListener("input",dt),o.addEventListener("keydown",Z),window.addEventListener("keydown",N),window.addEventListener("keyup",$),u.addEventListener("pointerdown",rt),u.addEventListener("contextmenu",et),window.addEventListener("pointermove",nt),window.addEventListener("pointerup",tt),window.addEventListener("pointercancel",tt),window.addEventListener("wheel",mt,{passive:!1}),window.addEventListener("resize",m),document.addEventListener("visibilitychange",at),m(),z(),x=window.requestAnimationFrame(vt),()=>{window.cancelAnimationFrame(x),window.clearTimeout(G),R(),d.destroy(),n.destroy(),o.removeEventListener("compositionstart",V),o.removeEventListener("compositionend",C),o.removeEventListener("input",dt),o.removeEventListener("keydown",Z),window.removeEventListener("keydown",N),window.removeEventListener("keyup",$),u.removeEventListener("pointerdown",rt),u.removeEventListener("contextmenu",et),window.removeEventListener("pointermove",nt),window.removeEventListener("pointerup",tt),window.removeEventListener("pointercancel",tt),window.removeEventListener("wheel",mt),window.removeEventListener("resize",m),document.removeEventListener("visibilitychange",at)}},[]),Tt.jsxs(Tt.Fragment,{children:[Tt.jsx("canvas",{ref:p,className:"aq-space-gl"}),Tt.jsx("canvas",{ref:t,className:"aq-space-canvas"}),Tt.jsx("textarea",{ref:i,className:"aq-space-intake",autoComplete:"off",autoCorrect:"off",autoCapitalize:"off",spellCheck:!1,"aria-label":"plato"})]})}typeof window<"u"&&"serviceWorker"in navigator&&window.addEventListener("load",()=>{navigator.serviceWorker.register("/sw.js").catch(()=>{})});const Xt=document.getElementById("root");Xt&&Zt.createRoot(Xt).render(Tt.jsx(Ft.StrictMode,{children:Tt.jsx(De,{})}));
