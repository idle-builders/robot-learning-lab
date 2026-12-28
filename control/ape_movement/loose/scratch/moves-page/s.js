
const $=i=>document.getElementById(i),UNIT=4e-4,cap=s=>s[0].toUpperCase()+s.slice(1);
let L=[],cur=null,D=null,i=0,run=true,speed=1,view='turn',look='solid',follow=true,db=null,ready=false,R={},turn=0,dirty=true;
const press=(b,on)=>b.setAttribute('aria-pressed',on),verdict=id=>R[id]?.verdict||null;
function set(box,items,now,pick){$(box).replaceChildren(...items.map(([k,t])=>{const b=document.createElement('button');b.textContent=t;b.id=box+'-'+k;press(b,k===now);b.onclick=()=>{pick(k);[...$(box).children].forEach(x=>press(x,x===b));dirty=true};return b}))}
const el=(t,text,cls)=>{const e=document.createElement(t);if(text!=null)e.textContent=text;if(cls)e.className=cls;return e};

/* ---- the stage ---- */
const has3=!!window.THREE;let gl,scene,over,persp,ortho,shot,turnC,flatC,body,ghost,pre,shade,bones,marks,area,pole,ground,net;
const COL=h=>[(h>>16&255)/255,(h>>8&255)/255,(h&255)/255],mix=(a,b,k)=>a.map((v,j)=>v*(1-k)+b[j]*k);
const CLAY=COL(0xc9bfae),LEFT=COL(0x4aa3ff),RIGHT=COL(0xff6a5e),MID=COL(0xf4f7f5),PLAIN=COL(0xdfe8e2);
const tint=p=>p==='trunk'?CLAY:p==='head'?mix(CLAY,[1,1,1],.1):p==='face'?mix(CLAY,[.35,.25,.2],.35):mix(CLAY,p[0]==='l'?LEFT:RIGHT,/hand|foot/.test(p)?.6:.18);
const VERT=`attribute float end;attribute vec3 a,b,lat,col;attribute vec4 r;uniform float flatten;varying vec3 n,c;
void main(){vec3 d=b-a;float L=length(d);vec3 ax=L>1e-5?d/L:vec3(1.,0.,0.);vec3 l=lat-ax*dot(lat,ax);if(dot(l,l)<1e-6){l=abs(ax.z)<.9?cross(ax,vec3(0.,0.,1.)):cross(ax,vec3(1.,0.,0.));}l=normalize(l);vec3 e=cross(ax,l);
float q=mix(r.x,r.y,end),w=mix(r.z,r.w,end);vec3 p=mix(a,b,end)+q*(position.x*ax+position.y*w*l+position.z*e);if(flatten>.5)p.z=.002;
n=normalize(position.x*ax+position.y/w*l+position.z*e+ax*(L>.03?(r.x-r.y)/L*(1.-abs(position.x)):0.));c=col;gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);}`;
const FRAG=`varying vec3 n,c;uniform float alpha,flatten;uniform vec3 dark;void main(){if(flatten>.5){gl_FragColor=vec4(dark,1.);return;}vec3 m=normalize(n);float s=.52+.42*max(dot(m,vec3(.303,.505,.808)),0.)+.1*m.z;gl_FragColor=vec4(c*s,alpha);}`;
const mat=(o={},u={})=>new THREE.ShaderMaterial({vertexShader:VERT,fragmentShader:FRAG,side:THREE.DoubleSide,uniforms:{alpha:{value:1},flatten:{value:0},dark:{value:new THREE.Color(0x1f2824)},...u},...o});
function cones(max,seg=24,half=6){ // rounded cones drawn many at once: a, b = ends, lat = the wide direction, r = radii and widths at both ends
  const g=new THREE.InstancedBufferGeometry(),P=[],E=[],I=[],rows=[];
  for(let k=0;k<=half;k++)rows.push([-Math.PI/2+k*Math.PI/2/half,0]);for(let k=0;k<=half;k++)rows.push([k*Math.PI/2/half,1]);
  for(const [t,e] of rows)for(let s=0;s<seg;s++){const f=s/seg*2*Math.PI;P.push(Math.sin(t),Math.cos(t)*Math.cos(f),Math.cos(t)*Math.sin(f));E.push(e)}
  for(let k=0;k+1<rows.length;k++)for(let s=0;s<seg;s++){const p=k*seg+s,q=k*seg+(s+1)%seg;I.push(p,q,p+seg,q,q+seg,p+seg)}
  g.setAttribute('position',new THREE.Float32BufferAttribute(P,3));g.setAttribute('end',new THREE.Float32BufferAttribute(E,1));g.setIndex(I);
  for(const [n,s] of [['a',3],['b',3],['lat',3],['col',3],['r',4]])g.setAttribute(n,new THREE.InstancedBufferAttribute(new Float32Array(max*s),s).setUsage(THREE.DynamicDrawUsage));
  g.instanceCount=0;return g;
}
const put=(g,k,a,b,ra,rb,col,lat=[0,0,1],wa=1,wb=1)=>{const A=g.attributes;A.a.array.set(a,k*3);A.b.array.set(b,k*3);A.lat.array.set(lat,k*3);A.col.array.set(col,k*3);A.r.array.set([ra,rb,wa,wb],k*4)};
const sent=(g,n)=>{g.instanceCount=n;for(const k of ['a','b','lat','col','r'])g.attributes[k].needsUpdate=true};
const mesh=(g,m,o=0)=>{const x=new THREE.Mesh(g,m);x.frustumCulled=false;x.renderOrder=o;return x};
function build(){
  gl=new THREE.WebGLRenderer({canvas:$('c'),antialias:true,alpha:true});gl.setPixelRatio(Math.min(devicePixelRatio||1,2));gl.autoClear=false;
  scene=new THREE.Scene();over=new THREE.Scene();
  persp=new THREE.PerspectiveCamera(30,1.5,.05,200);ortho=new THREE.OrthographicCamera(-1,1,1,-1,.1,200);persp.up.set(0,0,1);
  shot=new THREE.PerspectiveCamera();shot.matrixAutoUpdate=false;
  ground=new THREE.Mesh(new THREE.BoxGeometry(60,60,20),new THREE.MeshBasicMaterial({color:0x3a4740,polygonOffset:true,polygonOffsetFactor:2,polygonOffsetUnits:4}));ground.position.z=-10;scene.add(ground);
  net=new THREE.GridHelper(60,120,0x55645b,0x4a5850);net.rotation.x=Math.PI/2;net.position.z=.0005;scene.add(net);
  const g=cones(48);body=mesh(g,mat());pre=mesh(g,mat({colorWrite:false}),1);ghost=mesh(g,mat({transparent:true,depthWrite:false},{alpha:{value:.5}}),2);
  shade=mesh(g,mat({polygonOffset:true,polygonOffsetFactor:-1,polygonOffsetUnits:-2},{flatten:{value:1}}));scene.add(body,pre,ghost,shade);
  const ag=new THREE.BufferGeometry();ag.setAttribute('position',new THREE.BufferAttribute(new Float32Array(400*9),3).setUsage(THREE.DynamicDrawUsage));
  area=mesh(ag,new THREE.MeshBasicMaterial({transparent:true,opacity:.38,side:THREE.DoubleSide,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-2,polygonOffsetUnits:-4}),1);scene.add(area);
  bones=mesh(cones(48,12,3),mat());marks=mesh(cones(200,10,2),mat());over.add(bones,marks);
  pole=mesh(cones(400,32,6),mat({transparent:true}));scene.add(pole);
  turnC=new THREE.OrbitControls(persp,$('c'));turnC.enableDamping=false;turnC.minDistance=.6;turnC.maxDistance=30;turnC.zoomSpeed=.8;
  flatC=new THREE.OrbitControls(ortho,$('c'));flatC.enableRotate=false;flatC.screenSpacePanning=true;flatC.mouseButtons={LEFT:THREE.MOUSE.PAN,MIDDLE:THREE.MOUSE.DOLLY,RIGHT:THREE.MOUSE.PAN};flatC.touches={ONE:THREE.TOUCH.PAN,TWO:THREE.TOUCH.DOLLY_PAN};
  for(const k of [turnC,flatC])k.addEventListener('change',()=>dirty=true);
  $('c').addEventListener('webglcontextrestored',()=>dirty=true);
  new ResizeObserver(()=>{const b=$('stage').getBoundingClientRect();if(!b.width||!b.height)return;gl.setSize(b.width,b.height,false);aim();dirty=true}).observe($('stage'));
  $('c').addEventListener('click',e=>{if(view!=='four')return;const b=$('stage').getBoundingClientRect(),k=(e.clientX-b.left>b.width/2?1:0)+(e.clientY-b.top>b.height/2?2:0);$('views-'+FOUR[k]).click()});
}
// the ape faces +x with its left side at +y: where the eye is and which way is up in the picture
const FLAT={left:[[0,1,0],[0,0,1],'Left side'],front:[[1,0,0],[0,0,1],'Front'],back:[[-1,0,0],[0,0,1],'Behind'],above:[[0,0,1],[1,0,0],'Above']},FOUR=['left','front','back','above'];
const sub=(a,b)=>a.map((v,k)=>v-b[k]),dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],unit=a=>{const n=Math.hypot(...a);return a.map(v=>v/n)};
const rides=()=>D.follow[D.n-1][2]!==0,spot=k=>D.follow[follow?k:D.n>>1];
function extent(eye,up){ // how much of the picture the ape needs from this side, measured from the point the camera follows
  const u=cross(up,eye),v=up,B=[1e9,-1e9,1e9,-1e9];
  for(let k=0;k<D.n;k+=2){const s=spot(k);for(let j=0;j<18;j++){const p=sub([D.J[(k*18+j)*3],D.J[(k*18+j)*3+1],D.J[(k*18+j)*3+2]],s),x=dot(p,u),y=dot(p,v);B[0]=Math.min(B[0],x);B[1]=Math.max(B[1],x);B[2]=Math.min(B[2],y);B[3]=Math.max(B[3],y)}
    if(!rides()&&up[2]>.5)B[2]=Math.min(B[2],-s[2])}
  const x=(B[0]+B[1])/2,y=(B[2]+B[3])/2;return{c:[0,1,2].map(k=>u[k]*x+v[k]*y),w:(B[1]-B[0])/2+.24,h:(B[3]-B[2])/2+.22};
}
function place(cam,name,k,aspect){
  const [eye,up]=FLAT[name],e=extent(eye,up),t=spot(k).map((v,j)=>v+e.c[j]),h=Math.max(e.h,e.w/aspect);
  cam.up.set(...up);cam.position.set(...t.map((v,j)=>v+eye[j]*60));cam.left=-h*aspect;cam.right=h*aspect;cam.top=h;cam.bottom=-h;cam.zoom=1;cam.lookAt(...t);cam.updateProjectionMatrix();return t;
}
let last=[0,0,0];
function aim(){ // put the camera at its starting place for this animation and view
  if(!D||!has3)return;if(view==='start'){turnC.enabled=flatC.enabled=false;return}const b=$('stage').getBoundingClientRect(),as=b.width/b.height;last=spot(i);turnC.enabled=view==='turn';flatC.enabled=!!FLAT[view];
  if(view==='turn'){const back=D.camera.back,eye=Math.hypot(back[0],back[1])>.3?unit(back):[0,.96,.28],r=unit(cross([0,0,1],eye)),e=extent(eye,cross(eye,r)),t=last.map((v,j)=>v+e.c[j]);persp.aspect=as;
    const d=Math.max(e.h,e.w/as)/Math.tan(persp.fov*Math.PI/360)+.4;persp.position.set(...t.map((v,j)=>v+eye[j]*d));turnC.target.set(...t);persp.updateProjectionMatrix();turnC.update()}
  else if(FLAT[view]){const t=place(ortho,view,i,as);flatC.object=ortho;flatC.target.set(...t)}
  dirty=true;
}
function shift(){const s=spot(i),d=sub(s,last);last=s;if(view==='turn'){persp.position.add(new THREE.Vector3(...d));turnC.target.add(new THREE.Vector3(...d))}else if(FLAT[view]){ortho.position.add(new THREE.Vector3(...d));flatC.target.add(new THREE.Vector3(...d))}}
const BONES=[];{const N='neck head l_shoulder l_elbow l_wrist l_hand r_shoulder r_elbow r_wrist r_hand l_hip l_knee l_ankle l_toe r_hip r_knee r_ankle r_toe'.split(' '),x=n=>N.indexOf(n);
  for(const s of 'lr')for(const [a,b] of [['shoulder','elbow'],['elbow','wrist'],['wrist','hand'],['hip','knee'],['knee','ankle'],['ankle','toe'],['shoulder','neck'],['hip','neck']])BONES.push([x(s+'_'+a),b==='neck'?0:x(s+'_'+b),s==='l'?LEFT:RIGHT]);BONES.push([1,0,MID])}
const J=(k,j)=>[...D.J.subarray((k*18+j)*3,(k*18+j)*3+3)];
const rod=(g,m,Q,rad,col)=>{if(Q.length<2)put(g,m++,Q[0],Q[0],rad,rad,col);else for(let q=0;q+1<Q.length;q++)put(g,m++,Q[q],Q[q+1],rad,rad,col);return m};
function fill(){ // everything that belongs to picture i
  const n=D.parts.length,g=body.geometry,A=g.attributes,at=i*n*9,start=view==='start',how=start?'see':look;
  for(let k=0;k<n;k++){const o=at+k*9;for(let q=0;q<3;q++){A.a.array[k*3+q]=D.C[o+q]*UNIT;A.b.array[k*3+q]=D.C[o+3+q]*UNIT;A.lat.array[k*3+q]=D.C[o+6+q]/32000}}
  sent(g,n);
  body.visible=how==='solid';pre.visible=ghost.visible=how==='see';shade.visible=how!=='joints'&&!start;bones.visible=how!=='solid';ground.visible=net.visible=!start;marks.visible=area.visible=how!=='solid'&&!start;
  const b=bones.geometry;let m=0;for(const [p,q,c] of BONES)put(b,m++,J(i,p),J(i,q),.009,.009,c);
  for(let j=0;j<18;j++)put(b,m++,J(i,j),J(i,j),.018,.018,j<2?MID:(j>=2&&j<6)||(j>=10&&j<14)?LEFT:RIGHT);sent(b,m);
  m=0;for(const o of D.objects)m=rod(pole.geometry,m,o.at[o.at.length>1?i:0],o.radius,COL(0xa9835a));sent(pole.geometry,m);pole.visible=m>0;pole.material.uniforms.alpha.value=start?.55:1;
  const M=marks.geometry,c=D.com[i],H=D.hull[i];m=0;
  if(!D.holds[i]){put(M,m++,c,[c[0],c[1],0],.005,.005,PLAIN);put(M,m++,[c[0],c[1],.004],[c[0],c[1],.004],.03,.03,PLAIN)}
  put(M,m++,c,c,.034,.034,PLAIN);for(let k=0;k<H.length&&H.length>2;k++)put(M,m++,[...H[k],.004],[...H[(k+1)%H.length],.004],.005,.005,PLAIN);sent(M,m);
  const V=area.geometry.attributes.position;let k=0;for(let q=1;q+1<H.length;q++)for(const p of [H[0],H[q],H[q+1]])V.setXYZ(k++,p[0],p[1],.003);V.needsUpdate=true;area.geometry.setDrawRange(0,k);area.material.color.setRGB(...PLAIN);
}
function shoot(W,H){ // the stored camera of the start picture, with the picture fitted into the stage
  const c=D.camera,[w,h]=c.size,s=Math.min(W/w,H/h),x=(W-s*w)/2+s*c.centre[0],y=(H-s*h)/2+s*c.centre[1],n=.05,f=200;
  shot.matrix.makeBasis(new THREE.Vector3(...c.right),new THREE.Vector3(...c.up),new THREE.Vector3(...c.back)).setPosition(...c.position);
  shot.projectionMatrix.set(2*s*c.focal/W,0,1-2*x/W,0,0,2*s*c.focal/H,2*y/H-1,0,0,0,-(f+n)/(f-n),-2*f*n/(f-n),0,0,-1,0);shot.updateMatrixWorld(true);
}
let tags=[];
function tag(n,text,cls,x,y,w,h){const t=tags[n]||(tags[n]=$('tags').appendChild(el('span')));t.hidden=false;t.textContent=text;t.className='tag '+cls;const b=t.getBoundingClientRect();
  t.style.transform=`translate(${Math.max(4,Math.min(x,w-b.width-4))}px,${Math.max(4,Math.min(y,h-b.height-4))}px)`;return n+1}
function draw(){
  if(!D||!has3)return;fill();const b=$('stage').getBoundingClientRect(),W=b.width,H=b.height,start=view==='start';let n=0;
  const P=view==='four'?FOUR.map((v,k)=>[v,k%2*W/2,k<2?0:H/2,W/2,H/2]):[[view,0,0,W,H]];
  gl.setClearColor(0x27312c,start?0:1);gl.setScissorTest(true);if(start)shoot(W,H);
  for(const [v,x,y,w,h] of P){
    const cam=v==='turn'?persp:start?shot:ortho;if(view==='four')place(ortho,v,i,w/h);cam.updateMatrixWorld();
    gl.setViewport(x,H-y-h,w,h);gl.setScissor(x,H-y-h,w-(view==='four'&&!x?1:0),h-(view==='four'&&!y?1:0));gl.clear();gl.render(scene,cam);gl.clearDepth();gl.render(over,cam);
    if(view==='four')n=tag(n,FLAT[v][2],'name',x+4,y+4,x+w,y+h);
    else if(marks.visible){const q=new THREE.Vector3(...D.com[i]).project(cam);if(Math.abs(q.x)<1&&Math.abs(q.y)<1)n=tag(n,'Balance point','',(q.x+1)/2*W+12,(1-q.y)/2*H,W,H)}
  }
  gl.setScissorTest(false);for(;n<tags.length;n++)tags[n].hidden=true;
}

/* ---- time ---- */
function show(k){if(!D)return;i=(k%D.n+D.n)%D.n;$('slide').value=i;$('at').textContent=`${(i/D.fps).toFixed(2)} of ${((D.n-1)/D.fps).toFixed(2)} seconds`;if(has3&&view!=='start')shift();dirty=true}
function setRun(on){run=on;$('run').textContent=on?'Pause':'Play'}
let old=0,owed=0;
function tick(t){const dt=Math.min(.2,(t-old)/1000);old=t;if(run&&D&&view!=='start'){owed+=dt*D.fps*speed;const k=Math.floor(owed);if(k){owed-=k;show(i+k)}}if(dirty&&D){dirty=false;draw()}requestAnimationFrame(tick)}
function look_(v){ // turn to a view; the start picture belongs to the first moment only
  const s=v==='start';if(s)show(0);view=v;$('stage').classList.toggle('four',v==='four');$('stage').classList.toggle('start',s);$('moving').hidden=$('more').hidden=s;$('laid').hidden=$('under').hidden=$('rings').hidden=!s;$('c').style.opacity=s?$('strong').value/100:1;aim();dirty=true}
$('strong').oninput=()=>{if(view==='start')$('c').style.opacity=$('strong').value/100};
$('from').onclick=()=>{$('views-start').click();$('stage').scrollIntoView({block:'nearest'})};

/* ---- the list, opening one, saving ---- */
const pick=()=>L.filter(c=>($('fa').value==='all'||c.species===$('fa').value)&&({all:1,open:!verdict(c.id),yes:verdict(c.id)==='yes',no:verdict(c.id)==='no'})[$('fs').value]);
function grid(){const A=pick(),done=L.filter(c=>verdict(c.id)).length;$('total').textContent=`${A.length===L.length?L.length+' in all':A.length+' of '+L.length+' shown'}. You have decided on ${done}.`;
  $('grid').replaceChildren(...A.map(c=>{const b=el('button',null,'clip'),v=verdict(c.id);if(c===cur)b.setAttribute('aria-current','true');b.append(el('b',c.title),el('span',cap(c.species)),el('span',(v==='yes'?'Approved':v==='no'?'Rejected':'Undecided')+(R[c.id]?.comment?', comment':''),'state '+(v||'')));b.onclick=()=>{open(c);$('stage').scrollIntoView({block:'start'})};return b}));
  if(!A.length)$('grid').append(el('p','No movements match. Change a choice above.','dim'))}
const kept=new Map(),bytes=s=>new Int16Array(Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer);
function data(c){let p=kept.get(c.id);if(!p){p=fetch(`moves/${c.id}.json`).then(r=>{if(!r.ok)throw 0;return r.json()}).then(d=>({...d,C:bytes(d.cones),J:Float32Array.from(bytes(d.joints),v=>v*UNIT)}));p.catch(()=>kept.delete(c.id));kept.set(c.id,p)}return p}
function credit(c){const s=c.source,p=$('credit');p.replaceChildren(`Start picture: ${s.kind==='video'?'from a film':'photograph'} by ${s.maker||'unknown'}${s.licence?', '+s.licence:''}. `);if(/^https:\/\//.test(s.url||'')){const a=el('a','Where it is from');a.href=s.url;a.target='_blank';a.rel='noopener';p.append(a)}}
async function open(c){
  if(!c)return;flush();const my=++turn;cur=c;$('name').textContent=c.title;$('facts').textContent=`${cap(c.species)}, ${(c.pictures/c.fps).toFixed(1)} seconds`;$('saved').textContent=ready||!asked?'':NOSAVE;$('text').value=R[c.id]?.comment||'';
  $('thumb').src=$('under').src=`pictures/${c.id}.jpg`;credit(c);$('passed').replaceChildren(el('p',c.passed),...c.published.map(t=>el('p',t)));judge();grid();$('wait').hidden=false;$('wait').textContent='Loading';
  try{const d=await data(c);if(my!==turn)return;D=d;i=0;owed=0;$('slide').max=D.n-1;$('wait').hidden=has3;if(!has3)$('wait').textContent='The 3D view did not load. Check your connection and reload the page.';
    const [w,h]=D.camera.size,G=$('rings');G.setAttribute('viewBox',`0 0 ${w} ${h}`);G.replaceChildren(...D.camera.marks.map(p=>{const q=document.createElementNS('http://www.w3.org/2000/svg','circle');q.setAttribute('cx',p[0]);q.setAttribute('cy',p[1]);q.setAttribute('r',w/130);return q}));$('ringed').hidden=!D.camera.marks.length;
    if(has3){D.parts.forEach((q,k)=>{body.geometry.attributes.col.array.set(tint(q),k*3);body.geometry.attributes.r.array.set(D.size[k],k*4)});last=spot(0);aim()}
    show(0);const A=pick(),nx=A[A.indexOf(c)+1];if(nx)data(nx).catch(()=>{});
  }catch(e){if(my===turn){D=null;$('wait').hidden=false;$('wait').textContent='This movement did not load. Tap Next and come back to it.';console.error(e)}}
}
function judge(){const r=R[cur?.id]||{};press($('yes'),r.verdict==='yes');press($('no'),r.verdict==='no');if(document.activeElement!==$('text'))$('text').value=r.comment||''}
const chain={};
function save(id,part){if(!db||!ready)return;R[id]={verdict:null,comment:'',...R[id],...part,at:new Date().toISOString()};const d={...R[id]},say=t=>{if(cur.id===id)$('saved').textContent=t};say('Saving');
  chain[id]=(chain[id]||Promise.resolve()).then(()=>db.doc('moves/'+id).set(d)).then(()=>say('Saved'),()=>say('Not saved. Check your connection and try again.'))}
let timer=null,pending=null;
function flush(){clearTimeout(timer);if(pending){const p=pending;pending=null;p()}}
function decide(v){flush();const id=cur.id;save(id,{verdict:verdict(id)===v?null:v});judge();grid()}
$('yes').onclick=()=>decide('yes');$('no').onclick=()=>decide('no');
$('text').oninput=()=>{const id=cur.id,text=$('text').value;clearTimeout(timer);pending=()=>save(id,{comment:text});timer=setTimeout(flush,700)};$('text').onblur=flush;addEventListener('pagehide',flush);
function go(k){let A=pick();if(!A.length)A=L;const n=A.indexOf(cur);open(n<0?A[0]:A[(n+k+A.length)%A.length])}
$('next').onclick=()=>go(1);$('prev').onclick=()=>go(-1);
$('run').onclick=()=>setRun(!run);const step=k=>{setRun(false);show(i+k)};$('back').onclick=()=>step(-1);$('fwd').onclick=()=>step(1);$('slide').oninput=()=>{setRun(false);show(+$('slide').value)};
const NOSAVE='This view cannot save. Open the page while signed in to claude.ai.';let asked=false;
const options=(s,items)=>$(s).replaceChildren(...items.map(([v,t])=>{const o=el('option',t);o.value=v;return o})),sentence=t=>{$('none').textContent=t;$('none').hidden=false};
(async()=>{
  try{const r=await fetch('moves.json');if(!r.ok)throw 0;L=await r.json()}catch{sentence('The movements did not load. Reload the page.');return}
  if(!L.length){sentence('No movement is ready for you yet.');return}
  $('all').hidden=false;$('list').hidden=$('turns').hidden=L.length<2;$('filters').hidden=L.length<9;
  set('speed',[[1,'Full'],[.5,'Half'],[.25,'Quarter']],speed,s=>speed=s);
  set('views',[['start','Start picture'],['turn','Turn freely'],['left','Left side'],['front','Front'],['back','Behind'],['above','Above'],['four','All four']],view,look_);
  set('look',[['solid','Solid'],['see','See through'],['joints','Joints only']],look,v=>look=v);
  set('cam',[[1,'Camera follows'],[0,'Camera stays']],1,v=>{follow=!!v;aim()});
  if(has3)try{build()}catch(e){$('wait').textContent='This device cannot show 3D.';console.error(e);return}
  options('fa',[['all','All apes'],...[...new Set(L.map(c=>c.species))].map(a=>[a,cap(a)])]);options('fs',[['all','All'],['open','Undecided'],['yes','Approved'],['no','Rejected']]);
  for(const s of ['fa','fs'])$(s).onchange=()=>{grid();const A=pick();if(A.length&&!A.includes(cur))open(A[0])};
  open(L[0]);requestAnimationFrame(tick);
  const none=()=>{asked=true;$('saved').textContent=NOSAVE};
  db=await window.claude?.use?.('db')??null;if(!db){none();return}
  db.collection('moves').onSnapshot(s=>{const there=new Set(s.docs.map(d=>d.id));if(!s.metadata?.fromCache)for(const k in R)if(!there.has(k)&&!chain[k])delete R[k];
    for(const d of s.docs)R[d.id]={...d.data()};if(!ready&&!s.metadata?.fromCache){ready=true;for(const k of ['yes','no','text'])$(k).disabled=false}judge();grid()},none);
})();
