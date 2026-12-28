import sys
S=sys.argv[1];o=open(S+'/index-before.html').read()
def between(a,b):
    i=o.index(a);return o[i:o.index(b,i)]
css=between('<meta name="claude','.desk{display:grid')
css=css.replace('/* Layout: the player opens the page with the decision beside it (right under it on a phone), then what the numbers show, then the list of all animations. Look taken from data_clips.html */','/* Layout: the player opens the page, beside it the picture the movement starts from and the decision (right under it on a phone), then the list. Only movements that passed export.py arrive here. Look taken from data_clips.html */')
stage3=between('/* ---- the stage ---- */','function build(){')
head='''.desk{display:grid;grid-template-columns:minmax(0,1fr) 340px;grid-template-areas:"stage side" "views side" "more side";gap:12px 20px;align-items:start;grid-template-rows:auto auto 1fr}
.desk>*{min-width:0}
.play{grid-area:stage;display:grid;gap:8px}.views{grid-area:views}.more{grid-area:more;gap:8px 20px}.side{grid-area:side;display:grid;gap:12px}.side>*{min-width:0}
.stage{position:relative;background:var(--stage);color:var(--on-stage);border-radius:6px;overflow:hidden;aspect-ratio:3/2;max-height:72vh;width:100%}
.stage canvas,.stage img,.stage svg{position:absolute;inset:0;width:100%;height:100%;display:block}
.stage canvas{touch-action:none}.stage img{object-fit:contain}.stage svg{pointer-events:none}.stage circle{fill:none;stroke:#fff;stroke-width:1.6;vector-effect:non-scaling-stroke}
.stage.four canvas{touch-action:pan-y;cursor:pointer}.stage.start canvas{touch-action:auto}
.stage>p{position:absolute;inset:0;display:grid;place-items:center;text-align:center;padding:20px;max-width:none;pointer-events:none}
.tag{position:absolute;left:0;top:0;pointer-events:none;font-size:.8rem;line-height:1.2;padding:3px 7px;border-radius:4px;white-space:nowrap;background:#10161380;color:var(--on-stage)}
.tag.name{background:none;font-weight:600;opacity:.85}
.time{display:grid;grid-template-columns:auto minmax(0,1fr);gap:2px 10px;align-items:center;font-size:.9rem}
.time label{font-size:.9rem;font-weight:500}.time input{width:100%;margin:0;min-height:36px;accent-color:var(--accent)}
.drive{display:flex;gap:8px;align-items:center}.drive #run{min-width:84px;font-weight:600}.drive .set{flex-wrap:nowrap}
#at{font-variant-numeric:tabular-nums;font-size:.9rem;color:var(--dim);margin-left:auto;white-space:nowrap}
.from{padding:0;overflow:hidden;display:block;width:100%;background:var(--stage);text-align:left}.from img{display:block;width:100%;max-height:230px;object-fit:contain}
.credit{font-size:.86rem;margin-top:5px}.credit a{color:var(--accent)}
.two{display:grid;grid-template-columns:1fr 1fr;gap:8px}.two .yes,.two .no{min-height:54px;font-weight:600}
textarea{width:100%;min-height:76px;padding:10px;border:1px solid var(--line);border-radius:6px;background:var(--card);resize:vertical;display:block;margin-top:4px}
.saved{min-height:1.4em;font-size:.9rem;color:var(--dim)}
.passed{display:grid;gap:6px;font-size:.93rem}
.key{display:inline-block;width:.75em;height:.75em;border-radius:50%;margin-right:5px;vertical-align:-.03em}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(155px,1fr));gap:8px}
.clip{text-align:left;padding:9px 11px;display:grid;align-content:start;font-size:.88rem;line-height:1.35}.clip b{font-size:.96rem}
.clip[aria-current="true"]{outline:3px solid var(--accent)}
.state.yes{color:var(--yes);font-weight:600}.state.no{color:var(--no);font-weight:600}
section{display:grid;gap:12px}section>*{min-width:0}
.filters{display:flex;flex-wrap:wrap;gap:10px}.filters label{flex:0 1 200px}.filters select{width:100%;margin-top:3px}
#none{font-size:1.15rem;padding-block:24vh;text-align:center;max-width:none}
@media (max-width:900px){.desk{grid-template-columns:minmax(0,1fr);grid-template-areas:"stage" "side" "views" "more";grid-template-rows:none}
 .side{grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:10px 16px;align-items:start;grid-template-areas:"pic who" "pic judge" "text text" "passed passed"}.pic{grid-area:pic}.who{grid-area:who}.judge{grid-area:judge}.say{grid-area:text}.passed{grid-area:passed}}
@media (max-width:560px){.stage{aspect-ratio:10/8.6}.side{grid-template-columns:minmax(0,1fr);grid-template-areas:"who" "judge" "text" "pic" "passed"}.views .set{width:100%}.views button{flex:1 1 30%;padding:8px 4px}.drive{flex-wrap:wrap}.drive #run{min-width:70px}.drive button{padding:8px 10px}#at{width:100%;margin:0}h1{font-size:1.25rem}}
</style>
<p id="none" hidden></p>
<main id="all" hidden>
<section class="desk" aria-label="Player">
  <div class="play">
    <div class="stage" id="stage"><img id="under" alt="" hidden><canvas id="c" tabindex="0" aria-label="The moving ape. Drag to turn it, pinch or scroll to zoom."></canvas><svg id="rings" hidden aria-hidden="true"></svg><div id="tags" aria-hidden="true"></div><p id="wait">Loading</p></div>
    <div id="moving" style="display:grid;gap:8px">
      <div class="time"><label for="slide">Time</label><input type="range" id="slide" min="0" max="1" value="0" step="1"></div>
      <div class="drive">
        <button id="run">Pause</button>
        <span class="set" role="group" aria-label="One picture at a time"><button id="back" aria-label="One picture back">&#8722; 1</button><button id="fwd" aria-label="One picture forward">+ 1</button></span>
        <span class="set" id="speed" role="group" aria-label="Speed"></span>
        <span id="at"></span>
      </div>
    </div>
    <div id="laid" hidden><div class="time"><label for="strong">Ape strength</label><input type="range" id="strong" min="0" max="100" value="70"></div>
      <p class="dim" style="font-size:.9rem">The first moment of the movement, laid over the picture it starts from.<span id="ringed"> White rings are the joints a person marked on the picture.</span></p></div>
  </div>
  <div class="side">
    <div class="pic"><button class="from" id="from" aria-label="Lay the ape over the start picture"><img id="thumb" alt="Start picture"></button><p class="credit dim" id="credit"></p></div>
    <div class="who"><h1 id="name"></h1><p id="facts" class="dim"></p></div>
    <div class="judge" style="display:grid;gap:8px;align-content:start"><div class="two" role="group" aria-label="Your decision on this movement"><button class="yes" id="yes" disabled>Approve</button><button class="no" id="no" disabled>Reject</button></div>
      <div class="two" id="turns"><button id="prev">Previous</button><button id="next">Next</button></div></div>
    <div class="say"><label for="text">Your comment</label><textarea id="text" disabled></textarea><div class="saved" id="saved" aria-live="polite"></div></div>
    <div class="passed" id="passed"></div>
  </div>
  <div class="views"><div class="set" id="views" role="group" aria-label="View"></div></div>
  <div class="row more" id="more"><span class="set" id="look" role="group" aria-label="Body"></span><span class="set" id="cam" role="group" aria-label="Camera"></span>
    <p class="dim" style="font-size:.9rem"><span class="key" style="background:#4aa3ff"></span>its left <span class="key" style="background:#ff6a5e;margin-left:10px"></span>its right</p></div>
</section>
<section id="list" aria-labelledby="hl"><h2 id="hl">All movements</h2>
  <div class="filters" id="filters"><label>Ape<select id="fa"></select></label><label>Decision<select id="fs"></select></label></div>
  <p id="total" class="dim"></p><div class="grid" id="grid"></div></section>
</main>
<script src="https://cdn.jsdelivr.net/npm/three@0.147.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.147.0/examples/js/controls/OrbitControls.js"></script>
<script>
const $=i=>document.getElementById(i),UNIT=4e-4,cap=s=>s[0].toUpperCase()+s.slice(1);
let L=[],cur=null,D=null,i=0,run=true,speed=1,view='turn',look='solid',follow=true,db=null,ready=false,R={},turn=0,dirty=true;
const press=(b,on)=>b.setAttribute('aria-pressed',on),verdict=id=>R[id]?.verdict||null;
function set(box,items,now,pick){$(box).replaceChildren(...items.map(([k,t])=>{const b=document.createElement('button');b.textContent=t;b.id=box+'-'+k;press(b,k===now);b.onclick=()=>{pick(k);[...$(box).children].forEach(x=>press(x,x===b));dirty=true};return b}))}
const el=(t,text,cls)=>{const e=document.createElement(t);if(text!=null)e.textContent=text;if(cls)e.className=cls;return e};

'''
b=between('function build(){','// the ape faces +x')
def r(s,a,c):
    assert s.count(a)==1,(s.count(a),a);return s.replace(a,c)
stage3=r(stage3,"let gl,scene,over,persp,ortho,turnC,flatC,body,ghost,pre,shade,bones,marks,area,pole,ground;","let gl,scene,over,persp,ortho,shot,turnC,flatC,body,ghost,pre,shade,bones,marks,area,pole,ground,net;")
stage3=r(stage3,",WARN=COL(0xffc233),GOOD=COL(0x86e3bb),PLAIN=COL(0xdfe8e2)",",PLAIN=COL(0xdfe8e2)")
b=r(b,"antialias:true}","antialias:true,alpha:true}")
b=r(b,"gl.setClearColor(0x27312c);","")
b=r(b,"persp.up.set(0,0,1);","persp.up.set(0,0,1);\n  shot=new THREE.PerspectiveCamera();shot.matrixAutoUpdate=false;")
b=r(b,"const net=new","net=new")
b=r(b,"marks=mesh(cones(460,10,2),mat())","marks=mesh(cones(200,10,2),mat())")
b=r(b,"pole=mesh(cones(1,32,2)","pole=mesh(cones(400,32,6)")
b=r(b,"aim();strips();dirty=true","aim();dirty=true")
geo=between('// the ape faces +x','function aim(){')
geo=r(geo,"const rides=()=>D.pole&&D.pole[0]==='z',mid=()=>D.follow[D.n>>1],spot=k=>{const f=follow?D.follow[k]:mid();return[f[0],0,f[1]]};","const rides=()=>D.follow[D.n-1][2]!==0,spot=k=>D.follow[follow?k:D.n>>1];")
aim=between('function aim(){','function shift(){')
aim=r(aim,"if(!D||!has3)return;","if(!D||!has3)return;if(view==='start'){turnC.enabled=flatC.enabled=false;return}")
aim=r(aim,"const w=(90-D.yaw)*Math.PI/180,eye=unit([3.4*Math.cos(w),3.4*Math.sin(w),D.up]),","const back=D.camera.back,eye=Math.hypot(back[0],back[1])>.3?unit(back):[0,.96,.28],")
shift=between('function shift(){','const off=')
j=between('J=(k,j)=>[...D.J','function fill(){')
mid='const '+j+'''const chain=(g,m,Q,rad,col)=>{if(Q.length<2)put(g,m++,Q[0],Q[0],rad,rad,col);else for(let q=0;q+1<Q.length;q++)put(g,m++,Q[q],Q[q+1],rad,rad,col);return m};
function fill(){ // everything that belongs to picture i
  const n=D.parts.length,g=body.geometry,A=g.attributes,at=i*n*9,start=view==='start',how=start?'see':look;
  for(let k=0;k<n;k++){const o=at+k*9;for(let q=0;q<3;q++){A.a.array[k*3+q]=D.C[o+q]*UNIT;A.b.array[k*3+q]=D.C[o+3+q]*UNIT;A.lat.array[k*3+q]=D.C[o+6+q]/32000}}
  sent(g,n);
  body.visible=how==='solid';pre.visible=ghost.visible=how==='see';shade.visible=how!=='joints'&&!start;bones.visible=how!=='solid';ground.visible=net.visible=!start;marks.visible=area.visible=how!=='solid'&&!start;
  const b=bones.geometry;let m=0;for(const [p,q,c] of BONES)put(b,m++,J(i,p),J(i,q),.009,.009,c);
  for(let j=0;j<18;j++)put(b,m++,J(i,j),J(i,j),.018,.018,j<2?MID:(j>=2&&j<6)||(j>=10&&j<14)?LEFT:RIGHT);sent(b,m);
  m=0;for(const o of D.objects)m=chain(pole.geometry,m,o.at[o.at.length>1?i:0],o.radius,COL(0xa9835a));sent(pole.geometry,m);pole.visible=m>0;pole.material.uniforms.alpha.value=start?.55:1;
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
function credit(c){const s=c.source,p=$('credit');p.replaceChildren(`Start picture: ${s.kind==='video'?'from a film':'photograph'} by ${s.maker||'unknown'}${s.licence?', '+s.licence:''}. `);if(/^https:\\/\\//.test(s.url||'')){const a=el('a','Where it is from');a.href=s.url;a.target='_blank';a.rel='noopener';p.append(a)}}
async function open(c){
  if(!c)return;flush();const my=++turn;cur=c;$('name').textContent=c.title;$('facts').textContent=`${cap(c.species)}, ${(c.pictures/c.fps).toFixed(1)} seconds`;$('saved').textContent=ready||!asked?'':NOSAVE;$('text').value=R[c.id]?.comment||'';
  $('thumb').src=$('under').src=`pictures/${c.id}.jpg`;credit(c);$('passed').replaceChildren(el('p',c.passed),...c.published.map(t=>el('p',t)));judge();grid();$('wait').hidden=false;$('wait').textContent='Loading';
  try{const d=await data(c);if(my!==turn)return;D=d;i=0;owed=0;$('slide').max=D.n-1;$('wait').hidden=has3;if(!has3)$('wait').textContent='The 3D view did not load. Check your connection and reload the page.';
    const [w,h]=D.camera.size,G=$('rings');G.setAttribute('viewBox',`0 0 ${w} ${h}`);G.replaceChildren(...D.camera.marks.map(p=>{const q=document.createElementNS('http://www.w3.org/2000/svg','circle');q.setAttribute('cx',p[0]);q.setAttribute('cy',p[1]);q.setAttribute('r',w/130);return q}));$('ringed').hidden=!D.camera.marks.length;
    if(has3){D.parts.forEach((q,k)=>{body.geometry.attributes.col.array.set(tint(q),k*3);body.geometry.attributes.r.array.set(D.size[k],k*4)});last=spot(0);aim()}
    show(0);const A=pick(),nx=A[A.indexOf(c)+1];if(nx)data(nx).catch(()=>{});
  }catch(e){if(my===turn){D=null;$('wait').hidden=false;$('wait').textContent='This movement did not load. Tap Next and come back to it.';console.error(e)}}
}
'''
save=between("function judge(){","const options=")
start='''const NOSAVE='This view cannot save. Open the page while signed in to claude.ai.';let asked=false;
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
'''
tail=o[o.index("  db.collection('moves')"):]
open('control/wbc/worldmodel/moves_page/index.html','w').write(css+head+stage3+b+geo+aim+shift+mid+save+start+tail)
