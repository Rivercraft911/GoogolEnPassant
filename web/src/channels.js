import * as T from 'three'
import {v,fit,squares,decode,boardXY,squareName,disposeTree} from './tensor-mesh.js'

// One column per activation channel. Both board axes use public chess
// coordinates, including positions where the model plays Black.
const names={input:'Input',norm1:'Attention norm',q:'Query',k:'Key',v:'Value',bias:'Board bias',
 attention:'Attention',read:'Head output',joined:'Joined heads',projected:'Projection',
 residual:'First residual',norm2:'Feed-forward norm',gated:'SwiGLU',down:'Down projection',output:'Output'}
const fields=[['input'],['norm1'],['q','k','v'],['attention','bias'],['read'],['joined'],['projected'],
 ['residual'],['norm2'],['gated'],['down'],['output']]

function plain(x,n){
  return {d:n,at:(s,c)=>x[s][c]}
}
export function channelFields(t,d,step,move){
  if(d)return fields[step].map(key=>({key,label:names[key],volume:d[key]}))
  if(step===0)return []
  if(step<=10){
    const layer=step===1?t.input:step===10?t.normalized:t.blocks[step-2]
    const label=step===1?'Embedding':step===10?'Final norm':'Pass '+layer.pass+' · Block '+layer.layer
    const opts=[{key:'hidden',label,volume:layer.activations}]
    if(step===10&&t.value)opts.push({key:'value',label:'Value projection',volume:t.value.squares})
    return opts
  }
  if(step===12||step===14)return [{key:'echo',label:step===12?'First read':'Second read',volume:step===12?move.first:move.second}]
  if(step===13)return [{key:'slots',label:'Shared slot reads',volume:t.slotReads}]
  return []
}

export function channelData(item,focus){
  const {key,volume}=item
  const matrix=key==='attention'||key==='bias'
  const echo=key==='echo'||key==='slots'
  const exact=key==='attention'||echo||key==='value'
  const tensor=key==='attention'?plain(volume,64):key==='value'?plain(volume,4):
    echo?{d:key==='slots'?8:2,at:(s,c)=>key==='slots'?volume[Math.floor(c/4)][c%4][s]:volume[c][s]}:decode(volume)
  // For a lookup table, pull out the entire row belonging to one query
  // rather than showing every query's response to a single key.
  const d=tensor.d
  const at=matrix?(s,c)=>tensor.at(c,s):tensor.at
  const title=matrix?'Query square':key==='echo'?'Move query':key==='slots'?'Summary':'Channel'
  const label=matrix?squareName:key==='slots'?c=>'Head '+(c<4?1:2)+' · Slot '+(c%4+1):c=>(c+1)+' / '+d
  const strongest=c=>squares.reduce((p,s)=>Math.abs(at(s,c))>Math.abs(at(p,c))?s:p,0)
  let initial=matrix?focus:0,maximum=0,separation=-1
  for(let c=0;c<d;c++){
    let lo=Infinity,hi=-Infinity
    for(let s=0;s<64;s++){
      const z=at(s,c)
      lo=Math.min(lo,z);hi=Math.max(hi,z)
      maximum=Math.max(maximum,Math.abs(z))
    }
    // Start at the widest positive-to-negative spread for a readable slice.
    const range=hi-lo+Math.max(0,Math.min(hi,-lo))
    if(!matrix&&!echo&&range>separation){initial=c;separation=range}
  }
  const percentage=echo||key==='attention'
  const format=x=>percentage?(100*x).toLocaleString('en-US',{maximumSignificantDigits:4})+'%':
    x.toLocaleString('en-US',{maximumSignificantDigits:4,signDisplay:'exceptZero'})
  return {key,name:item.label,d,at,initial,maximum:maximum||1,exact,title,label,percentage,format,
    focus:matrix||echo?strongest(initial):focus,strongest,
    extra:key==='echo'&&volume[0].length>64?c=>volume[c].slice(64).reduce((a,b)=>a+b,0):null}
}

// All cells share one draw call. The shader projects the selected board
// away from the stack. The original slice stays outlined at its true depth.
const vertex=`
attribute vec3 place;
attribute float activation;
uniform float n, peak, chosen, paper;
varying vec3 rgb;
varying float illumination;
varying vec2 uvSquare;
varying float selected;
void main(){
  float unit=activation/peak;
  float power=pow(clamp(abs(unit),0.,1.),.46);
  vec3 tint=unit<0.?vec3(1.,.21,.039):vec3(.014,.93,.796);
  rgb=mix(vec3(.004,.028,.088),tint,power);
  selected=1.-step(.5,abs(place.x-chosen));
  illumination=.36+.29*abs(normal.y)+.26*abs(normal.z)+.46*abs(normal.x);
  if(paper<.5){
    float w=9.8/n;
    vec3 center=vec3((place.x+.5-.5*n)*w,place.y,-place.z);
    vec3 size=vec3(w*.89,.80+.16*power,.80+.16*power);
    gl_Position=projectionMatrix*modelViewMatrix*vec4(position*size+center,1.);
    rgb=mix(rgb*.77,vec3(1.,.56,.09),selected);
  }else{
    vec3 center=vec3(0.,place.y,-place.z);
    gl_Position=projectionMatrix*modelViewMatrix*vec4(position*vec3(.19,.963,.963)+center,1.);
  }
  uvSquare=position.zy+.5;
}`
const fragment=`
uniform float paper;
varying vec3 rgb;
varying float illumination;
varying vec2 uvSquare;
varying float selected;
void main(){
  vec2 d=min(uvSquare,1.-uvSquare);
  float border=1.-smoothstep(.034,.057,min(d.x,d.y));
  vec3 color=rgb*illumination;
  if(paper>.5)color=mix(color,mix(vec3(.07,.16,.29),vec3(1.,.59,.085),selected),border);
  gl_FragColor=vec4(color,1.);
  #include <colorspace_fragment>
}`

function grid(data,paper){
  const count=paper?64:data.d*64
  const cube=new T.BoxGeometry()
  const geometry=new T.InstancedBufferGeometry()
  geometry.index=cube.index
  geometry.setAttribute('position',cube.attributes.position)
  geometry.setAttribute('normal',cube.attributes.normal)
  const place=new Float32Array(count*3),energy=new Float32Array(count)
  for(let i=0;i<count;i++){
    const c=Math.floor(i/64),s=i%64
    const [x,y]=boardXY(s)
    place.set([paper?s:c,y,x],i*3)
    energy[i]=data.at(s,c)
  }
  const shade=new T.InstancedBufferAttribute(energy,1)
  geometry.instanceCount=count
  geometry.setAttribute('place',new T.InstancedBufferAttribute(place,3))
  geometry.setAttribute('activation',shade)
  const uniforms={n:{value:data.d},peak:{value:data.maximum},chosen:{value:-1},paper:{value:+paper}}
  const mat=new T.ShaderMaterial({vertexShader:vertex,fragmentShader:fragment,uniforms})
  const mesh=new T.Mesh(geometry,mat)
  mesh.frustumCulled=false
  return {mesh,update(channel,square){
    if(paper){
      for(const s of squares)energy[s]=data.at(s,channel)
      shade.needsUpdate=true
    }
    uniforms.chosen.value=paper?square:channel
  }}
}

function outline(x,y,z,color){
  const cube=new T.BoxGeometry(x,y,z)
  const lines=new T.EdgesGeometry(cube)
  cube.dispose()
  return new T.LineSegments(lines,new T.LineBasicMaterial({color,transparent:true,opacity:.9}))
}

function proxy(shape){
  const box=new T.Mesh(new T.BoxGeometry(...shape),new T.MeshBasicMaterial())
  box.visible=false
  return box
}

export function channelStack(data){
  const scene=new T.Scene(),body=new T.Group(),page=new T.Group()
  const walls=grid(data,false),board=grid(data,true)
  const frame=outline(.22,8.12,8.12,0xffb346)
  const side=outline(.2,8.06,8.06,0xb8dbdf)
  const reading=outline(.25,1.015,1.015,0xffb955)
  const bodyProxy=proxy([9.8,8,8]),pageProxy=proxy([.22,8,8])
  body.add(walls.mesh,frame,bodyProxy)
  page.add(board.mesh,side,pageProxy,reading)
  const corners=new T.BufferGeometry()
  const points=new T.BufferAttribute(new Float32Array(24),3)
  corners.setAttribute('position',points)
  const leaders=new T.LineSegments(corners,new T.LineBasicMaterial({color:0xa3d7ee,transparent:true,opacity:.57}))
  leaders.frustumCulled=false
  scene.add(body,page,leaders)
  let channel=data.initial,square=data.focus
  const axes=[]
  const mark=(key,i,j)=>axes.push({key,point:()=>page.localToWorld(v(.13,i,j))})
  for(let i=0;i<8;i++){
    mark('abcdefgh'[i],-4.48,3.5-i)
    mark(String(i+1),i-3.5,4.5)
  }
  function stamp(){
    frame.position.x=9.8*((channel+.5)/data.d-.5)
    const [x,y]=boardXY(square)
    reading.position.set(0,y,-x)
    walls.update(channel,square)
    board.update(channel,square)
    let i=0
    for(const y of [-4,4])for(const z of [-4,4]){
      const p=body.localToWorld(v(frame.position.x,y,z)),q=page.localToWorld(v(0,y,z))
      points.setXYZ(i++,p.x,p.y,p.z)
      points.setXYZ(i++,q.x,q.y,q.z)
    }
    points.needsUpdate=true
  }
  function layout(vertical){
    body.position.set(vertical?0:-5.25,vertical?6:0,0)
    page.position.set(vertical?0:8.65,vertical?-6.1:0,0)
    page.rotation.y=vertical?-.31:-.45
    stamp()
  }
  layout(false)
  return {scene,axes,edge:14,matrices:[],spots:[v()],titles:[],inspection:true,layout,
    update(){},slice(c,s){
      channel=c;square=s;stamp()
    },
    pick(caster){
      const hit=caster.intersectObjects([bodyProxy,pageProxy],false)[0]
      if(!hit)return null
      const p=hit.object.worldToLocal(hit.point.clone())
      if(hit.object===pageProxy){
        const s=fit(Math.floor(4-p.z),0,7)+8*fit(Math.floor(p.y+4),0,7)
        return {square:s,channel,name:squareName(s)+' · '+data.format(data.at(s,channel)),step:0}
      }
      const c=fit(Math.floor((p.x/9.8+.5)*data.d),0,data.d-1)
      return {channel:c,name:data.title+' '+data.label(c),step:0}
    },
    dispose(){disposeTree(scene)}
  }
}
