import * as T from 'three'

// Each tile corresponds to one square (a1 = 0). At normal scale its fill shows
// a scalar per token. Zooming in resolves the signed channels within the tile.
const dims={24:[6,4],32:[8,4],64:[8,8],96:[12,8],144:[12,12],480:[24,20],
  192:[16,12],304:[19,16],1024:[32,32]}
export const v=(x=0,y=0,z=0)=>new T.Vector3(x,y,z)
export const squares=Array.from({length:64},(_,s)=>s)
export const squareName=s=>'abcdefgh'[s%8]+(1+Math.floor(s/8))
export const boardXY=s=>[s%8-3.5,Math.floor(s/8)-3.5]
export const fit=(x,a=0,b=1)=>Math.max(a,Math.min(b,x))
export const lerp=(a,b,t)=>a+(b-a)*t

export function decode(volume){
  if(!volume)return null
  const bytes=Int8Array.from(atob(volume.data),c=>c.charCodeAt(0))
  if(bytes.length%64||volume.scale.length!==64)throw Error('Missing channels')
  const d=bytes.length/64
  return {bytes,d,scale:volume.scale,at:(s,c)=>bytes[s*d+c]*volume.scale[s]}
}

function texture(pixels,w,h){
  const map=new T.DataTexture(pixels,w,h,T.RGBAFormat,T.UnsignedByteType)
  map.minFilter=T.NearestFilter
  map.magFilter=T.NearestFilter
  map.needsUpdate=true
  return map
}

function maps(volume,values){
  const tensor=decode(volume)
  const d=tensor?.d||1
  const [nx,ny]=dims[d]||[d,1]
  const detail=new Uint8Array(64*d*4)
  const summaries=new Uint8Array(64*4)
  const signal=values||squares.map(i=>{
    let energy=0
    for(let c=0;c<d;c++)energy+=tensor.at(i,c)**2
    return Math.sqrt(energy/d)
  })
  // Relative contrast within each matrix. Preserve absolute values for inspection.
  let lo=Math.min(...signal),hi=Math.max(...signal)
  const span=Math.max(1e-12,hi-lo)
  for(const s of squares){
    summaries[4*s]=Math.round(255*Math.sqrt((signal[s]-lo)/span))
    summaries[4*s+3]=255
    for(let c=0;c<d;c++){
      const u=(s%8)*nx+c%nx
      const r=Math.floor(s/8)*ny+ny-Math.floor(c/nx)-1
      const index=4*(u+r*8*nx)
      detail[index]=128+(tensor?.bytes[s*d+c]||0)
      detail[index+3]=255
    }
  }
  return {tensor,signal,summary:texture(summaries,8,8),detail:texture(detail,8*nx,8*ny),nx,ny}
}

const vertex=`
varying vec2 uvBoard;
varying vec3 side;
void main(){
  uvBoard=position.xy/8.+.5;
  side=normal;
  gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
}`

const fragment=`
uniform sampler2D uSummary,uDetail;
uniform vec2 uGrid;
uniform vec3 uTone;
uniform float uFocus,uClock,uSelected,uLevel,uDetailZoom,uGreen;
varying vec2 uvBoard;
varying vec3 side;
void main(){
  vec2 xy=clamp(uvBoard,vec2(.000001),vec2(.999999))*8.;
  vec2 tile=floor(xy);
  float s=tile.x+tile.y*8.;
  vec2 cell=fract(xy);
  vec2 d=min(cell,1.-cell);
  float intensity=texture2D(uSummary,(tile+.5)/8.).r;
  float border=1.-smoothstep(.014,.052,min(d.x,d.y));
  float selectedToken=1.-step(.15,abs(s-uFocus));
  vec3 base=mix(vec3(.002,.019,.059),uTone*.77,pow(intensity,2.25));
  vec3 tint=mix(vec3(.076,.34,.60),.95*uTone+.16,intensity);
  base=mix(base,vec3(.018,.57,.62),uGreen*.11*intensity);
  float face=abs(side.z);
  vec3 ink=mix(base,tint,.015+.085*uSelected);
  float signedValue=(texture2D(uDetail,xy/8.).r*255.-128.)/127.;
  vec2 loc=fract(cell*uGrid);
  vec2 sep=min(loc,1.-loc);
  float heat=pow(abs(signedValue),.66);
  vec3 signedColor=mix(vec3(.003,.021,.066),
      signedValue>=0.?vec3(.08,.92,.79):vec3(1.,.265,.078),heat);
  signedColor*=.64+.36*smoothstep(.02,.1,min(sep.x,sep.y));
  ink=mix(ink,ink*(.73+.68*heat),.62);
  ink=mix(ink,signedColor,uDetailZoom);
  ink=mix(ink,vec3(1.,.31,.022),selectedToken*(1.-uDetailZoom));
  ink=mix(ink,mix(tint,vec3(1.,.80,.18),selectedToken),border*(.62+uSelected*.34));
  float sweep=1.-smoothstep(.03,.21,abs((xy.x+xy.y)/16.-uClock));
  ink+=vec3(.035,.135,.147)*sweep*(1.-uDetailZoom);
  ink*=face+(1.-face)*(.26+.58*max(side.y,0.));
  gl_FragColor=vec4(ink*uLevel,1.);
  #include <colorspace_fragment>
}`

const tones={embed:0x91cfea,blue:0x3396e5,sea:0x2ccbbf,norm:0xadc5e6,ember:0xe36d38,sun:0xe7b04f,default:0x409bd6}
export function matrix({role='default',volume,values,x,y=0,z=0,scale=1,rotation=1.29,depth=.19,sea=false,focus=-1}){
  const {summary,detail,tensor,signal,nx,ny}=maps(volume,values)
  const mat=new T.ShaderMaterial({vertexShader:vertex,fragmentShader:fragment,uniforms:{
    uSummary:{value:summary},uDetail:{value:detail},uGrid:{value:new T.Vector2(nx,ny)},
    uTone:{value:new T.Color(tones[role])},uFocus:{value:focus},uClock:{value:-1},uSelected:{value:0},uLevel:{value:.88},
    uDetailZoom:{value:0},uGreen:{value:sea?1:0}
  }})
  const geo=new T.BoxGeometry(8,8,depth)
  const box=new T.Mesh(geo,mat)
  box.rotation.y=rotation
  box.position.set(x,y,z)
  box.scale.setScalar(scale)
  const rim=new T.LineSegments(new T.EdgesGeometry(geo),new T.LineBasicMaterial({color:0x82c9ec,transparent:true,opacity:.84}))
  box.add(rim)
  box.updateMatrixWorld()
  const point=(s,front=0)=>box.localToWorld(v(...boardXY(s),front))
  function cell(hit){
    const p=box.worldToLocal(hit.clone())
    const u=fit(p.x+4,0,7.999999),r=fit(p.y+4,0,7.999999)
    const square=Math.floor(u)+8*Math.floor(r)
    const c=Math.floor((u%1)*nx)+nx*(ny-Math.floor((r%1)*ny)-1)
    return {square,channel:c,value:tensor?.at(square,c),summary:signal[square]}
  }
  return {box,point,cell,signal,tensor,update({clock=-1,selected=0,level=1,detail=0,mark=focus}){
    const u=mat.uniforms
    u.uFocus.value=mark
    u.uSelected.value=selected
    u.uClock.value=clock
    u.uLevel.value=level
    u.uDetailZoom.value=tensor?detail:0
    rim.material.color.set(selected>.3?0xffbd4c:0x78c4de)
    rim.material.opacity=fit(.78*level,.08,1)
  }}
}

export function curve(a,b,bend=.42,offset=0){
  const m=(b.x-a.x)*bend
  return new T.CubicBezierCurve3(a,a.clone().add(v(m,offset)),b.clone().add(v(-m,offset)),b)
}

// Shared line buffer. Tens of thousands of linked segments take one draw call.
export function bundle(){
  const ends=[],strands=[],tones=[]
  function add(path,{phase=0,end=phase+1,weight=.38,color=0x4dcee9,steps=18,pulse=false}={}){
    const c=new T.Color(color)
    const line=path.getPoints(steps)
    for(let i=0;i<steps;i++){
      for(const j of [i,i+1]){
        const p=line[j]
        ends.push(p.x,p.y,p.z)
        strands.push(lerp(phase,end,j/steps),pulse?-weight:weight)
        tones.push(c.r,c.g,c.b)
      }
    }
  }
  function build(){
    const geo=new T.BufferGeometry()
    geo.setAttribute('position',new T.Float32BufferAttribute(ends,3))
    geo.setAttribute('signal',new T.Float32BufferAttribute(strands,2))
    geo.setAttribute('tint',new T.Float32BufferAttribute(tones,3))
    const mat=new T.ShaderMaterial({
      uniforms:{time:{value:0},opacity:{value:1}},
      transparent:true,depthWrite:false,
      vertexShader:`attribute vec2 signal;attribute vec3 tint;varying vec2 p;varying vec3 c;
        void main(){p=signal;c=tint;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
      fragmentShader:`uniform float time,opacity;varying vec2 p;varying vec3 c;
        void main(){
          float flash=1.-smoothstep(0.,.39,abs(time-p.x));
          float strength=p.y>=0.?p.y*(.42+flash*.75):-p.y*flash;
          gl_FragColor=vec4(mix(c,vec3(.47,1.,.90),flash*.54),opacity*strength);
          #include <colorspace_fragment>
        }`
    })
    const mesh=new T.LineSegments(geo,mat)
    return {mesh,update(time,opacity=1){mat.uniforms.time.value=time;mat.uniforms.opacity.value=opacity}}
  }
  return {add,build}
}

export function filament(path,color=0xffa339,radius=.035){
  return new T.Mesh(new T.TubeGeometry(path,36,radius,6,false),new T.MeshBasicMaterial({color}))
}

export function disposeTree(root){
  const seen=new Set()
  function free(x){
    if(!x||seen.has(x))return
    seen.add(x)
    if(x.uniforms)Object.values(x.uniforms).forEach(u=>{if(u.value?.isTexture)free(u.value)})
    if(x.map?.isTexture)free(x.map)
    x.dispose?.()
  }
  root.traverse(o=>{
    free(o.geometry)
    if(Array.isArray(o.material))o.material.forEach(free)
    else free(o.material)
    if(o.isInstancedMesh)free(o)
  })
  root.clear()
}
