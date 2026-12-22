import * as T from 'three'
import {chessboard} from './sculpt.js'
import {composition} from './network-graph.js'
import {v,fit,curve,filament} from './tensor-mesh.js'

const BONE=0xffebc2,GOLD=0xffae38,AQUA=0x52ded0
const pitch=.58
const radians=Math.PI/180

// One circle in the horizontal plane, with the four visits on the far arc.
// During pass two only the measured outputs change. All four physical block
// locations and all four sets of learned weights stay where they were.
export function loop(t,option,portrait=false){
  const {scene,plane,rays,items,spots,finish}=composition()
  const move=t.moves[option],source=move.from
  const at=(x,y,depth=0)=>v(x,depth,-y/Math.sin(pitch))
  const track=angle=>{
    const a=angle*radians
    return portrait?at(8.4*Math.cos(a),-7.85*Math.sin(a)):
      at(10.9*Math.sin(a),5.56*Math.cos(a)-.5)
  }
  const p=[-90,-31,31,90].map(track)
  const begin=portrait?at(0,15.9):at(-21.65,-.5)
  const exit=portrait?at(0,-12.22):at(16.3,-.5)
  const entry=portrait?at(0,11):at(-14.77,-.5)
  const board=chessboard(t.fen,source)
  board.position.copy(begin)
  board.rotation.set(.28,.115,.01,'XYZ')
  board.scale.setScalar(portrait?.82:1.06)
  board.updateMatrixWorld()
  board.traverse(obj=>{if(obj.name==='Squares'||obj.userData.squares)rays.push(obj)})
  scene.add(board);items.push({step:0,obj:board})
  const start=board.localToWorld(v(source%8-3.5,.18,3.5-Math.floor(source/8)))
  const layers=[[],[]],marks=[]
  for(let i=0;i<4;i++){
    const pos=p[i]
    const tilt=portrait?(.51+.08*Math.abs(1.5-i)):(i===0||i===3?.80:.71)
    for(const j of [0,1]){
      const k=i+4*j
      const state=t.blocks[k]
      const m=plane(k+2,{...pos,rotation:tilt,focus:source,
        scale:portrait?.566:.617,depth:.54,role:j?'sea':'blue',
        volume:state.activations,values:state.change,label:'Pass '+(j+1)+' · Block '+(i+1)})
      layers[j].push(m)
    }
    const offset=portrait?[[-5.85,.9],[.2,4.62],[.2,-4.7],[-5.85,-.9]][i]:[0,i===0||i===3?3.98:3.94]
    marks.push({text:'Block '+(i+1),action:'block',index:i,anchor:pos.clone().add(at(...offset))})
  }
  const base=new T.MeshBasicMaterial({color:0x30546e})
  const active=new T.MeshBasicMaterial({color:GOLD})
  const vtx=new T.MeshBasicMaterial({color:0x5a8ba4})
  const tip=new T.MeshBasicMaterial({color:0xffbd56})
  const arrows=[]
  function rail(path,first,second,arrowAt,bold=true){
    const tube=new T.TubeGeometry(path,100,bold?.055:.04,6,false)
    const full=new T.Mesh(tube,base)
    const partial=new T.Mesh(new T.TubeGeometry(path,100,bold?.082:.058,6,false),active)
    partial.scale.copy(full.scale)
    partial.renderOrder=2
    scene.add(full,partial)
    const cone=arrowAt!=null?new T.Mesh(new T.ConeGeometry(.19,.52,14),vtx):null
    if(cone){
      cone.position.copy(path.getPointAt(arrowAt))
      cone.quaternion.setFromUnitVectors(v(0,1,0),path.getTangentAt(arrowAt))
      scene.add(cone)
    }
    arrows.push({path,partial,cone,first,second})
  }
  function arc(a,b){
    return new T.CatmullRomCurve3(Array.from({length:41},(_,i)=>track(a+(b-a)*i/40)))
  }
  function line(a,b){return new T.LineCurve3(a,b)}
  const bead=new T.Mesh(new T.SphereGeometry(.157,18,14),new T.MeshBasicMaterial({color:BONE}))
  const halo=new T.Mesh(new T.SphereGeometry(.37,18,14),new T.MeshBasicMaterial({
    transparent:true,opacity:.28,color:GOLD,depthWrite:false}))
  scene.add(bead,halo)
  rail(line(start,entry),[0,1],null,null,false)
  rail(line(entry,p[0]),[1,2],null,.41,false)
  rail(arc(-90,-31),[2,3],[6,7],.51)
  rail(arc(-31,31),[3,4],[7,8],.5)
  rail(arc(31,90),[4,5],[8,9],.49)
  rail(arc(90,270),[5,6],null,.5)
  rail(line(p[3],exit),null,[9,11],.55,false)
  function junction(pt,n){
    const m=new T.Mesh(new T.SphereGeometry(.139,14,12),new T.MeshBasicMaterial({color:n}))
    m.position.copy(pt)
    scene.add(m)
    return m
  }
  const embed=junction(entry,0x82c8f0)
  const out=junction(exit,AQUA)
  // The small marks at the branch indicate the three visible candidates.
  if(!portrait){
    for(let k=0;k<Math.min(t.moves.length,3);k++){
      const stop=at(18.2,1.84-2.34*k)
      scene.add(filament(curve(exit,stop,.54),k===option?GOLD:0x345674,k===option?.048:.032))
    }
  }
  const center=portrait?at(-.34,.05):at(0,-.64)
  marks.push({text:'Pass',action:'pass',anchor:center})
  marks.push({text:t.turn==='w'?'White to move':'Black to move',action:'board',
    anchor:portrait?at(-7.8,16):at(-21.55,4.49)})
  if(!portrait)marks.push({text:'Move scores',action:'readout',anchor:at(22.22,4.49)})
  else marks.push({text:'Move scores',action:'readout',anchor:at(5.5,-12.12)})
  for(const pos of [begin,entry,...p,...p,exit,exit,exit,exit,exit,exit])spots.push(pos)
  const core=finish({board,edge:27})
  let round=0
  const ease=x=>x*x*(3-2*x)
  function update(t){
    const step=Math.floor(t)
    round=step>=6?1:0
    const current=step>=2&&step<10?(step-2)%4:-1
    const chosen=round?AQUA:GOLD
    bead.visible=halo.visible=false
    embed.material.color.set(step===1?GOLD:0x78b5e0)
    out.material.color.set(t>=10?GOLD:AQUA)
    active.color.set(chosen)
    tip.color.set(chosen)
    halo.material.color.set(chosen)
    for(const {path,partial,cone,first,second} of arrows){
      const span=round?second:first
      const u=span?fit((t-span[0])/(span[1]-span[0])):0
      const progress=u*.75+ease(u)*.25
      partial.visible=progress>0
      if(progress)partial.geometry.setDrawRange(0,Math.floor(progress*100)*6*6)
      if(cone)cone.material=progress>.5?tip:vtx
      if(span&&t>=span[0]&&t<span[1]){
        bead.visible=halo.visible=true
        path.getPointAt(progress,bead.position)
        halo.position.copy(bead.position)
      }
    }
    for(const j of [0,1])for(let i=0;i<4;i++){
      const m=layers[j][i]
      m.box.visible=j===round
      if(j===round)m.update({clock:(t-2-4*j-i+.35)*1.44,selected:+(i===current),
        level:i===current?1.65:1,detail:0})
    }
  }
  return {...core,loop:true,pitch,portrait,marks,moves:t.moves,
    join:portrait?at(0,-15.54):at(18.5,-.5),update,
    pick(caster){
      const hit=core.pick(caster)
      if(hit?.step>=2)hit.block=hit.step-2
      return hit
    },
    dispose(){base.dispose();active.dispose();tip.dispose();vtx.dispose();core.dispose()}
  }
}
