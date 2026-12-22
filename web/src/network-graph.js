import * as T from 'three'
import {v,squares,fit,boardXY,matrix,filament,curve,bundle,disposeTree} from './tensor-mesh.js'

const ORANGE=0xffa234, TEAL=0x65e3d5, BLUE=0x6ab6ff
const light=(color,intensity,x,y,z)=>{const l=new T.DirectionalLight(color,intensity);l.position.set(x,y,z);return l}
export function composition(){
  const scene=new T.Scene()
  scene.add(new T.HemisphereLight(0xf9fbff,0xb2cbe2,1.6),light(0xffffff,2.25,-6,11,6),light(0xb5d7ff,1.6,4,3,-5))
  const flow=bundle(),matrices=[],paths=[],titles=[],spots=[],items=[],rays=[]
  function title(key,x,start,end,step,extra={}){
    titles.push({key,x,start,end,step,...extra})
  }
  function plane(step,options){
    const m=matrix(options)
    m.step=step
    m.label=options.label
    m.key=options.key
    matrices.push(m)
    scene.add(m.box)
    items.push({step,obj:m.box})
    rays.push(m.box)
    return m
  }
  function ink(line,step,color=ORANGE,radius=.043,end=step+1){
    const path=filament(line,color,radius)
    const bead=new T.Mesh(new T.SphereGeometry(.115,10,8),new T.MeshBasicMaterial({color:0xffefd1}))
    bead.visible=false
    paths.push({path,bead,line,step,end})
    scene.add(path,bead)
  }
  function thread(a,b,step,opts={}){
    const f=curve(a,b,opts.bend??.4,opts.offset??0)
    if(opts.highlight)ink(f,step,opts.color,opts.radius,opts.end)
    else flow.add(f,{phase:step,end:opts.end,weight:opts.weight,color:opts.color})
  }
  function bridge(a,b,step,focus,opts={}){
    for(const s of squares){
      const p=a.point(s,.11),q=b.point(s,-.11)
      thread(p,q,step,{weight:s%2?.33:.48,...opts,highlight:s===focus&&focus!=null,color:s===focus?ORANGE:opts.color||BLUE})
    }
  }
  function finish({board,edge=27}={}){
    const silk=flow.build()
    scene.add(silk.mesh)
    function update(time,{close=null,wire=1}={}){
      const step=Math.floor(time)
      const inspecting=close!=null
      silk.mesh.visible=!inspecting
      silk.update(time,wire)
      for(const item of items)item.obj.visible=!inspecting||item.step===close
      for(const {path,bead,line,step:start,end} of paths){
        const u=(time-start)/(end-start)
        path.visible=!inspecting
        bead.visible=!inspecting&&u>=0&&u<=1
        if(bead.visible)line.getPoint(u,bead.position)
      }
      for(const m of matrices){
        const selected=m.step===step
        if(m.box.visible)m.update({clock:((time-m.step+.42)*1.35),selected:+selected,
          level:inspecting?1.25:selected?1.45:time>m.step?.99:.86,detail:inspecting?1:0})
      }
    }
    function dispose(){disposeTree(scene)}
    return {scene,spots,titles,edge,matrices,update,dispose,board,
      pick(ray){
        const hits=ray.intersectObjects(rays.filter(o=>o.visible),false)
        const hit=hits[0]
        if(!hit)return null
        const {object,point,instanceId}=hit
        const m=matrices.find(m=>m.box===object)
        if(m)return {...m.cell(point),step:m.step,object:m,name:m.label}
        const square=object.userData.squares?.[instanceId]??(object.name==='Squares'?instanceId:null)
        return square!=null?{step:0,square,name:'Board'}:null
      }}
  }
  return {scene,spots,matrices,plane,flow,title,items,ink,thread,bridge,rays,finish}
}

function scoreRow(scene,values,{x,y,z,step,scale=.98,color=TEAL,items}){
  const group=new T.Group()
  const geo=new T.BoxGeometry(.15,.23,.13)
  const mesh=new T.InstancedMesh(geo,new T.MeshBasicMaterial(),values.length)
  const max=Math.max(.0001,...values.map(Math.abs))
  const m=new T.Matrix4()
  for(let i=0;i<values.length;i++){
    const h=values[i]/max
    mesh.setMatrixAt(i,m.makeScale(1,.42+Math.abs(h)*2.6,1).setPosition((i-values.length/2+.5)*.17,h*.29,0))
    mesh.setColorAt(i,new T.Color(h>0?color:0xf17546))
  }
  group.add(mesh)
  group.position.set(x,y,z)
  group.rotation.y=.42
  group.scale.setScalar(scale)
  scene.add(group)
  items.push({obj:group,step})
  group.updateMatrixWorld()
  return group
}

// The policy and value branches are deliberately a separate view. All
// attention maps show the two real queries of one selected legal move.
export function readout(t,option=0){
  const c=composition()
  const {scene,plane,items,spots,thread,title}=c
  const move=t.moves[option]||t.moves[0]
  const norm=plane(10,{x:-22.7,scale:1.12,rotation:1.04,role:'norm',
    volume:t.normalized.activations,values:t.normalized.rms,
    focus:move.from,label:'Final norm · RMS'})
  const join=v(20.5,0)
  const origin=norm.point(move.from,.12),dest=norm.point(move.to,.12)
  function junction(at,step,color=0xffeed2){
    const dot=new T.Mesh(new T.SphereGeometry(.158,12,10),new T.MeshBasicMaterial({color}))
    dot.position.copy(at)
    scene.add(dot)
    items.push({obj:dot,step})
  }
  // Direct score. Project the two endpoints independently.
  for(const [i,row] of [move.q,move.k].entries()){
    const strip=scoreRow(scene,row,{x:-2.8,y:5.38-i*1.11,z:0,step:11,items,scale:1.18})
    const color=i?TEAL:ORANGE
    thread(i?dest:origin,strip.localToWorld(v(-2.75,0,0)),10,{highlight:true,radius:.045,color})
    thread(strip.localToWorld(v(2.75,0,0)),join,11,{highlight:true,color,radius:.046,end:15})
  }
  // Query-specific reads. For legibility, draw only the strongest eight
  // incoming square weights. All 64 values stay on each plane.
  const first=[],second=[]
  for(let h=0;h<2;h++){
    const y=h===0?1.02:-3.02
    const make=(step,x,values,label)=>plane(step,{x,y,rotation:.64,scale:.385,depth:.27,
      values:values.slice(0,64),label:label+' · Query '+(h+1),role:h===0?'blue':'sea'})
    first.push(make(12,-12.8,move.first[h],'First read'))
    second.push(make(14,7,move.second[h],'Second read'))
  }
  const judge=scoreRow(scene,move.hidden,{x:14.46,y:-.77,z:0,step:14,items,scale:.95})
  for(let h=0;h<2;h++){
    const color=h===0?ORANGE:TEAL
    const strongest=row=>squares.slice().sort((i,j)=>row[j]-row[i])
    const keys=strongest(move.first[h])
    for(const [i,s] of keys.slice(0,8).entries()){
      thread(norm.point(s,.15),first[h].point(s,-.15),10,{highlight:i===0,
        radius:.04,weight:.6+Math.sqrt(move.first[h][s]),color,end:12})
    }
    const a=first[h].box.position.clone(),b=second[h].box.position.clone()
    thread(a,b,12,{highlight:true,color,radius:.04,end:14})
    const other=first[1-h].box.position.clone()
    thread(other,b,12,{highlight:true,color:h===1?ORANGE:TEAL,radius:.043,end:14})
    for(let i=0;i<4;i++){
      const spot=v(-2.9+(i-1.5)*.68,h===0?1.94:-3.93,0)
      const slot=new T.Mesh(new T.BoxGeometry(.38,.38,.38),new T.MeshBasicMaterial({color:0x68d7ca}))
      slot.rotation.y=.53
      slot.position.copy(spot)
      scene.add(slot)
      items.push({obj:slot,step:13})
      const query=t.slotReads[h][i]
      const key=query.indexOf(Math.max(...query))
      thread(norm.point(key,.12),spot,10,{color:TEAL,weight:.76,end:13})
      thread(spot,b.clone(),13,{color:TEAL,weight:.5+Math.sqrt(move.second[h][64+i])})
    }
    const next=strongest(move.second[h])
    for(const [i,s] of next.slice(0,6).entries()){
      thread(second[h].point(s,.16),judge.localToWorld(v(-2.75,0,0)),14,
        {color,highlight:i===0,radius:.04,weight:.6+Math.sqrt(move.second[h][s]),end:14.55})
    }
  }
  thread(judge.localToWorld(v(2.75,0,0)),join,14.58,{highlight:true,radius:.05,end:15})
  // Board value uses its own four channels at each square and two linear
  // projections. It terminates at a separate scalar.
  const channels=t.value.squares.map(row=>Math.hypot(...row)/2)
  const features=plane(10,{x:-6,y:-6.02,rotation:.98,scale:.22,depth:.33,
    values:channels,key:'value',role:'norm',label:'Value · RMS'})
  const hidden=scoreRow(scene,t.value.hidden,{x:6.17,y:-6,z:0,step:10,items,scale:.77,color:BLUE})
  const valueEnd=v(20.48,-6,0)
  thread(v(-22.7,-4.2,0),features.box.position.clone(),10,{highlight:true,color:BLUE,end:10.45,radius:.043})
  thread(features.box.position.clone(),hidden.localToWorld(v(-2.6,0,0)),10.45,{highlight:true,color:BLUE,end:10.78,radius:.043})
  thread(hidden.localToWorld(v(2.8,0,0)),valueEnd,10.78,{highlight:true,color:BLUE,end:11,radius:.043})
  junction(valueEnd,10,BLUE)
  junction(join,15)
  title('Norm',-22.6,-25.9,-19.65,10)
  title('First read',-12.8,-17.7,-8.8,12)
  title('Direct score',-2.8,-6.75,1.11,11)
  title('Second read',7,2.45,11.2,14)
  title('Correction',14.56,11.86,18.38,14)
  title('Policy',23.6,21.18,26.67,15)
  for(let i=0;i<10;i++)spots.push(v(-22,0))
  spots.push(v(-22.7,0),v(-2.8,4.7),v(-12.8,-1),v(-2.9,-1),v(7,-1),join)
  return {...c.finish({edge:27}),moves:t.moves,join,valueEnd,scoring:true}
}

function attentionData(detail,focus){
  const pixels=[],scale=[]
  for(const row of detail.attention){
    const peak=Math.max(...row)/127
    scale.push(peak)
    for(const f of row)pixels.push(Math.round(f/peak))
  }
  return {data:btoa(String.fromCharCode(...pixels)),scale}
}

// A visit to a shared block, expanded. Every projection uses the same real
// move, recurrence visit and selected head as the full graph.
export function transformer(detail,focus){
  const c=composition()
  const {spots,plane,bridge,title,thread,ink}=c
  const source=detail.attention[focus]
  const fields=[
    ['input',-25,0,1,'Input'],['norm1',-21.6,0,1,'RMSNorm'],
    ['q',-17.4,3.6,.38,'Query'],['k',-17.4,0,.38,'Key'],['v',-17.4,-3.6,.38,'Value'],
    ['bias',-13.3,3.37,.42,'Board bias'],['attention',-10.5,-.42,.74,'Attention'],
    ['read',-6.65,0,.80,'Head output'],['joined',-3.27,0,1,'Concatenation'],
    ['projected',.09,0,1,'Projection'],['residual',3.56,0,1,'Residual'],
    ['norm2',7.36,0,1,'RMSNorm'],['gated',12.42,0,1.08,'SwiGLU'],['down',18.24,0,1,'Projection'],['output',24.34,0,1,'Output']
  ]
  const steps=[0,1,2,2,2,3,3,4,5,6,7,8,9,10,11]
  const ms={}
  for(const [i,[key,x,y,scale,label]] of fields.entries()){
    const step=steps[i]
    const isAttention=key==='attention'
    ms[key]=plane(step,{x,y,scale,label,key,volume:isAttention?attentionData(detail,focus):detail[key],values:isAttention?source:null,
      role:key==='q'?'ember':key==='k'?'sun':key==='v'||key==='gated'?'sea':key==='attention'?'sea':key==='bias'?'ember':
        key==='residual'||key==='output'?'blue':key.includes('norm')?'norm':'default',
      focus:isAttention?source.indexOf(Math.max(...source)):focus,rotation:scale<.85?.92:scale>1?1.12:1.23,
      sea:isAttention||key==='gated'||step===7})
    if(!spots[step]||y===0||key==='attention')spots[step]=v(x,y,0)
  }
  for(const [left,right] of [['input','norm1'],['norm1','q'],['norm1','k'],['norm1','v'],['q','attention'],['k','attention'],
       ['bias','attention'],['v','read'],['attention','read'],['read','joined'],['joined','projected'],['projected','residual'],
       ['residual','norm2'],['norm2','gated'],['gated','down'],['down','output']]){
    const a=ms[left],b=ms[right]
    if(right==='attention'||right==='read'){
      const strongest=source.indexOf(Math.max(...source))
      for(const s of squares){
        const w=Math.sqrt(source[s])
        const from=left==='q'?focus:s,to=right==='read'?focus:s
        thread(a.point(from,.09),b.point(to,-.09),a.step,{
          highlight:s===strongest,weight:.17+.82*w,color:left==='q'?0xff8f53:left==='k'?0xffcb70:left==='v'?TEAL:BLUE,
          end:Math.max(a.step+.55,b.step),radius:.028
        })
      }
    }else bridge(a,b,a.step,focus,{end:Math.max(a.step+.45,b.step),weight:.42})
  }
  for(const [a,b,dy] of [[ms.input,ms.residual,-6.6],[ms.residual,ms.output,6.6]]){
    const p=a.point(focus,.1),q=b.point(focus,-.1)
    const path=new T.CurvePath()
    const t=v(p.x+2,dy,1),r=v(q.x-2,dy,1)
    path.add(curve(p,t));path.add(new T.LineCurve3(t,r));path.add(curve(r,q))
    ink(path,a.step,TEAL,.047,b.step)
  }
  for(const [name,i,x0,x1,x] of [
    ['Input',0,-26.5,-20.1,-23],['Q · K · V',2,-19.5,-15.4,-17.4],['Attention',3,-15,-8.2,-11.6],
    ['Heads',4,-8,-1.95,-4.97],['Residual',7,-1.6,5.1,1.7],
    ['SwiGLU',9,5.7,15.65,10.7],['Project',10,16.35,20.55,18.4],['Output',11,22.3,26.3,24.2]
  ])title(name,x,x0,x1,i)
  return {...c.finish({edge:28}),annotations:[
    ['Q',ms.q,0xff9863],['K',ms.k,0xffcf74],['V',ms.v,TEAL],['B',ms.bias,0xffb36e],
  ].map(([key,mesh,color])=>({key,point:mesh.box.position.clone().add(v(-1.45,.8,.04)),color:'#'+color.toString(16)}))}
}
