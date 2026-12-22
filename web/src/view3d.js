import * as T from 'three'
import {v,fit,lerp,squareName} from './tensor-mesh.js'

// Only two views can coexist, the game replay and the larger inspector.
// Reuse their drawing surfaces across React remounts. WebKit counts recently
// detached canvases toward its context limit until garbage collection.
const idle=[]
function attach(host){
  let renderer
  while(idle.length&&!renderer){
    const next=idle.pop()
    if(!next.getContext().isContextLost())renderer=next
    else next.dispose()
  }
  if(!renderer){
    const canvas=document.createElement('canvas')
    const context=canvas.getContext('webgl2',{antialias:true,alpha:true,powerPreference:'low-power'})
    if(!context)throw Error('WebGL 2 is unavailable')
    renderer=new T.WebGLRenderer({canvas,context,antialias:true,alpha:true})
    renderer.setClearColor(0x02122b,0)
  }
  const slot=host.querySelector('[data-canvas]')
  const canvas=renderer.domElement
  canvas.tabIndex=0
  canvas.setAttribute('aria-label',slot.dataset.canvas)
  canvas.style.cursor='grab'
  slot.append(canvas)
  if(slot.dataset.refocus){
    delete slot.dataset.refocus
    canvas.focus({preventScroll:true})
  }
  return renderer
}
function release(renderer){
  const canvas=renderer.domElement
  if(canvas===document.activeElement&&canvas.parentElement)canvas.parentElement.dataset.refocus='yes'
  canvas.remove()
  if(renderer.getContext().isContextLost()){
    renderer.dispose()
    return
  }
  renderer.renderLists.dispose()
  renderer.resetState()
  renderer.setSize(1,1,false)
  if(idle.length<2)idle.push(renderer)
  else{renderer.dispose();renderer.forceContextLoss()}
}

// Orthographic projection keeps every visit comparable. Orbit, pan and zoom
// share one camera, including when the page is in the browser's fullscreen view.
export function view3d(host,graph,callbacks){
  const renderer=attach(host)
  const canvas=renderer.domElement
  const camera=new T.OrthographicCamera(-27,27,9,-9,.5,220)
  const caster=new T.Raycaster()
  const tip=host.querySelector('.nx-tip')
  const titles=host.querySelector('.nx-annotations')
  const ranking=host.querySelector('.nx-ranking')
  const value=host.querySelector('.nx-value')
  const symbols=(graph.annotations||[]).map(mark=>{
    const symbol=document.createElement('span')
    symbol.className='nx-symbol'
    symbol.textContent=mark.key
    symbol.style.color=mark.color
    titles.appendChild(symbol)
    return [symbol,mark]
  })
  const textNodes=[]
  const section=!!graph.inspection
  const axisNodes=(graph.axes||[]).map(mark=>{
    const axis=document.createElement('span')
    axis.className='nx-axis'
    axis.textContent=mark.key
    titles.appendChild(axis)
    return [axis,mark]
  })
  const loopNodes=(graph.marks||[]).map(mark=>{
    const node=document.createElement('button')
    node.type='button'
    node.className='nx-station nx-'+(mark.action==='readout'?'scores':mark.action)
    node.textContent=mark.text
    node.onclick=()=>{
      if(mark.action==='pass')callbacks.pick(time>=6?2:6,false)
      else if(mark.action==='block')callbacks.inspect(mark.index+(time>=6?4:0))
      else if(mark.action==='readout')callbacks.outputs()
      else callbacks.pick(0,false)
    }
    titles.append(node)
    return [node,mark]
  })
  const labelHeight=graph.moves?6.3:7.1
  for(const label of graph.titles){
    const el=document.createElement('button')
    el.type='button'
    el.textContent=label.key
    el.className=label.letter?'nx-letter':'nx-heading'
    el.setAttribute('aria-label','Show '+(label.letter?'block '+label.key+' of pass '+(label.step<6?'1':'2'):label.key))
    el.onclick=()=>callbacks.pick(label.step,false)
    titles.appendChild(el)
    textNodes.push([el,label])
  }
  let width=0,height=0,landscape=true,time=0,mode='overview',closed=false
  let scheduled,targetPose,pose,dragging=false,layer=null
  const pointers=new Map()
  let span=0
  const lowMotion=matchMedia('(prefers-reduced-motion: reduce)').matches
  const project=point=>{
    const r=point.clone().project(camera)
    return {x:(.5+.5*r.x)*width,y:(.5-.5*r.y)*height}
  }
  function layout(){
    if(section){
      titles.hidden=false
      for(const [axis,mark] of axisNodes){
        const {x,y}=project(mark.point())
        axis.hidden=x<5||x>width-6||y<6||y>height-6||pose.zoom<.84||Math.abs(pose.yaw-.72)>1||Math.abs(pose.pitch)>.94
        if(!axis.hidden){axis.style.left=x+'px';axis.style.top=y+'px'}
      }
      return
    }
    if(graph.loop){
      const visible=(mode==='overview'||mode==='free')&&pose.zoom<1.12&&Math.abs(pose.yaw)<.145&&Math.abs(pose.pitch-graph.pitch)<.139
      ranking.hidden=titles.hidden=!visible
      if(value)value.hidden=!visible
      if(!visible)return
      const {x,y}=project(graph.join)
      const mobile=graph.portrait
      for(const [el,mark] of loopNodes){
        const p=project(mark.anchor)
        el.style.left=p.x+'px'
        el.style.top=p.y+'px'
        const k=mark.action
        const pass=time<6?1:2
        if(k==='pass'){
          const word='Pass '+pass
          if(el.textContent!==word)el.textContent=word
          el.dataset.pass=pass
          el.setAttribute('aria-label','Show pass '+(3-pass))
        }
        if(k==='block')el.setAttribute('aria-label','Open '+mark.text.toLowerCase()+' of pass '+pass)
        el.dataset.active=k==='block'?(time>=2&&time<10&&(Math.floor(time)-2)%4===mark.index?'true':'false'):
          (k==='board'&&time<2||k==='readout'&&time>=10)?'true':'false'
      }
      ranking.style.left=mobile?'50%':(x+5)+'px'
      ranking.style.top=y+'px'
      ranking.style.width=mobile?'94%':Math.min(width-x-8,width*.14)+'px'
      if(value){
        value.style.width=mobile?'auto':ranking.style.width
        value.style.left=mobile?'50%':ranking.style.left
        value.style.top=mobile?Math.min(height-23,y+33)+'px':(y+width*.083)+'px'
      }
      return
    }
    const close=mode==='isolate'
    const free=mode==='free'
    const aligned=mode==='overview'&&pose.zoom<1.13&&!close&&Math.abs(pose.yaw)<.23
    titles.hidden=!aligned
    if(ranking)ranking.hidden=!aligned
    if(value)value.hidden=!aligned
    if(!aligned)return
    for(const [symbol,mark] of symbols){
      const {x,y}=project(mark.point)
      symbol.hidden=width<920
      symbol.style.left=x+'px'
      symbol.style.top=y+'px'
    }
    const s=Math.floor(time)
    for(const [element,label] of textNodes){
      const small=landscape&&width<960&&label.minor&&!label.letter
      const {x,y}=project(v(label.x,label.letter?5.6:labelHeight))
      element.hidden=small||(landscape?(x<12||x>width-12):(y<12||y>height-12))
      if(element.hidden)continue
      if(landscape){
        element.style.left=x+'px'
        element.style.top=(label.letter?y+6:Math.max(16,Math.min(height*.125,y-15)))+'px'
        if(!label.letter)element.style.setProperty('--line',Math.max(0,project(v(label.end)).x-project(v(label.start)).x)+'px')
      }else{
        const d=Math.min(width*.2,Math.max(53,height*.114))
        element.style.left=(width/2+(label.letter?d+11:-d))+'px'
        element.style.top=(label.step===15?project(graph.join).y-9:y)+'px'
        if(!label.letter)element.style.setProperty('--line',Math.max(12,project(v(label.end)).y-project(v(label.start)).y-(label.step===15?13:0))+'px')
      }
      const active=s===label.step||(!label.letter&&graph.spots[s]?.x>=label.start&&graph.spots[s]?.x<=label.end)
      element.dataset.active=active&&!free?'true':'false'
    }
    if(value&&!value.hidden&&graph.valueEnd){
      const {x,y}=project(graph.valueEnd)
      value.style.left=landscape?(x+8)+'px':(width*.5+22)+'px'
      value.style.top=landscape?y+'px':(y-6)+'px'
      value.style.width=landscape?(width-x-10)+'px':'auto'
    }
    if(ranking&&!ranking.hidden){
      const {x,y}=project(graph.join)
      ranking.style.left=landscape?(x+8)+'px':'0'
      ranking.style.top=landscape?y+'px':(y+10)+'px'
      ranking.style.width=landscape?(width-x-10)+'px':'100%'
    }
  }
  const defaultPose=()=>graph.loop?{x:0,y:0,z:0,zoom:1,yaw:0,pitch:graph.pitch,roll:0}:section?{x:0,y:0,z:0,zoom:1,yaw:.71,pitch:.31,roll:0}:({x:0,y:0,z:0,zoom:1,yaw:0,pitch:.295,roll:landscape?0:Math.PI/2})
  function focusPose(step,tight=false){
    const item=graph.spots[step]
    if(!item)return defaultPose()
    if(graph.loop)return {...defaultPose(),x:item.x,z:item.z,zoom:landscape?1.86:1.62}
    const close=graph.matrices.some(m=>m.step===step)
    return {x:item.x,y:tight&&close?0:item.y,z:0,zoom:tight?1.5:landscape?1.38:1.48,
      pitch:step===0&&graph.board?.29:.22,yaw:tight&&close?.95:.08,roll:!landscape&&step===0&&graph.board?Math.PI/2:0}
  }
  function guided(t){
    const d=defaultPose()
    if(lowMotion||!landscape)return d
    if(graph.loop){
      const n=graph.spots.length,i=Math.floor(t)
      const a=graph.spots[i],b=graph.spots[Math.min(i+1,n-1)]
      const u=t-i,f=u*u*(3-2*u)
      const weight=fit((t-.65)/1.3)*fit((n-.15-t)/1.9)
      return {...d,x:lerp(a.x,b.x,f)*weight*.49,z:(lerp(a.z,b.z,f)*.5+(i===5?5*Math.sin(f*Math.PI):0))*weight,zoom:1+.53*weight,yaw:Math.sin(t*.68)*.08*weight}
    }
    const n=graph.spots.length
    const last=n-1
    const weight=Math.min(fit((t-.64)/1.2),fit((n-.04-t)/1.45))
    const u=weight*weight*(3-2*weight)
    const i=Math.min(last,Math.floor(t))
    const p=graph.spots[i],q=graph.spots[Math.min(last,i+1)]
    const x=lerp(p.x,q.x,t-i)
    const travel=graph.moves?.53:.55
    return {...d,zoom:1+travel*u,x:fit(x,-15,15)*u,yaw:(.031+.07*Math.sin(t*.49))*u,pitch:.295+.075*Math.sin(t*.58)*u}
  }
  function render(){
    if(closed||!width||!height)return
    const ratio=width/height
    let viewH=landscape?Math.max(graph.moves?16.2:18,graph.edge*2/ratio):graph.edge*2
    if(graph.loop){
      viewH=graph.portrait?Math.max(40.4,24.8/ratio):Math.max(20.6,54/ratio)
    }else if(section){
      viewH=landscape?Math.max(15.7,26.5/ratio):Math.max(25,15/ratio)
    }else if(layer!=null){
      viewH=Math.max(15,16/ratio)
    }else if(!landscape&&mode==='detail'){
      viewH=Math.max(18,19/ratio)
    }
    viewH/=pose.zoom
    camera.left=-viewH*ratio/2
    camera.right=-camera.left
    camera.top=viewH/2
    camera.bottom=-camera.top
    camera.updateProjectionMatrix()
    const {x,y,z,yaw,pitch,roll}=pose
    const center=v(x,y,z)
    camera.position.set(Math.sin(yaw)*Math.cos(pitch),Math.sin(pitch),Math.cos(yaw)*Math.cos(pitch)).multiplyScalar(90).add(center)
    camera.up.set(0,1,0)
    camera.lookAt(center)
    camera.rotateZ(roll)
    camera.updateMatrixWorld()
    graph.update(time,{close:layer})
    layout()
    renderer.render(graph.scene,camera)
    callbacks.view(mode)
  }
  function invalidate(){
    if(scheduled||closed)return
    scheduled=requestAnimationFrame(()=>{
      scheduled=0
      const changed=Object.keys(pose)
      let again=false
      for(const k of changed){
        if(!lowMotion&&!dragging&&Math.abs(targetPose[k]-pose[k])>.001){
          pose[k]=lerp(pose[k],targetPose[k],.18)
          again=true
        }else pose[k]=targetPose[k]
      }
      render()
      if(again)invalidate()
    })
  }
  function update(t,follow){
    time=fit(t,0,graph.spots.length-.00001)
    if(mode==='overview')targetPose=follow&&!section?guided(time):defaultPose()
    invalidate()
  }
  function command(cmd,arg){
    tip.hidden=true
    if(cmd==='fit'){
      mode='overview';layer=null
      targetPose=defaultPose()
    }else if(cmd==='focus'||cmd==='isolate'){
      const focus=arg??Math.floor(time)
      const canClose=graph.matrices.some(m=>m.step===focus)
      layer=cmd==='isolate'&&canClose?focus:null
      mode=layer==null?'detail':'isolate'
      targetPose=focusPose(focus,layer!=null)
      if(layer!=null&&focus===11&&!graph.moves)targetPose.yaw=1
    }else if(cmd==='slice'){
      graph.slice?.(arg[0],arg[1])
    }else if(cmd==='zoom'){
      if(mode==='overview')mode='free'
      targetPose.zoom=fit(targetPose.zoom*arg,.78,11)
    }else if(cmd==='rotate'){
      if(mode==='overview')mode='free'
      targetPose.yaw+=arg
    }
    invalidate()
  }
  function resize(){
    const r=host.getBoundingClientRect()
    if(r.width<2||r.height<2||closed)return
    const old=landscape
    width=Math.round(r.width);height=Math.round(r.height)
    landscape=width>=640
    renderer.setPixelRatio(Math.min(2,window.devicePixelRatio||1))
    renderer.setSize(width,height,false)
    if(old!==landscape||!pose){
      pose=defaultPose()
      targetPose={...pose}
      mode='overview';layer=null
    }
    callbacks.orient?.(!landscape)
    graph.layout?.(!landscape)
    host.dataset.portrait=landscape?'no':'yes'
    render()
  }
  let resizeId=0
  const observer=new ResizeObserver(()=>{
    cancelAnimationFrame(resizeId)
    resizeId=requestAnimationFrame(resize)
  })
  observer.observe(host)
  resize()
  const adjust=(x,y,pan)=>{
    if(mode==='overview')mode='free'
    if(pan){
      const factor=(camera.top-camera.bottom)/height
      const d=v(-x*factor,y*factor,0).applyQuaternion(camera.quaternion)
      targetPose.x=fit(targetPose.x+d.x,-graph.edge,graph.edge)
      targetPose.y=fit(targetPose.y+d.y,-10,10)
      targetPose.z=fit(targetPose.z+d.z,-8,8)
    }else{
      targetPose.yaw-=(landscape?x:y)*.007
      targetPose.pitch=fit(targetPose.pitch+(landscape?y:-x)*.006,-1.35,1.35)
    }
    invalidate()
  }
  const hitTest=e=>{
    const r=canvas.getBoundingClientRect()
    const x=e.clientX-r.left,y=e.clientY-r.top
    caster.setFromCamera({x:2*x/r.width-1,y:1-2*y/r.height},camera)
    const hit=graph.pick(caster)
    return {x,y,hit}
  }
  function down(e){
    if(e.button!==0&&e.button!==1)return
    tip.hidden=true
    canvas.setPointerCapture(e.pointerId)
    const data={x:e.clientX,y:e.clientY,moved:false}
    pointers.set(e.pointerId,data)
    if(pointers.size===2){
      const [a,b]=[...pointers.values()]
      a.moved=b.moved=true
      span=Math.hypot(a.x-b.x,a.y-b.y)
    }
  }
  function move(e){
    if(!pointers.has(e.pointerId)){
      if(e.pointerType!=='mouse')return
      const {hit,x,y}=hitTest(e)
      canvas.style.cursor=hit?'pointer':'grab'
      if(!hit||!section&&hit.square==null){tip.hidden=true;return}
      const text=layer!=null&&Number.isFinite(hit.value)?
        ' · channel '+(hit.channel+1)+' ≈ '+Number(hit.value.toPrecision(4)):''
      const extra=Number.isFinite(hit.summary)&&layer==null?' · '+Number(hit.summary.toPrecision(3)):''
      tip.textContent=section?hit.name:hit.name+' · '+squareName(hit.square)+text+extra
      tip.hidden=false
      tip.style.left=fit(x+12,6,width-tip.offsetWidth-5)+'px'
      tip.style.top=fit(y-38,4,height-47)+'px'
      return
    }
    const p=pointers.get(e.pointerId)
    const dx=e.clientX-p.x,dy=e.clientY-p.y
    if(Math.hypot(dx,dy)<3&&!p.moved)return
    if(!dragging)callbacks.pause()
    dragging=p.moved=true
    canvas.style.cursor='grabbing'
    p.x=e.clientX;p.y=e.clientY
    if(pointers.size>1){
      const [a,b]=[...pointers.values()]
      const now=Math.hypot(a.x-b.x,a.y-b.y)
      if(span&&now)command('zoom',now/span)
      span=now
      adjust(dx/2,dy/2,true)
    }else adjust(dx,dy,e.shiftKey||e.buttons===4)
  }
  function up(e){
    const p=pointers.get(e.pointerId)
    pointers.delete(e.pointerId)
    if(!pointers.size)dragging=false
    canvas.style.cursor='grab'
    if(!p||p.moved||e.type==='pointercancel')return
    const {hit}=hitTest(e)
    if(hit?.block!=null)callbacks.inspect(hit.block)
    else if(hit)callbacks.pick(hit.step,true,hit)
  }
  function wheel(e){
    if(!e.ctrlKey&&!e.metaKey&&document.activeElement!==canvas)return
    e.preventDefault()
    callbacks.pause()
    command('zoom',Math.exp(-.002*fit(e.deltaY,-180,180)))
  }
  const leave=()=>{tip.hidden=true}
  function key(e){
    if(e.key==='Escape'){command('fit');return}
    const direction={ArrowLeft:[18,0],ArrowRight:[-18,0],ArrowUp:[0,-16],ArrowDown:[0,16]}[e.key]
    if(direction){callbacks.pause();adjust(...direction,e.shiftKey);e.preventDefault()}
    if(['-','=','+'].includes(e.key)){callbacks.pause();command('zoom',e.key==='-'?.81:1.24);e.preventDefault()}
  }
  const lost=e=>{e.preventDefault();callbacks.error()}
  const handlers={pointerdown:down,pointermove:move,pointerup:up,pointercancel:up,pointerleave:leave,wheel,keydown:key,webglcontextlost:lost}
  for(const [event,f] of Object.entries(handlers))canvas.addEventListener(event,f,{passive:false})
  return {update,command,dispose(){
    if(closed)return
    closed=true;observer.disconnect();cancelAnimationFrame(resizeId);cancelAnimationFrame(scheduled)
    for(const [event,f] of Object.entries(handlers))canvas.removeEventListener(event,f)
    titles.replaceChildren()
    graph.dispose()
    release(renderer)
  }}
}
