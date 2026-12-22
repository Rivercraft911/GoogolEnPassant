import React,{useState,useRef,useEffect,useId} from 'react'
import Piece from './Piece.jsx'
import './board.css'

const codes={k:'king',q:'queen',r:'rook',b:'bishop',n:'knight',p:'pawn'}
const files='abcdefgh'
const locations=Array.from({length:64},(_,i)=>files[i%8]+(8-Math.floor(i/8)))
const asCode=p=>p.color+p.type.toUpperCase()
const norm=(d,flip)=>flip?63-d:d
const point=(s,flip)=>{
  const i=norm(locations.indexOf(s),flip)
  return [i%8+.5,Math.floor(i/8)+.5]
}
function MoveArrow({move,flip}){
  const id=useId().replaceAll(':','_')
  if(!move)return null
  const [x,y]=point(move.slice(0,2),flip),[u,v]=point(move.slice(2,4),flip)
  const len=Math.hypot(x-u,y-v)
  if(!len)return null
  return <svg className="cb-arrow" aria-hidden="true" viewBox="0 0 8 8">
    <defs><marker id={id} viewBox="0 0 10 10" markerWidth="3.4" markerHeight="3.4" refX="8" refY="5" orient="auto">
      <path d="M0 0 L10 5 L0 10 L2 5Z" fill="#c24b08"/>
    </marker></defs>
    <path stroke="#c24b08" strokeWidth=".16" strokeLinecap="round" fill="none"
      d={'M'+(x+.25*(u-x)/len)+' '+(y+.25*(v-y)/len)+' L'+(u+.13*(x-u)/len)+' '+(v+.13*(y-v)/len)}
      markerEnd={'url(#'+id+')'}/>
  </svg>
}

// The game board stays in the player's orientation when the network encodes
// Black's position. All returned positions already use unflipped coordinates.
function ReplayMap({frame,flip}){
  const {from,to,weights,chapter,peak}=frame
  const at=s=>point(files[s%8]+(1+(s>>3)),flip)
  const [x,y]=at(from)
  const high=weights?Math.max(...weights):0
  const cells=weights?.map((p,s)=>({s,p,xy:at(s)}))||[]
  const edges=chapter===1&&high>0?cells.filter(({p,s})=>s!==from&&p>high*.08)
      .sort((a,b)=>b.p-a.p).slice(0,4):[]
  return <svg className="cb-map" viewBox="0 0 8 8" aria-hidden="true" data-chapter={chapter}>
    {cells.map(({p,s,xy:[u,v]})=>
      <rect key={s} x={u-.5} y={v-.5} width="1" height="1" fill="#03142f" opacity={.5-.5*Math.sqrt(p/(high||1))}/>)}
    {cells.filter(({p})=>p>.005).map(({p,s,xy:[u,v]})=>
      <rect key={s} x={u-.48} y={v-.48} width=".96" height=".96" fill="#42ead5" opacity={.44*Math.sqrt(p/(high||1))}/>)}
    {edges.map(({s,p,xy:[u,v]})=>{
      const w=Math.sqrt(p/high)
      const d='M'+x+' '+y+' Q'+((x+u)/2-.14*(v-y))+' '+((y+v)/2+.14*(u-x))+' '+u+' '+v
      return <g key={s} opacity={.56+.43*w}>
        <path d={d} fill="none" stroke="#052043" strokeWidth={.029+.062*w}/>
        <path d={d} fill="none" stroke="#5ef0d5" strokeWidth={.015+.044*w}/>
      </g>
    })}
    {[from,...(weights&&peak!=null&&peak!==from?[peak]:!weights&&chapter>=2?[to]:[])].map((s,i)=>{
      const [u,v]=at(s)
      return <rect key={s} x={u-.46} y={v-.46} width=".92" height=".92" fill="none"
        stroke={i===1&&weights?'#0fbba7':'#fb9a18'} strokeWidth=".08"/>
    })}
  </svg>
}

function Promotions({color,play,cancel}){
  const ref=useRef(null)
  useEffect(()=>{
    const modal=ref.current
    modal.showModal()
    return ()=>modal.close()
  },[])
  return <dialog ref={ref} className="cb-promo" aria-label="Choose promotion" onCancel={cancel}>
    <h3>Promote to</h3>
    <div>{['q','r','b','n'].map(k=><button aria-label={codes[k]} key={k} onClick={()=>play(k)}>
      <Piece code={color+k.toUpperCase()}/></button>)}</div>
    <button className="cb-cancel" onClick={cancel}>Cancel</button>
  </dialog>
}

// The referee and the models both use algebraic coordinates. Orientation only
// affects the view, including the pointer and keyboard mapping.
export default function Board({game,flip=false,play,arrow,last,active=true,frame}){
  const [from,setFrom]=useState(null)
  const [focus,setFocus]=useState(null)
  const [promote,setPromote]=useState(null)
  const [drag,setDrag]=useState(null)
  const [animate,setAnimate]=useState(null)
  const grid=useRef(null)
  const start=useRef(null)
  const lastDrag=useRef(null)
  const fen=game.fen()
  useEffect(()=>{
    setFrom(null);setDrag(null);setPromote(null);start.current=null
  },[fen,flip,active])
  useEffect(()=>{
    if(!last||lastDrag.current===last.from+last.to){lastDrag.current=null;setAnimate(null);return}
    const [a,b]=point(last.from,flip),[c,d]=point(last.to,flip)
    setAnimate({sq:last.to,x:100*(a-c),y:100*(b-d)})
    const t=setTimeout(()=>setAnimate(null),210)
    return ()=>clearTimeout(t)
  },[fen])
  const pieces=game.board().flat()
  const current=game.turn()
  const legal=play&&from?game.moves({square:from,verbose:true}):[]
  const targets=new Set(legal.map(m=>m.to))
  const keys=flip?[...locations].reverse():locations
  const check=game.inCheck()
  const tab=focus||(flip?'e7':'e2')
  const own=sq=>game.get(sq)?.color===current
  function choose(source,target){
    if(!play||!active)return
    if(source&&target&&source!==target){
      const found=game.moves({square:source,verbose:true}).find(m=>m.to===target)
      if(found){
        setFrom(null)
        if(found.promotion)setPromote({source,target})
        else play(source+target)
        return
      }
    }
    setFrom(own(target)&&source!==target?target:null)
  }
  function press(e,i){
    if(e.key==='Escape'){setFrom(null);setDrag(null);start.current=null;return}
    const x=i%8,y=Math.floor(i/8)
    const next={ArrowLeft:x?i-1:i,ArrowRight:x<7?i+1:i,ArrowDown:y<7?i+8:i,ArrowUp:y?i-8:i,
        Home:i-x,End:i-x+7}[e.key]
    if(next!==undefined){
      e.preventDefault();setFocus(keys[next]);grid.current.children[next]?.focus({preventScroll:true})
    }
  }
  function down(e,sq){
    if(!play||!active||e.button!==0||!e.isPrimary)return
    const box=grid.current.getBoundingClientRect()
    start.current={id:e.pointerId,sq,x:e.clientX,y:e.clientY,box,draggable:own(sq),moved:false}
    e.currentTarget.setPointerCapture(e.pointerId)
  }
  function motion(e){
    const g=start.current
    if(!g||e.pointerId!==g.id||!g.draggable)return
    if(!g.moved&&Math.hypot(e.clientX-g.x,e.clientY-g.y)<5)return
    g.moved=true
    const x=(e.clientX-g.box.left)/g.box.width,y=(e.clientY-g.box.top)/g.box.height
    setFrom(g.sq)
    setDrag({sq:g.sq,x:100*x,y:100*y})
  }
  function up(e){
    const g=start.current
    if(!g||e.pointerId!==g.id)return
    start.current=null;setDrag(null)
    if(!g.moved){choose(from,g.sq);return}
    const {left,top,width,height}=g.box
    const x=Math.floor((e.clientX-left)*8/width),y=Math.floor((e.clientY-top)*8/height)
    if(x<0||x>7||y<0||y>7){setFrom(null);return}
    const sq=keys[y*8+x]
    lastDrag.current=g.sq+sq
    choose(g.sq,sq)
  }
  return <div className="cb-frame">
    <div className="cb-ranks" aria-hidden="true">{keys.filter((_,i)=>i%8===0).map(s=><span key={s}>{s[1]}</span>)}</div>
    <div className="cb-files" aria-hidden="true">{keys.slice(0,8).map(s=><span key={s}>{s[0]}</span>)}</div>
    <div ref={grid} className="cb-grid" role="group" aria-label={(flip?'Black':'White')+' at bottom. Use arrow keys and Enter to move.'}>
      {keys.map((sq,i)=>{
        const p=pieces[norm(i,flip)]
        const can=!!play&&p?.color===current
        const alert=p?.type==='k'&&p.color===current&&check
        const moved=last&&(sq===last.to||sq===last.from)
        const marked=targets.has(sq)
        const moving=animate?.sq===sq
        const cls=['cb-square',(Math.floor(i/8)+i)%2?'sea':'sand',can&&'can',moved&&'played',
          alert&&'alert',sq===from&&'picked',marked&&(p?'take':'land'),moving&&'moving'].filter(Boolean).join(' ')
        return <button className={cls} key={sq} data-square={sq} tabIndex={sq===tab?0:-1}
          aria-label={sq+(p?', '+(p.color==='w'?'white ':'black ')+codes[p.type]:', empty')+(marked?', legal destination':'')+(alert?', in check':'')}
          aria-pressed={from===sq} aria-disabled={!play}
          onFocus={()=>setFocus(sq)} onKeyDown={e=>press(e,i)}
          onPointerDown={e=>down(e,sq)} onPointerMove={motion} onPointerUp={up}
          onPointerCancel={()=>{start.current=null;setFrom(null);setDrag(null)}}
          onClick={e=>{if(e.detail===0)choose(from,sq)}}>
          {p&&drag?.sq!==sq&&<span className="cb-glyph" style={moving?{'--dx':animate.x+'%','--dy':animate.y+'%'}:undefined}>
            <Piece outlined code={asCode(p)}/></span>}
        </button>
      })}
      {!!drag&&game.get(drag.sq)&&<span aria-hidden="true" className="cb-drag" style={{left:drag.x+'%',top:drag.y+'%'}}>
        <Piece outlined code={asCode(game.get(drag.sq))}/></span>}
      {frame&&<ReplayMap frame={frame} flip={flip}/>}
      <MoveArrow flip={flip} move={arrow}/>
    </div>
    {promote&&<Promotions color={current} play={k=>{
      const {source,target}=promote;setPromote(null);play(source+target+k)
    }} cancel={()=>setPromote(null)}/>}
  </div>
}
