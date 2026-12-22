import React,{useEffect,useState,useRef,useCallback,useMemo} from 'react'
import ChannelView from './ChannelView.jsx'
import {channelFields} from './channels.js'
import {view3d} from './view3d.js'
import {loop} from './loop.js'
import {readout,transformer} from './network-graph.js'
import {squareName as sq,fit} from './tensor-mesh.js'
import {fullName,decide,pct} from './chess-client.js'
import {Icon} from './TableControls.jsx'
import './network.css'

const format=x=>new Intl.NumberFormat('en-US',{maximumFractionDigits:3}).format(x)
const precision=x=>Number(x.toPrecision(3)).toLocaleString('en-US',{maximumSignificantDigits:3})
const tourStages=[['Board',0],['Pass 1',2],['Return',5.34],['Pass 2',6],['Move scores',10],['Policy',15]]
const tourValues=[...tourStages.map(([,n])=>n),16]
const tourTicks=[0,19,38,57,76,95,100]
function remap(t,src,dst){
  const i=fit(src.findLastIndex(v=>v<=t),0,src.length-2)
  return dst[i]+(dst[i+1]-dst[i])*fit((t-src[i])/(src[i+1]-src[i]))
}
const moveStages=[['Board',0],['Embedding',1],['Pass 1',2],['Pass 2',6],['Norm',10],['Direct',11],['First read',12],['Exchange',13],['Second read',14],['Policy',15]]
const blockStages=[['Input',0],['Norm',1],['Q, K, V',2],['Attention',3],['Read',4],['Join',5],['Project',6],['Add',7],['Norm',8],['Gate',9],['Project',10],['Add',11]]

function overview(t,step,move){
  const {width,heads,hidden,params}=t
  const span='64 × '+width
  const piece=sq(move.from)
  const block=t.blocks[step-2]
  const best=t.moves[0]
  const sign=move.delta<0?' − ':' + '
  if(block){
    const changes=block.change
    return ['Pass '+block.pass+' · Block '+block.layer,
      span+' → '+heads+' × 64 × 24',
      <>Each square reads the board through {heads} heads. {block.pass===2?'The block reuses the weights from pass 1. ':''}
        The root mean square change at <b>{piece}</b> is {precision(changes[move.from])} across {width} channels.</>]
  }
  return ({
    0:['Position','8 × 8 → 64',
      <>{t.turn==='b'?'The network flips ranks and swaps colors when Black moves. ':''}
       The model represents each square with {width} numbers. The board highlights <b>{piece}</b>, where {move.san} starts.</>],
    1:['Square embeddings',span,<>The model adds four learned vectors per square. Piece, location, castling rights and en passant each contribute {width} numbers.</>],
    10:['Final normalization',span,<>Each square is rescaled after eight blocks. {t.value&&<>A separate projection estimates a board value of <b>{(1/(1+Math.exp(-t.value.raw))).toFixed(3)}</b> for the mover. Only the policy branch ranks moves.</>}</>],
    11:['Direct score','q · k / √32 = '+format(move.direct),<>For <b>{move.san}</b>, the vectors for {piece} and {sq(move.to)} each project to 32 numbers. Their scaled dot product gives the first score.</>],
    12:['Echo queries','2 × '+(t.moves.length+4)+' × 64',<>Two queries per legal move read the same board. Four additional queries per head build summaries that every move can use.</>],
    13:['Query exchange','2 × '+(t.moves.length+4)+' × 32',<>Each query adds a projection of the other query’s first read. The four dots on each branch are the shared summaries.</>],
    14:['Second read','2 × '+t.moves.length+' × 68',<>Each updated move query reads 64 squares and four summaries. The two results and the queries yield a correction of <b>{format(move.delta)}</b> for {move.san}.</>],
    15:['Move probabilities',format(move.direct)+sign+format(Math.abs(move.delta))+' ≈ '+format(move.logit),
      <>The sum gives the score for <b>{move.san}</b>. Softmax compares {t.moves.length} scored {t.moves.length===1?'move':'moves'}. The largest probability is <b>{best.san} at {pct(best.p)}</b>. Promotion slots use queens.</>]
  })[step]
}
function blockText(t,d,i,query){
  const w=t.width,f=t.hidden,n=t.heads,h=d.headIndex+1
  const weights=d.attention[query],high=Math.max(...weights),key=d.peak[query]
  return [
    ['Block input','64 × '+w,'All 64 square states enter together. The longer curved lines carry states around each sublayer for the two residual additions.'],
    ['RMS normalization','x / RMS(x) × g','Each square is normalized independently across its channels, then scaled with learned weights.'],
    ['Head '+h+' projections','Q, K, V · 64 × 24',<>Each of the {n} heads reads a different projection. The three smaller planes are the normalized queries and keys, then the values.</>],
    ['Attention weights','softmax(QKᵀ / √24 + B)',<>Head {h} assigns <b>{pct(high)}</b> of {sq(query)}’s attention to {sq(key)}. The scaled dot product is {format(d.dot[query])}. Board geometry contributes {format(d.offset[query])} before softmax.</>],
    ['Weighted values','A V · 64 × 24',<>Each square takes a weighted sum of the 64 value vectors. Here the weighting comes from head {h}.</>],
    ['Joined heads',n+' × 24 = '+w,<>All heads contribute to the next projection. Head {h} occupies channels {24*(h-1)+1} to {24*h}.</>],
    ['Attention projection',w+' → '+w,'A learned linear map mixes the channels from all heads for each square.'],
    ['First residual','x + attention(x)','The attention output is added to the state that entered the block. The sum supplies the next sublayer and its skip connection.'],
    ['RMS normalization','64 × '+w,'The second normalization uses a separate set of learned factors.'],
    ['Gated feed-forward layer','SiLU(g) ⊙ u · 64 × '+f,<>Each square projects to two sets of {f} features. One gates the other element by element.</>],
    ['Output projection',f+' → '+w,<>The {f} products map back to the original {w} channels per square.</>],
    ['Second residual','64 × '+w,<>The feed-forward output is added to the first residual. {d.blockIndex===7?'The board now passes through final normalization.':d.blockIndex===3?'Pass 2 begins with the updated states and the same first block.':'The updated square states enter the next block.'}</>]
  ][i]
}

export function Graph({trace,detail,option,api,time,follow,pick,pause,view,fail,selectMove,inspect,outputs,scores=false}){
  const host=useRef(null)
  const latest=useRef(null)
  const [portrait,orient]=useState(()=>matchMedia('(max-width: 720px)').matches)
  latest.current={pick,pause,view,error:fail,inspect,outputs}
  useEffect(()=>{
    const callbacks=Object.fromEntries(Object.keys(latest.current).map(k=>[k,(...args)=>latest.current[k](...args)]))
    let graph
    try{
      graph=detail?transformer(detail,trace.moves[option].from):scores?readout(trace,option):loop(trace,option,portrait)
      callbacks.orient=orient
      const stage=view3d(host.current,graph,callbacks)
      api.current=stage
      stage.update(time,follow)
      return ()=>{api.current=null;stage.dispose()}
    }catch(e){graph?.dispose();console.error(e);fail()}
  },[trace,detail,option,portrait,scores])
  useEffect(()=>{api.current?.update(time,follow)},[time,follow])
  return <div className={'nx-viewport'+(!scores&&!detail?' nx-loop':'')} ref={host}>
    <span data-canvas="Three-dimensional network. Drag to rotate, Shift-drag to pan. Arrow keys rotate. Plus and minus zoom."/>
    <div className="nx-annotations"/>
    {!detail&&<div className="nx-ranking" aria-label="Trace another candidate">
      {trace.moves.slice(0,3).map((move,i)=><button key={move.uci} aria-pressed={option===i} onClick={()=>selectMove(i)}>
        <span>{move.san}</span><span>{pct(move.p)}</span>
        <span className="nx-prob"><i style={{width:(100*move.p)+'%'}}/></span>
      </button>)}
    </div>}
    {!detail&&trace.value&&<button className="nx-value" onClick={()=>scores?pick(10,false):outputs()}>
      Value <b>{(1/(1+Math.exp(-trace.value.raw))).toFixed(3)}</b>
    </button>}
    <div className="nx-tip" hidden/>
  </div>
}

export default function Network({model,trace:t,onValues}){
  const root=useRef(null),api=useRef(null)
  const reduce=useMemo(()=>matchMedia('(prefers-reduced-motion: reduce)').matches,[])
  const [option,setOption]=useState(0),move=t.moves[option]||t.moves[0]
  const [detail,setDetail]=useState(null)
  const [scores,setScores]=useState(false)
  const [query,setQuery]=useState(null)
  const [failed,fail]=useState(false)
  const [error,setError]=useState('')
  const [time,setTime]=useState(0)
  const [playing,play]=useState(!reduce)
  const [speed,setSpeed]=useState(1)
  const [view,setView]=useState('overview')
  const [isolate,setIsolate]=useState(false)
  const [querySquare,inspectSquare]=useState(null)
  const [preferred,setPreferred]=useState(null)
  const [follow,setFollow]=useState(false)
  const [visible,setVisible]=useState(true)
  const [maximized,setMaximized]=useState(false)
  const [block,setBlock]=useState(0)
  const [head,setHead]=useState(0)
  const end=detail?12:16
  const step=Math.min(end-1,Math.floor(time))
  const touring=!detail&&!scores
  const slider=touring?remap(time,tourValues,tourTicks):100*(time-(scores?10:0))/(end-(scores?10:0))
  const labels=detail?blockStages:scores?moveStages.filter(([,i])=>i>=10):tourStages
  const first=scores?10:0
  const section=labels.filter(([,i])=>i<=time).at(-1)?.[1]??first
  const activeBlock=step>=2&&step<=9&&!detail?step-2:block
  const [title,equation,caption]=detail?blockText(t,detail,step,isolate?querySquare??move.from:move.from):
    touring&&time>=5.3&&time<6?['Return to block 1','64 × '+t.width,<>Block 4 sends all 64 updated square states back to block 1. The second pass uses the same weights.</>]:
    overview(t,step,move)
  const channelStep=detail?step:step===0?1:step===11?10:step===15?14:step
  const fields=channelFields(t,detail,channelStep,move)
  const expandName=channelStep===step?'Expand layer':({0:'Embedding channels',11:'Norm channels',15:'Query weights'})[step]
  const pos=useRef(time)
  useEffect(()=>{
    const elem=root.current
    const observer=new IntersectionObserver(([entry])=>setVisible(entry.isIntersecting))
    observer.observe(elem)
    return ()=>observer.disconnect()
  },[])
  useEffect(()=>{
    if(!maximized)return
    const panel=root.current
    const back=panel.querySelector('.nx-expand')
    const outside=[]
    for(let p=panel;p&&p!==document.body;p=p.parentElement){
      for(const sib of p.parentElement.children){
        if(sib!==p&&!sib.inert&&sib.tagName!=='SCRIPT'){
          sib.inert=true;outside.push(sib)
        }
      }
    }
    back.focus({preventScroll:true})
    const controls=e=>{
      if(e.key==='Escape'){e.preventDefault();setMaximized(false);return}
      if(e.key!=='Tab')return
      const eligible=Array.from(panel.querySelectorAll('button,input,select,canvas,[tabindex]'))
        .filter(k=>k.tabIndex>=0&&!k.disabled&&k.getClientRects().length)
      const current=eligible.indexOf(document.activeElement),end=eligible.length-1
      if(current<0||(e.shiftKey?current===0:current===end)){
        e.preventDefault()
        eligible[e.shiftKey?end:0]?.focus()
      }
    }
    window.addEventListener('keydown',controls)
    return ()=>{
      for(const el of outside)el.inert=false
      window.removeEventListener('keydown',controls)
      if(back.isConnected)back.focus({preventScroll:true})
    }
  },[maximized])
  useEffect(()=>{
    if(!playing||!visible||failed)return
    let last=0,id=0
    const tick=now=>{
      if(!last)last=now
      if(now-last>=32){
        pos.current=Math.min(end,pos.current+Math.min(now-last,92)*speed/(touring&&pos.current>=5&&pos.current<6?3750:1580))
        last=now
        setTime(pos.current)
      }
      if(pos.current>=end){play(false);return}
      id=requestAnimationFrame(tick)
    }
    id=requestAnimationFrame(tick)
    return ()=>cancelAnimationFrame(id)
  },[playing,speed,visible,end,failed,touring])
  function seek(n){
    pos.current=fit(n,first,end);setTime(pos.current)
  }
  function show(step,focus=false,hit=null){
    if(focus&&view==='detail'&&Math.floor(pos.current)===step&&hit?.object&&channelStep===step){
      setPreferred(hit.object.key);setIsolate(true);return
    }
    setPreferred(hit?.object?.key||null)
    setIsolate(false)
    play(false);setQuery(null);setError('');seek(step)
    if(!detail&&step>=2&&step<10)setBlock(Math.floor(step)-2)
    api.current?.command(focus?'focus':'fit',step)
  }
  function run(){
    if(!playing){
      setIsolate(false)
      if(pos.current>=end)seek(first)
      api.current?.command('fit')
    }
    play(!playing)
  }
  function outputs(){
    play(false);setQuery(null);setError('');setScores(true);setIsolate(false);setDetail(null);setView('overview');seek(10)
  }
  function inspect(b=activeBlock,h=head){
    play(false);if(!detail)setIsolate(false);setError('');setBlock(b);setHead(h);setQuery({block:b,head:h})
  }
  useEffect(()=>{
    if(!query)return
    const ctl=new AbortController()
    decide(model,t.fen,true,ctl.signal,query).then(r=>{
      if(ctl.signal.aborted)return
      if(r.detail.blockIndex!==query.block||r.detail.headIndex!==query.head)throw Error('Different block returned.')
      if(!detail)seek(0)
      setDetail(r.detail);setQuery(null);setView('overview')
    }).catch(e=>{if(!ctl.signal.aborted){setError(e.message);setQuery(null)}})
    return ()=>ctl.abort()
  },[query,model,t])
  function overviewMode(){
    play(false);setFollow(false);setIsolate(false);setQuery(null);setError('');setDetail(null);setScores(false);seek(scores?10:block+2);setView('overview')
  }
  function toggleLayer(){
    play(false)
    if(!isolate&&channelStep!==step)seek(channelStep)
    setView('overview')
    setIsolate(!isolate)
  }
  function selectMove(i){
    play(false);setQuery(null);setError('');setIsolate(false);setOption(i)
    if(step<11)seek(11)
  }
  return <section className={'nx'+(maximized?' nx-max':'')+(touring&&!isolate?' nx-tour':'')+(isolate?' nx-sliced':'')} ref={root} role={maximized?'dialog':'region'} aria-modal={maximized||undefined} aria-label="Interactive 3D forward pass">
    <div className="nx-tools">
      {detail?<div>
        <button onClick={overviewMode}><Icon type="prev"/>Network</button>
        <select aria-label="Block visit" value={block} onChange={e=>inspect(+e.target.value,head)}>
          {t.blocks.map((r,i)=><option value={i} key={i}>Pass {r.pass}, block {r.layer}</option>)}
        </select>
        <select aria-label="Head in 3D" value={head} onChange={e=>inspect(block,+e.target.value)}>
          {Array.from({length:t.heads},(_,i)=><option key={i} value={i}>Head {i+1}</option>)}
        </select>
      </div>:scores?<div>
        <button onClick={overviewMode}><Icon type="prev"/>Network</button>
        <strong>Move scoring</strong>
      </div>:<div/>}
      <div>
        {(!touring||isolate)&&<button className="nx-detail" onClick={toggleLayer}>{isolate?'All layers':expandName}</button>}
        <button className="nx-zoom" aria-label="Zoom out" onClick={()=>{play(false);api.current?.command('zoom',.78)}}>−</button>
        <button className="nx-zoom" aria-label="Zoom in" onClick={()=>{play(false);api.current?.command('zoom',1.28)}}>+</button>
        <button onClick={()=>{api.current?.command('fit');setFollow(false)}}>Fit</button>
        <button className="nx-expand" aria-label={maximized?'Exit full screen':'Full screen'} onClick={()=>setMaximized(x=>!x)}>
          <svg aria-hidden="true" width="20" height="20" viewBox="0 0 20 20" stroke="currentColor" strokeWidth="1.5" fill="none">
            <path d={maximized?'M1 6h5V1M14 1v5h5M1 14h5v5M14 19v-5h5':'M2 7V2h5M13 2h5v5M2 13v5h5M13 18h5v-5'}/>
          </svg>
        </button>
      </div>
    </div>
    {failed?<div className="nx-offline" role="status">This browser could not open the 3D renderer.
      <button onClick={onValues}>View the measured layers →</button></div>:
      isolate?<ChannelView key={[model,option,step].join()} api={api} fields={fields}
        preferred={preferred} focus={move.from} onQuery={inspectSquare} close={toggleLayer} fail={()=>fail(true)}/>:
      <Graph api={api} trace={t} inspect={inspect} outputs={outputs} scores={scores} detail={detail} time={time} follow={follow&&!touring} option={option} selectMove={selectMove}
         view={setView} fail={()=>fail(true)} pause={()=>play(false)} pick={show}/>}
    {(error||query)&&<div role="status" className="nx-error">{error||'Reading block…'}</div>}
    <div className="nx-controls" hidden={isolate||failed}>
      <button aria-label={playing?'Pause 3D animation':time>=end?'Replay 3D animation':'Play 3D animation'} onClick={run}>
        <Icon type={playing?'pause':'play'}/></button>
      <div className="nx-timeline">
        <input aria-label="Forward pass stage" type="range" min={0} max={100} step=".01"
          value={slider} aria-valuetext={title} style={{'--done':slider+'%'}}
          onKeyDown={e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();show(fit(step+(e.key==='ArrowLeft'?-1:1),first,end-1))}}}
          onChange={e=>show(touring?remap(+e.target.value,tourTicks,tourValues):first+(end-first)*e.target.value/100)}/>
        <nav aria-label="Architecture steps">
          {labels.map(([k,i],j)=><button style={touring?{'--where':tourTicks[j]+'%'}:undefined} aria-current={i===section?'step':undefined} key={i}
             onClick={()=>show(i)}>{k}</button>)}
        </nav>
      </div>
      <select aria-label="Animation speed" value={speed} onChange={e=>setSpeed(+e.target.value)}>
        {[.25,.5,1,1.5,2].map(n=><option value={n} key={n}>{n}×</option>)}
      </select>
    </div>
    <div className="nx-readout">
      <div><div>{title}</div><span>{equation}</span></div>
      <p>{caption}</p>
      {touring&&!isolate&&<div className="nx-actions">
        {step>=10?<button onClick={outputs}>Open scoring <Icon type="next"/></button>:
          step>=2?<button onClick={()=>inspect()} disabled={!!query}>Open block {activeBlock%4+1} <Icon type="next"/></button>:
          <button onClick={toggleLayer}>Embedding channels <Icon type="next"/></button>}
      </div>}
      {!touring&&!isolate&&!reduce&&<label className="nx-follow"><input type="checkbox" checked={follow}
        onChange={e=>{api.current?.command('fit');setFollow(e.target.checked)}}/> Follow camera</label>}
    </div>
    <div className="nx-bottom">
      {isolate?'Drag to orbit · Select a slice or a square':<>
        <span>{touring?'Select a block to open it · Drag to orbit':'Drag to orbit · Select a layer to zoom'}</span>
        <span>{fullName(model)} · {t.params.toLocaleString('en-US')} parameters</span></>}
    </div>
  </section>
}
