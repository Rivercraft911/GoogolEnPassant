import React, {memo, useEffect, useMemo, useRef, useState} from 'react'
import Piece from './Piece.jsx'
import './lens.css'

// Time on the strip is explanatory, independent of hardware inference speed.
// All data in a given frame comes from one trace of one position.
const scenes = [
  {name:'Squares', small:'Input', start:0, duration:6},
  {name:'Attention', small:'Attend', start:6, duration:10},
  {name:'Move scores', small:'Score', start:16, duration:7},
  {name:'Second read', small:'Read', start:23, duration:8},
  {name:'Choice', small:'Pick', start:31, duration:6}
]
const length = scenes.at(-1).start + scenes.at(-1).duration
const ranks = Array.from({length:8}, (_,i)=>i)
const all = Array.from({length:64}, (_,i)=>i)
const files = 'abcdefgh'
const pieceName = ['', 'pawn', 'knight', 'bishop', 'rook', 'queen', 'king']
const color = {ink:'#02122b', cream:'#ffedca', gold:'#ffbf56', blue:'#80cbff', cyan:'#61ddcc', orange:'#ff9061'}
const sq = i => files[i%8] + (1+(i>>3))
const coords = i => [i%8, 7-(i>>3)]
const point = i => coords(i).map(value=>value*50+25)
const peak = values => values.indexOf(Math.max(...values))
const clamp = value => Math.max(0, Math.min(1, value))
const ease = value => { const n=clamp(value); return n*n*(3-2*n) }
const decimals = (v,n=2) => (Math.abs(v)<.5*10**(-n)?0:v).toFixed(n).replace('-', '−')
const percentage = p => p>0&&p<.0005?'<0.1%':decimals(100*p,1)+'%'
const sign = (value,n=2) => (value<0?'−':'+')+decimals(Math.abs(value),n)
const modelNames={book:'Book',blunder:'Blunder',holyhell:'Holy Hell'}
const codeAt = (t,i) => {
  const code = t.pieces[i]
  return code ? ((code<=6)===(t.turn==='w')?'w':'b')+'PNBRQK'[(code-1)%6] : ''
}

export function usePlayback(host, active, compact, finish) {
  const motion = useMemo(()=>window.matchMedia('(prefers-reduced-motion: reduce)'),[])
  const [lowMotion,setLowMotion] = useState(motion.matches)
  const [visible,setVisible] = useState(false)
  const [playing,play] = useState(!motion.matches)
  const [time,setTime] = useState(0)
  const [speed,setSpeed] = useState(1)
  const duration = compact?8:length
  const running = active && visible && playing
  useEffect(()=>{
    if(!finish)return
    finish.current=()=>{play(false);setTime(length)}
    return ()=>{finish.current=null}
  },[finish])
  useEffect(()=>{
    const el=host.current
    let onScreen = true
    const check=()=>setVisible(onScreen && !document.hidden)
    const observer=new IntersectionObserver(([frame])=>{
      onScreen=frame.isIntersecting
      check()
    })
    observer.observe(el)
    const reduce=()=>{setLowMotion(motion.matches); if(motion.matches)play(false)}
    document.addEventListener('visibilitychange',check)
    motion.addEventListener('change',reduce)
    return ()=>{
      observer.disconnect()
      document.removeEventListener('visibilitychange',check)
      motion.removeEventListener('change',reduce)
    }
  },[host,motion])
  useEffect(()=>{
    if(!running)return
    let id, last=performance.now()
    function tick(now) {
      if(now-last>=1000/30){
        const dt=Math.min((now-last)/1000,.16)*speed*length/duration
        setTime(current=>Math.min(length,current+dt))
        last=now
      }
      id=requestAnimationFrame(tick)
    }
    id=requestAnimationFrame(tick)
    return ()=>cancelAnimationFrame(id)
  },[running,speed,duration])
  useEffect(()=>{if(time>=length)play(false)},[time])
  const chapter=scenes.findLastIndex(s=>time>=s.start)
  const scene=scenes[chapter]
  const seek=t=>{play(false);setTime(Math.min(length,Math.max(0,t)))}
  const jump=(index,portion)=>{
    const target=scenes[Math.max(0,Math.min(scenes.length-1,index))]
    const sceneTime=portion??[.28,.32,.47,.71,.86][scenes.indexOf(target)]
    seek(target.start+sceneTime*target.duration)
  }
  const toggle=()=>{
    if(time>=length){setTime(0);play(true)}
    else play(!playing)
  }
  const keyDown=e=>{
    if (e.metaKey||e.ctrlKey||e.altKey||e.defaultPrevented ||
        ['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName))return
    if(e.key==='ArrowLeft')jump(chapter-1)
    else if(e.key==='ArrowRight')jump(chapter+1)
    else if(e.key===' '&&e.target.tagName!=='BUTTON')toggle()
    else if(e.key==='Home')seek(0)
    else if(e.key==='End')seek(length)
    else return
    e.preventDefault()
    e.stopPropagation()
  }
  const fraction=clamp((time-scene.start)/scene.duration)
  return {chapter,scene,fraction,time,compact,speed,duration,length,setSpeed,running,lowMotion,
    playing,jump,seek,toggle,keyDown,pause:()=>play(false)}
}

function Transport({player:p}) {
  const end=p.time>=length
  const progress=p.time/length
  const action=end?'Replay':p.playing?'Pause':'Play'
  const seconds=Math.floor(progress*p.duration)
  return <div className="gep-lens-player">
    <button type="button" className="gep-lens-toggle" onClick={p.toggle}
        aria-label={action+' forward pass'} title={action}>
      <svg viewBox="0 0 24 24" aria-hidden="true" fill="currentColor">
        {end?<path d="M5 10a8 8 0 1 1 .6 6M1 6l4 4 5-4" fill="none" stroke="currentColor" strokeWidth="2"/>:
          p.playing?<path d="M5 3h4.5v18H5zm9.5 0H19v18h-4.5Z"/>:<path d="M5 2.5 21 12 5 21.5Z"/>}
      </svg>
    </button>
    <div className="gep-lens-track" style={{'--completion':progress*100+'%'}}>
      <div className="gep-lens-trackline">
        <div aria-hidden="true" className="gep-lens-trackbase">
          {scenes.slice(1).map(s=><i key={s.name} style={{left:100*s.start/length+'%'}}/>)}
        </div>
        <input type="range" min="0" max={length} step=".02" value={p.time}
          aria-label="Trace timeline" aria-valuetext={p.scene.name+', '+seconds+' seconds of '+p.duration}
          onPointerDown={p.pause} onChange={e=>p.seek(+e.target.value)}
          onKeyDown={e=>{
            if(e.key==='ArrowRight'||e.key==='ArrowLeft'){
              e.preventDefault()
              p.seek(p.time+(e.key==='ArrowRight'?1:-1)*length/(2*p.duration))
            }
          }}/>
      </div>
      <div className="gep-lens-chapters" role="group" aria-label="Stages in the forward pass">
        {scenes.map((s,i)=><button type="button" key={s.name} onClick={()=>p.jump(i)}
          aria-label={s.name} aria-current={p.chapter===i?'step':undefined}>
          <span className="gep-lens-long">{s.name}</span><span className="gep-lens-short">{s.small}</span>
        </button>)}
      </div>
    </div>
    <div className="gep-lens-rates">
      <span>{'0:'+String(seconds).padStart(2,'0')}</span>
      <button type="button" aria-label={'Playback speed '+p.speed+'×. Change speed'}
        title="Change speed" onClick={()=>p.setSpeed(p.speed===1?2:p.speed===2 ? .5 : 1)}>{p.speed}×</button>
    </div>
  </div>
}

// A heat map always uses a1 in the lower left. Intensities are square roots of
// the weights, to keep weak signals visible next to a strong one.
const heat = v => clamp(Math.sqrt(v))
const MiniBoard = memo(function MiniBoard({weights, highlight, tint=color.cyan}){
  return <svg aria-hidden="true" className="gep-lens-mini" viewBox="0 0 80 80">
    <rect width="80" height="80" fill="#233f5b"/>
    {all.map(i=>{
      const [x,y]=coords(i)
      return <rect key={i} x={x*10} y={y*10} width="10" height="10"
        fill={tint} fillOpacity={heat(weights[i])} stroke="#091e38" strokeWidth=".85"/>
    })}
    {highlight!=null&&<rect x={coords(highlight)[0]*10+1} y={coords(highlight)[1]*10+1}
      width="8" height="8" fill="none" stroke={color.gold} strokeWidth="2"/>}
  </svg>
})

function AttentionLines({source, weights, phase, lowMotion}) {
  const [x,y]=point(source)
  const top=all.filter(i=>i!==source).sort((a,b)=>weights[b]-weights[a]).slice(0,7)
  return top.map((i,k)=>{
    const [u,v]=point(i)
    const cx=(x+u)/2+(y-v)*.16
    const cy=(y+v)/2-(x-u)*.16
    const mix=clamp((phase*1.8-k*.05))
    const a=1-mix
    const strength=Math.sqrt(weights[i])
    return <g key={i} opacity={Math.min(1,.22+strength*1.5)}>
      <path d={'M'+u+' '+v+' Q'+cx+' '+cy+' '+x+' '+y}
        fill="none" stroke={color.cyan} strokeWidth={1+strength*5}/>
      {!lowMotion&&mix>0&&mix<1&&<circle cx={a*a*u+2*a*mix*cx+mix*mix*x}
        cy={a*a*v+2*a*mix*cy+mix*mix*y} r={2+strength*4} fill={color.cream}/>}
    </g>
  })
}

function MoveArrow({move, progress}) {
  const [x,y]=point(move.from), [u,v]=point(move.to)
  const angle=Math.atan2(v-y,u-x)*180/Math.PI
  const distance=Math.hypot(v-y,u-x)
  const tip=18+(distance-24)*progress
  return progress>.03&&<g transform={'translate('+x+' '+y+') rotate('+angle+')'} opacity={ease(progress*3)}>
    <path d={'M14 0 H'+tip} fill="none" stroke={color.ink} strokeWidth="10"/>
    <path d={'M14 0 H'+tip} fill="none" stroke={color.gold} strokeWidth="6"/>
    <path d={'M'+(tip-11)+' -10 L'+(tip+4)+' 0 L'+(tip-11)+' 10Z'} fill={color.gold}
      stroke={color.ink} strokeWidth="1.8"/>
  </g>
}
const Notes = memo(function Notes({rows}){
  const extent=Math.max(...rows.flatMap(row=>row.map(Math.abs)),.001)
  return <svg className="gep-lens-samples" aria-hidden="true" viewBox="0 0 400 400">
    {rows.map((values,i)=>{
      const [x,y]=point(i)
      return <g key={i} transform={'translate('+x+' '+y+')'}>
        {values.map((v,j)=><path key={j} stroke={v>0?color.cyan:color.orange} strokeWidth="3"
          d={'M'+(j*5-17.5)+' 0v'+(-19*v/extent)}/>)}
      </g>
    })}
  </svg>
})

const Tiles=memo(function Tiles({trace:t}) {
  return <div className="gep-lens-board-grid">
    {all.map(index=>{
      const i=index^56
      return <span key={index} data-dark={((i%8+(i>>3))%2===0)||undefined}>
        <Piece code={codeAt(t,i)}/>
      </span>
    })}
  </div>
})

function DiagramBoard({trace:t, player:p, move, weights, flow, peek, read, expand, expanded}) {
  const {chapter, fraction, lowMotion}=p
  const onQuery=chapter===1
  const source=chapter===2||chapter===4?move.from:chapter===3?null:t.focus
  const target=chapter===2||chapter===4?move.to:null
  const [probe,setProbe]=useState(null)
  const transforms=chapter===0?(lowMotion?Number(fraction>.2):ease((fraction-.08)*3)):0
  const strength=weights?.[probe]
  const caption=probe!=null&&weights?<>Weight on {sq(probe)} <b>{percentage(strength)}</b></>:read
  const inspect=e=>{
    if(!weights||e.pointerType==='touch')return
    const rect=e.currentTarget.getBoundingClientRect()
    const file=Math.floor(8*(e.clientX-rect.x)/rect.width)
    const rank=Math.floor(8*(e.clientY-rect.y)/rect.height)
    if(file>=0&&file<8&&rank>=0&&rank<8)setProbe(file+8*(7-rank))
  }
  return <figure className={'gep-lens-board'+(expanded?' gep-lens-expanded':'')}>
    <div className="gep-lens-squares" aria-hidden="true" onPointerMove={inspect}
      onPointerLeave={()=>setProbe(null)} data-heat={!!weights||undefined}>
      <div className="gep-lens-ranks">{ranks.map(i=><span key={i}>{8-i}</span>)}</div>
      <div className="gep-lens-files">{ranks.map(i=><span key={i}>{files[i]}</span>)}</div>
      <div className="gep-lens-mute" style={{opacity:weights ? .25 : 1-.87*transforms}}>
        <Tiles trace={t}/>
      </div>
      {chapter===0&&<div style={{opacity:transforms}}><Notes rows={t.input.sample}/></div>}
      <svg className="gep-lens-wire" viewBox="0 0 400 400">
        {weights&&all.map(i=>{
          const [x,y]=coords(i)
          return <rect key={i} width="49" height="49" x={50*x+.5} y={50*y+.5}
              fill={color.cyan} fillOpacity={heat(weights[i])}/>
        })}
        {onQuery&&<AttentionLines source={source} weights={weights} phase={flow} lowMotion={lowMotion}/>}
        {[source,target,weights&&(probe??peek)].map((i,k)=>{
          if(i==null||i>=64)return null
          const [x,y]=point(i)
          return <rect key={k} width="47" height="47" x={x-23.5} y={y-23.5}
            fill={k===0?color.gold:color.cyan} fillOpacity={k===0 ? .22 : .12}
            stroke={[color.gold,color.blue,color.cream][k]} strokeWidth="3"/>
        })}
        {target!=null&&<MoveArrow move={move} progress={lowMotion?1:ease(fraction*5)}/>}
      </svg>
      {source!=null&&<span className="gep-lens-source" style={{left:coords(source)[0]*12.5+'%',top:coords(source)[1]*12.5+'%'}}>
        <Piece code={codeAt(t,source)}/>
      </span>}
    </div>
    <figcaption>{caption}</figcaption>
    <button type="button" aria-expanded={expanded} title={expanded?'Show diagram':'Enlarge board'}
      aria-label={expanded?'Show diagram':'Enlarge board'} onClick={expand}/>
  </figure>
}

// The four rows show the actual component embeddings, summed element by
// element. The board on the left shows the same eight channels at every square.
function Embeddings({trace:t,player:p}) {
  const rows=['piece','square','castle','ep'].map(key=>t.input.parts[key])
  const input=t.input.sample[t.focus]
  const piece=pieceName[t.pieces[t.focus]]
  const canonical=t.turn==='w'?t.focus:t.focus^56
  const labels=[piece[0].toUpperCase()+piece.slice(1), 'Square '+sq(canonical),'Castling','En passant','Input']
  const values=[...rows,input]
  const amplitude=Math.max(...values.flat().map(Math.abs),.001)
  const at=clamp((p.fraction-.1)/.84)*8
  const selected=Math.min(7,Math.floor(at))
  return <div className="gep-lens-embeds">
    <div className="gep-lens-add">
      <div className="gep-lens-add-labels">{labels.map((label,i)=><span key={label}>{label}
        <i>{i===0?'':i===4?'=':'+'}</i></span>)}</div>
      {ranks.map(i=><button key={i} type="button" className="gep-lens-term"
        aria-label={'Input channel '+(i+1)+', '+decimals(input[i],3)}
        aria-pressed={i===selected} onClick={()=>p.jump(0,.10+.84*(i+.5)/8)}>
        {values.map((row,j)=>{
          const v=row[i]
          const amount=p.lowMotion||j<4?1:ease((at-i-.33)*1.8)
          return <span key={j}>
            <i style={{height:(41*Math.abs(v)/amplitude)+'%',bottom:v>0?'50%':'auto',
              top:v<0?'50%':'auto',background:v>=0?color.cyan:color.orange,opacity:v===0?0:.26+.74*amount}}/>
            {j<4&&!p.lowMotion&&selected===i&&p.running&&<i className="gep-lens-flash"
              style={{top:(50+100*(4-j)*ease((at-i)*1.26))+'%',opacity:Math.sin((at-i)*Math.PI)**2,
                background:v>=0?color.cyan:color.orange}}/>}
          </span>
        })}
      </button>)}
    </div>
    <p className="gep-lens-formula" aria-label={'Input channel '+(selected+1)}>
      {rows.map((r,i)=><span key={i} style={{color:r[selected]<0?color.orange:color.cyan}}>
        {i?sign(r[selected]):decimals(r[selected])}
      </span>)}
      <span>≈</span><b>{decimals(input[selected])}</b>
    </p>
  </div>
}

function Transformer({trace:t,player:p,head,choose,block}) {
  const weights=t.blocks[block].attention[head]
  const source=peak(weights)
  return <div className="gep-lens-backbone">
    <div className="gep-lens-stack">
      <span/>{ranks.slice(0,t.layers).map(i=><span key={i}>Block {i+1}</span>)}
      {t.blocks.map((b,i)=><React.Fragment key={i}>
        {b.layer===1&&<span className="gep-lens-pass">Pass {b.pass}</span>}
        <button type="button" onClick={()=>p.jump(1,(i+.62)/t.blocks.length)}
          aria-pressed={i===block} aria-label={'Pass '+b.pass+', block '+b.layer}>
          <MiniBoard weights={b.attention[head]} highlight={t.focus}/>
        </button>
      </React.Fragment>)}
    </div>
    <div className="gep-lens-pick-head">
      {t.heads<=6?<div role="group" aria-label="Attention head">Head
        {ranks.slice(0,t.heads).map(i=><button type="button" key={i} aria-pressed={i===head}
          aria-label={'Head '+(i+1)} onClick={()=>choose(i)}>{i+1}</button>)}
      </div>:<div className="gep-lens-many-heads">
        <button type="button" aria-label="Previous head" onClick={()=>choose((head+t.heads-1)%t.heads)}>‹</button>
        <label className="gep-lens-selector">
          <select aria-label="Attention head" value={head} onChange={e=>choose(+e.target.value)}>
            {Array.from({length:t.heads},(_,i)=><option key={i} value={i}>Head {i+1}</option>)}
          </select>
          <svg aria-hidden="true" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.8"><path d="m3 6 5 5 5-5"/></svg>
        </label>
        <button type="button" aria-label="Next head" onClick={()=>choose((head+1)%t.heads)}>›</button>
      </div>}
      <span><b>{percentage(weights[source])}</b> on {sq(source)}</span>
    </div>
  </div>
}

// Only the first six final candidates have the two 32-D projections and both
// reads in the trace. The policy stage still ranks every legal model move.
function MovePicker({trace:t,chosen,choose}){
  const moves=t.moves.filter(m=>m.q&&m.k&&m.first&&m.second)
  return <label className="gep-lens-selector">Move
    <select aria-label="Inspect move" value={chosen} onChange={e=>choose(+e.target.value)}>
      {moves.map((m,i)=><option key={m.uci} value={i}>{m.san}</option>)}
    </select>
    <svg aria-hidden="true" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.8"><path d="m3 6 5 5 5-5"/></svg>
  </label>
}

function Product({move,player:p}) {
  const {q,k}=move
  const product=q.map((v,i)=>v*k[i])
  const extent=Math.max(...q.map(Math.abs),...k.map(Math.abs),.0001)
  const high=Math.max(...product.map(Math.abs),.0001)
  const count=clamp((p.fraction-.11)/.75)*32
  const select=Math.min(31,Math.floor(count))
  const partial=product.slice(0,select+1).reduce((n,v)=>n+v,0)/Math.sqrt(32)
  const endpoint=[sq(move.from),sq(move.to),'×']
  const shown=[q,k,product]
  return <div className="gep-lens-score">
    <div className="gep-lens-pair">
      <div className="gep-lens-pair-labels">{endpoint.map((item,i)=><span key={i}>{item}</span>)}</div>
      <div className="gep-lens-pairs">
        {q.map((_,i)=><span key={i} className="gep-lens-factor" data-on={i===select||undefined}>
          {shown.map((row,j)=>{
            const value=row[i]
            const factor=41/(j===2?high:extent)
            const bright=j!==2||p.lowMotion||i<=select
            return <span key={j}><i style={{height:factor*Math.abs(value)+'%',
              top:value<0?'50%':'auto',bottom:value>=0?'50%':'auto',opacity:value===0?0:bright?1:.35,
              background:[color.gold,color.blue,value>=0?color.cyan:color.orange][j]}}/></span>
          })}
        </span>)}
        <input type="range" min="1" max="32" step="1" value={select+1}
          aria-label="Projection pair"
          aria-valuetext={'Pair '+(select+1)+', product '+decimals(product[select],3)}
          onPointerDown={p.pause}
          onChange={e=>p.jump(2,.11+.75*(+e.target.value-.5)/32)}/>
      </div>
    </div>
    <p className="gep-lens-formula"><span style={{color:color.gold}}>{decimals(q[select],3)}</span>
      <span>×</span><span style={{color:color.blue}}>{decimals(k[select],3)}</span>
      <span>≈</span><b style={{color:product[select]>=0?color.cyan:color.orange}}>{decimals(product[select],3)}</b>
    </p>
    <p className="gep-lens-sum">
      {select===0?'First product':'Sum of '+(select+1)+' products'}
      <span>÷ √32</span> ≈ <b>{decimals(select===31?move.direct:partial,3)}</b>
    </p>
  </div>
}

function Reads({trace:t,move,player:p,query,round,slot,showRead,showSlot}) {
  const cross=p.lowMotion?1:ease((p.fraction-.28)*4.3)
  const seconds=move.second[query]
  const slotMass=seconds.slice(64).reduce((n,v)=>n+v,0)
  return <div className="gep-lens-echo">
    <div className="gep-lens-read-grid">
      <span/><span>First read</span><span>Exchange</span><span>Second read</span><span>Slots</span>
      {[0,1].map(j=><React.Fragment key={j}>
        <span className="gep-lens-pass">Query {'AB'[j]}</span>
        <button type="button" onClick={()=>showRead(j,0)}
          aria-label={'Query '+'AB'[j]+', first read'} aria-pressed={slot===null&&query===j&&round===0}>
          <MiniBoard weights={move.first[j]}/>
        </button>
        <span/>
        <button type="button" onClick={()=>showRead(j,1)}
          aria-label={'Query '+'AB'[j]+', second read'} aria-pressed={slot===null&&query===j&&round===1}>
          <MiniBoard weights={move.second[j]}/>
        </button>
        <div className="gep-lens-slot-grid">
          {ranks.slice(0,t.slots).map(i=><button type="button"
            aria-label={'Query '+'AB'[j]+', inspect summary '+(i+1)}
            data-bright={move.second[j][i+64]>.42||undefined} aria-pressed={query===j&&slot===i}
            onClick={()=>showSlot(j,i)} key={i} style={{'--slot':heat(move.second[j][i+64])}}>{i+1}</button>)}
        </div>
      </React.Fragment>)}
      <svg className="gep-lens-bridges" viewBox="0 0 100 200" preserveAspectRatio="none" aria-hidden="true">
        {[0,1].map(i=>{
          const y=i?150:50
          const prog=50+(100*(3-2*cross)*cross*cross)
          return <g key={i} stroke={i?color.gold:color.cyan} strokeWidth="2" fill="none">
            <path d={'M2 '+y+' H98'} strokeOpacity=".4" vectorEffect="non-scaling-stroke"/>
            <path d={'M2 '+y+' C34 '+y+' 66 '+(200-y)+' 98 '+(200-y)}
              strokeOpacity={.25+.75*cross} vectorEffect="non-scaling-stroke"/>
            {cross>0&&cross<1&&<circle cx={2+cross*96} cy={i?200-prog:prog} r="3"
              fill={color.cream}/>}
          </g>
        })}
      </svg>
    </div>
    <div className="gep-lens-read-note">
      {slot===null?<span>Query {'AB'[query]} puts <b>{percentage(slotMass)}</b> on slots in read two.</span>:
        <span>Slot {slot+1} gets <b>{percentage(Math.max(...t.slotReads[query][slot]))}</b> from <b>{sq(peak(t.slotReads[query][slot]))}</b>.</span>}
      <span>Adjustment <b>{sign(move.delta,3)}</b></span>
    </div>
  </div>
}

// Compare the ranks of the strongest final choices with their original ranks.
// Keep the direct leader even when it dropped out of the displayed top five.
function ranking(moves) {
  const initial=[...moves].sort((a,b)=>b.direct-a.direct)
  const final=moves.slice(0,5)
  if(!final.includes(initial[0]))final.push(initial[0])
  const order=[...final].sort((a,b)=>initial.indexOf(a)-initial.indexOf(b))
  return {order,initial,final}
}

function Decision({trace:t,player:p,inspect,display,rank}) {
  const {order,initial,final}=rank
  const flow=p.lowMotion?1:ease(p.fraction*2.45)
  const widen=p.lowMotion?1:ease((p.fraction-.18)*2.1)
  return <div className="gep-lens-policy">
    <div className="gep-lens-policy-labels"><span>Direct</span><span>Final</span><span>Policy</span></div>
    <div className="gep-lens-ranks-grid" style={{'--moves':final.length}}>
      <div>{order.map(m=><div key={m.uci} data-highlight={m===display||undefined}>
        <i>{initial.indexOf(m)+1}.</i> {m.san}
      </div>)}</div>
      <svg aria-hidden="true" preserveAspectRatio="none" viewBox={'0 0 100 '+final.length*10}>
        {order.map((m,j)=>{
          const a=j*10+5, b=final.indexOf(m)*10+5
          const emphasis=m===display
          return <path key={m.uci} d={'M0 '+a+' C48 '+a+' 52 '+b+' 100 '+b} pathLength="1"
            strokeDasharray="1 1" strokeDashoffset={1-flow} strokeWidth={emphasis?2.5:1.65}
            stroke={emphasis?color.gold:a<b?color.orange:a===b?'#6386a4':color.cyan}
            fill="none" vectorEffect="non-scaling-stroke"/>
        })}
      </svg>
      <div>{final.map(m=><button type="button" key={m.uci} data-highlight={m===display||undefined}
        aria-label={m.san+', final score '+decimals(m.logit,3)+', '+percentage(m.p)}
        aria-pressed={m===display} onClick={()=>inspect(m)}>
          <span><i>{t.moves.indexOf(m)+1}.</i> {m.san}</span>
          <span><i style={{width:100*m.p*widen+'%'}}/></span>
          <span>{percentage(m.p)}</span>
      </button>)}</div>
    </div>
    <p className="gep-lens-formula"><b>{display.san}</b>
      <span>{decimals(display.direct,3)}</span>
      <span style={{color:display.delta<0?color.orange:color.cyan}}>{sign(display.delta,3)}</span>
      <span>≈</span><b>{decimals(display.logit,3)}</b>
    </p>
  </div>
}

// Keep animation state local. The game board only needs the current source,
// destination and map, at about 10 Hz or whenever the inspected step changes.
// A parent may pass an inline callback, so its identity never drives playback.
export function useBoardFrame({onFrame,active,trace:t,player:p,move,weights,peek,block,head,query,round,slot}) {
  const send=useRef(onFrame)
  const previous=useRef(null)
  const enabled=p.compact&&active&&typeof onFrame==='function'
  useEffect(()=>{send.current=onFrame},[onFrame])
  useEffect(()=>{
    if(!enabled)return
    return ()=>{
      previous.current=null
      send.current?.(null)
    }
  },[enabled])
  const {chapter,fraction,time,playing,running,lowMotion}=p
  const ended=time>=length
  useEffect(()=>{
    if(!enabled)return
    const key=[chapter,move.uci,chapter===1?[block,head]:chapter===3?[query,round,slot]:null,
      ended,playing,running,lowMotion].join('|')
    const last=previous.current
    if(last?.key===key&&last.time===time)return
    const publish=()=>{
      previous.current={key,time,now:performance.now()}
      const {uci,san,from,to,p}=move
      send.current?.({
        fen:t.fen,chapter,phase:fraction,ended,playing,running,started:time>0,reducedMotion:lowMotion,
        focus:t.focus,from,to,move:{uci,san,from,to,p},
        // A second read also has four slots. Never redistribute their mass.
        weights:weights?.slice(0,64)??null,peak:peek!=null&&peek<64?peek:null,
        block:chapter===1?block:null,head:chapter===1?head:null,
        query:chapter===3?query:null,round:chapter===3?round:null,slot:chapter===3?slot:null
      })
    }
    const delay=last?.key===key?96-(performance.now()-last.now):0
    if(delay<=0)publish()
    else if(!running){
      const timer=setTimeout(publish,delay)
      return ()=>clearTimeout(timer)
    }
  },[enabled,t.fen,t.focus,chapter,fraction,time,playing,running,lowMotion,ended,move,weights,peek,block,head,query,round,slot])
}

function Player({trace:t,name,active,compact,onFrame,finish}){
  const host=useRef(null)
  const p=usePlayback(host,active,compact,finish)
  const [head,setHead]=useState(0)
  const [chosen,setChosen]=useState(0)
  const [display,setDisplay]=useState(0)
  const [probe,setProbe]=useState(null)
  const [expanded,setExpanded]=useState(false)
  const rank=useMemo(()=>ranking(t.moves),[t])
  useEffect(()=>{setExpanded(false);setProbe(null)},[p.chapter])
  useEffect(()=>{
    if(!p.playing)return
    setExpanded(false)
    setProbe(null)
    setDisplay(0)
  },[p.playing])
  const {chapter, fraction}=p
  const current=t.moves[chapter===4?display:chapter<2?0:chosen]
  const blockAt=Math.min(t.blocks.length-.001,fraction*t.blocks.length)
  const block=Math.floor(blockAt)
  const query=probe?.query??(fraction<.2||(fraction>=.51&&fraction<.75)?0:1)
  const slot=probe?.slot??null
  const round=probe?.round??(fraction<.51?0:1)
  const attention=t.blocks[block].attention[head]
  const reads=slot===null?current[round?'second':'first']?.[query]:t.slotReads[query][slot]
  const weights=chapter===1?attention:chapter===3?reads:null
  const peek=weights?peak(weights):null
  useBoardFrame({onFrame,active,trace:t,player:p,move:current,weights,peek,block,head,query,round,slot})
  const readTarget=peek>=64?'slot '+(peek-63):sq(peek??0)
  const src=sq(t.focus)
  const first=t.moves[0]
  const title=['Square embeddings','Self-attention','Direct move score','Query exchange','Move probabilities']
  const source=t.turn==='b'?src+', encoded as '+sq(t.focus^56)+' for Black':src
  const note=[
    'Each column sums four learned inputs for '+source+'. The chart shows 8 of '+t.width+' values.',
    'Brightness shows the attention weights for '+src+' in head '+(head+1)+' of '+t.heads+'. Both passes use the same four blocks.',
    'The model multiplies 32 pairs of values from '+sq(current.from)+' and '+sq(current.to)+'. Their sum divided by √32 gives '+decimals(current.direct,3)+'.',
    'Two queries for '+current.san+' each read 64 squares. They exchange information and read again with four shared summary slots.',
    t.moves.length===1?'The only available move, '+first.san+', gets 100% of the probability.':
      (rank.initial[0]!==first?'The adjustment changes the top move from '+rank.initial[0].san+' to '+first.san+'. ':'')+
      'After softmax, '+first.san+' ranks first among '+t.moves.length+' moves with '+percentage(first.p)+' probability.'
  ]
  const read=[
    <><span style={{color:color.cyan}}>Positive values</span> · <span style={{color:color.orange}}>Negative values</span></>,
    <>Pass {t.blocks[block].pass}, block {t.blocks[block].layer} · Peak weight on <b>{sq(peak(attention))}</b></>,
    <><span style={{color:color.gold}}>From {sq(current.from)}</span> → <span style={{color:color.blue}}>To {sq(current.to)}</span></>,
    <>{slot===null?'Query '+'AB'[query]+', read '+(round+1):'Slot '+(slot+1)} · {readTarget} at <b>{weights&&percentage(weights[peek])}</b></>,
    <><b>{current.san}</b> · Policy probability {percentage(current.p)}</>
  ]
  const choose=index=>{p.pause();setChosen(index);setProbe(null)}
  const showRead=(query,round)=>{p.pause();setProbe({query,round})}
  const showSlot=(query,slot)=>{p.pause();setProbe({query,round:1,slot})}
  const Heading=compact?'h3':'h2'
  return <section ref={host} tabIndex="0" aria-label={(name||modelNames[t.size]||t.size)+' forward pass'}
      className={'gep-lens'+(compact?' gep-lens-compact':'')} data-stage={chapter} data-playing={p.running||undefined}
      onKeyDown={p.keyDown}>
    <div className="gep-lens-scene">
      {!compact&&(chapter===0||chapter===2)&&<Channels key={chapter+'-'+current.uci}
        host={host} trace={t} player={p} move={current}/>}
      {!compact&&<DiagramBoard trace={t} player={p} move={current} weights={weights} flow={blockAt-block}
        read={read[chapter]} peek={peek} expanded={expanded}
        expand={()=>{p.pause();setExpanded(!expanded)}}/>}
      <div className="gep-lens-lesson" data-expanded={expanded||undefined}>
        <div className="gep-lens-script">
          <div className="gep-lens-heading">
            <Heading>{title[chapter]}</Heading>
            {(chapter===2||chapter===3)&&<MovePicker trace={t} chosen={chosen} choose={choose}/>}
          </div>
          <p>{note[chapter]}</p>
        </div>
        <div className="gep-lens-panel" key={chapter}>
          {chapter===0&&<Embeddings trace={t} player={p}/>}
          {chapter===1&&<Transformer trace={t} player={p} head={head} choose={i=>{p.pause();setHead(i)}} block={block}/>}
          {chapter===2&&<Product move={current} player={p}/>}
          {chapter===3&&<Reads trace={t} move={current} player={p} slot={slot} query={query} round={round}
            showRead={showRead} showSlot={showSlot}/>}
          {chapter===4&&<Decision trace={t} player={p} display={current} rank={rank}
            inspect={m=>{p.pause();setDisplay(t.moves.indexOf(m))}}/>}
        </div>
      </div>
    </div>
    <Transport player={p}/>
  </section>
}

export default function Lens({trace,fen,name,compact=false,active=true,onFrame,finish}){
  if(!trace?.moves?.length)return null
  // A different position or checkpoint starts a fresh, independent playhead.
  // Polling the same trace while training must leave the playhead alone.
  return <Player key={[name,trace.size,trace.fen||fen,trace.moves[0].logit,compact].join('|')}
    trace={trace} name={name} compact={compact} active={active} onFrame={onFrame} finish={finish}/>
}

// Follow a square into its particular row. Measure only on resize, since
// board and matrix sizes depend on typography and available horizontal space.
function Channels({host,trace:t,move,player:p}) {
  const [tracks,setTracks]=useState([])
  const direct=p.chapter===2
  useEffect(()=>{
    const root=host.current
    const frame=root.querySelector('.gep-lens-scene')
    const board=root.querySelector('.gep-lens-squares')
    const labels=root.querySelectorAll(direct?'.gep-lens-pair-labels span':'.gep-lens-add-labels span')
    const recalculate=()=>{
      const bounds=frame.getBoundingClientRect()
      const box=board.getBoundingClientRect()
      if(bounds.width<=750){setTracks([]);return}
      setTracks((direct?[move.from,move.to]:[t.focus]).map((square,i)=>{
        const v=labels[i].getBoundingClientRect()
        const x=box.left-bounds.left+(square%8+1)*box.width/8
        const sameRank=(move.from>>3)===(move.to>>3)
        const lane=direct&&sameRank&&i===0 ? .11 : .89
        const y=box.top-bounds.top+(7+lane-(square>>3))*box.height/8
        const exit=box.right-bounds.left
        const target=v.left-bounds.left-11
        const level=v.top+v.height/2-bounds.top
        const mid=(exit+target)/2
        return {path:'M'+x+' '+y+' H'+exit+' C'+mid+' '+y+' '+mid+' '+level+' '+target+' '+level,
          target, level, tint:i?color.blue:color.gold}
      }))
    }
    const observer=new ResizeObserver(recalculate)
    observer.observe(frame)
    observer.observe(board)
    observer.observe(labels[0])
    recalculate()
    return ()=>observer.disconnect()
  },[direct,host,t.focus,move.from,move.to])
  return <svg className="gep-lens-channels" aria-hidden="true">
    {tracks.map(({path,tint,target,level},i)=>{
      const traveled=p.lowMotion?1:ease(p.fraction*4.2-.14*i)
      return <g key={i} fill="none">
        <path d={path} stroke={color.ink} strokeWidth="3.2" opacity=".58"
          pathLength="1" strokeDasharray="1" strokeDashoffset={1-traveled}/>
        <path d={path} stroke={tint} strokeWidth="1.35" opacity=".85"
          pathLength="1" strokeDasharray="1" strokeDashoffset={1-traveled}/>
        {!p.lowMotion&&traveled<1&&<path d={path} stroke={color.cream} strokeWidth="4"
          pathLength="1" strokeDasharray=".024 1" strokeDashoffset={.024-traveled} strokeLinecap="round"/>}
        <path d={'M'+(target-4)+' '+(level-4)+' l5 4 -5 4'} stroke={tint}
          strokeWidth="1.4" opacity={ease((traveled-.84)*6.25)}/>
      </g>
    })}
  </svg>
}
