import React,{useId,useLayoutEffect,useRef,useState} from 'react'
import './monitor.css'

const fmt=n=>n.toLocaleString('en-US')
const clip=(n,min,max)=>Math.max(min,Math.min(max,n))
const mid=([l,h])=>(l+h)/2
const pct=n=>n.toFixed(2)+'%'
const signed=(n,d)=>(n<0?'−':n>0?'+':'')+Math.abs(n).toFixed(d)
const range=([l,h],f)=>l===h?f(l):f(l)+'–'+f(h)
const raw=x=>({score:[x,x]})
const asPercent=result=>({
 score:result.score.map(v=>100*v),
 ci:result.ci?.map(v=>100*v)
})

function panelsFor(rows,suite,panels){
 const n=panels.puzzles.n-panels.puzzles.l1
 const match=(title,test,read)=>({title,test,mode:'match',pts:rows.map(r=>asPercent(read(r)))})
 const solved=(title,test,total,read)=>({title,test,total,mode:'count',pts:rows.map(r=>raw(read(r)))})
 return [
   match('vs Pawn','games',r=>r.games[suite].pawn),
   match('vs L1-long','games',r=>r.games[suite].l1),
   {title:'Policy error (KL)',test:'loss',mode:'loss',pts:rows.map(r=>raw(r.kl))},
   solved('Puzzle lines','puzzles&length=puzzles',panels.puzzles.n,r=>r.puzzles),
   solved('Four or more moves','puzzles&length=puzzles_four_plus',panels.puzzles_four_plus.n,r=>r.splits.puzzles_four_plus),
   solved('Puzzles L1-long missed','puzzles&length=missed',n,r=>r.recoveryCount),
   match('Stockfish · 64 nodes','engine',r=>r.stockfish[64]),
   match('Stockfish · 1,024 nodes','engine',r=>r.stockfish[1024]),
   solved('Winning endings','endings',panels.wins.n,r=>r.wins)
 ]
}

function reading(mode,score){
 if(mode==='match')return range(score,n=>n.toFixed(2))+'%'
 return mode==='count'?fmt(score[0]):score[0].toFixed(4)
}

function tickRange(points,mode){
 const [low,high]=[Math.min,Math.max].map(f=>f(...points.flatMap(r=>r.ci||r.score)))
 const d=Math.max(high-low,mode==='loss'?.01:mode==='count'?4:3)
 const magnitude=10**Math.floor(Math.log10(d))
 const unit=(d/magnitude>6?2:d/magnitude>2?1:.5)*magnitude
 const min=Math.max(0,Math.floor((low-.04*d)/unit)*unit)
 const max=Math.ceil((high+.04*d)/unit)*unit
 return {min,max}
}

// Common logarithmic x scale. Each vertical scale is local to its measure.
// A whisker resamples opening families. Filled ranges include unfinished games.
function MiniPlot({panel,rows,index,preview,pin}){
 const ref=useRef(null)
 const [size,setSize]=useState([340,90])
 const uid=useId().replaceAll(':','')
 useLayoutEffect(()=>{
   const o=new ResizeObserver(([e])=>{
     const {width:w,height:h}=e.contentRect
     if(w>0&&h>0)setSize([Math.floor(w),Math.floor(h)])
   })
   o.observe(ref.current)
   return ()=>o.disconnect()
 },[])
 const [w,h]=size
 const {pts,mode}=panel
 const {min,max}=tickRange(pts,mode)
 const label=x=>mode==='count'?fmt(Math.round(x)):mode==='loss'?x.toFixed(2):+x.toFixed(1)+'%'
 const x0=mode==='count'&&max>=1000?48:40
 const x1=w-17,y0=9,y1=h-20
 const x=i=>x0+(x1-x0)*Math.log(rows[i].m/rows[0].m)/Math.log(rows.at(-1).m/rows[0].m)
 const y=v=>y0+(y1-y0)*(max-v)/(max-min)
 const path=pts.map((r,i)=>(i?'L':'M')+x(i)+' '+y(mid(r.score))).join('')
 const locate=e=>{
   const current=e.clientX-ref.current.getBoundingClientRect().left
   return rows.reduce((best,_,i)=>Math.abs(current-x(i))<Math.abs(current-x(best))?i:best,0)
 }
 return <svg className="mn-plot" ref={ref} width="100%" viewBox={'0 0 '+w+' '+h} role="img"
    aria-label={rows.map((r,i)=>r.m+'M, '+reading(mode,pts[i].score)+(pts[i].ci?', 95% interval '+range(pts[i].ci,pct):'')).join('. ')}
    onPointerMove={e=>{if(e.pointerType==='mouse'||e.buttons)preview(locate(e))}}
    onPointerLeave={()=>preview(null)}
    onPointerCancel={()=>preview(null)}
    onClick={e=>pin(locate(e))}>
   <defs>
     <linearGradient id={uid} x1="0" x2="0" y1="0" y2="1">
       <stop stopColor="currentColor" stopOpacity=".24"/><stop offset="1" stopColor="currentColor" stopOpacity=".01"/>
     </linearGradient>
   </defs>
   {[max,min].map(t=><g key={t}>
     <path d={'M'+x0+' '+y(t)+'H'+x1} stroke="var(--mn-grid)"/>
     <text x={x0-12} y={y(t)+4} textAnchor="end">{label(t)}</text>
   </g>)}
   <path d={'M'+x0+' '+(y0+y1)/2+'H'+x1} stroke="var(--mn-grid)" strokeDasharray="2 4"/>
   <path fill={'url(#'+uid+')'} d={path+'V'+y1+'H'+x0+'Z'}/>
   <path stroke="currentColor" fill="none" strokeWidth="2.2" d={path}/>
   {pts.map(({score,ci},i)=>{
     const active=i===index,m=y(mid(score))
     return <g transform={'translate('+x(i)+' 0)'} key={rows[i].m} className={active?'mn-now':''}>
       <path stroke={active?'var(--mn-cross)':'var(--mn-grid)'} d={'M0 '+y0+'V'+y1}/>
       {ci&&<path stroke="currentColor" strokeWidth="1.4" d={'M-5 '+y(ci[0])+'h10 M0 '+y(ci[0])+'V'+y(ci[1])+' M-5 '+y(ci[1])+'h10'}/>}
       <circle cy={m} r={active?4.3:3.1} fill={active?'var(--mn-cross)':'var(--mn-base)'} stroke={active?'var(--mn-base)':'currentColor'} strokeWidth="1.65"/>
       <text x="0" y={h-3} textAnchor="middle">{rows[i].m}M</text>
     </g>
   })}
 </svg>
}

function Room({panel,index,suite,rows,preview,pin}){
 const {pts,mode,total,title,test}=panel
 const {score,ci}=pts[index],origin=pts[0].score
 const delta=[score[0]-origin[1],score[1]-origin[0]]
 const color=delta[0]>0?1:delta[1]<0?-1:0
 const direction=mode==='loss'?-color:color
 const d=v=>signed(v,mode==='count'?0:mode==='loss'?4:2)
 const difference=(delta[0]===delta[1]?d(delta[0]):d(delta[0])+' to '+d(delta[1]))+(mode==='match'?' pp':'')
 const href=test==='loss'?'#scale':'#results?test='+test+'&budget='+rows[index].m+(test==='games'?'&suite='+suite:'')
 return <figure className="mn-pane" data-type={mode}>
   <figcaption><a href={href}>{title} <span aria-hidden="true">↗</span></a>
     {index===0?<span className="mn-diff">Baseline</span>:<span className="mn-diff" data-change={direction}>{difference}</span>}
   </figcaption>
   <div className="mn-reading">
     <strong className={score[0]!==score[1]?'mn-range':''}>{reading(mode,score)}</strong>
     <span>{ci?<>95% CI {range(ci,x=>x.toFixed(1))}%</>:total?'of '+fmt(total):'Lower is closer'}</span>
   </div>
   <MiniPlot {...{panel,rows,index,preview,pin}}/>
 </figure>
}

export default function Monitor({rows,selected,select,suite,change,suites,panels}){
 const [hover,preview]=useState(null)
 const index=clip(hover??rows.findIndex(r=>r.m===selected),0,rows.length-1)
 const charts=panelsFor(rows,suite,panels)
 const pin=i=>{preview(null);select(rows[i].m)}
 const move=e=>{
   const dest={ArrowLeft:index-1,ArrowRight:index+1,Home:0,End:rows.length-1}[e.key]
   if(dest===undefined)return
   e.preventDefault()
   const i=clip(dest,0,rows.length-1)
   pin(i)
   e.currentTarget.querySelectorAll('button')[i].focus()
 }
 return <section className="mn" aria-label="Book results overview">
   <div className="mn-bar">
     <h1>Book<span className="sr-only"> results</span></h1>
     <div className="mn-tabs" role="group" aria-label="Book training positions" onKeyDown={move}>
       {rows.map(({m},i)=><button type="button" key={m} aria-pressed={i===index} onClick={()=>pin(i)}>{m}M</button>)}
     </div>
     <div className="mn-options">
       <span>Change from 10M</span>
       <select aria-label="Openings against Pawn and L1-long" value={suite} onChange={e=>change(e.target.value)}>
         {Object.entries(suites).map(([key,[name,n]])=><option key={key} value={key}>{name} · {2*n} games</option>)}
       </select>
     </div>
   </div>
   <div className="mn-wall">
     {charts.map(panel=><Room key={panel.title} {...{panel,index,rows,suite,preview,pin}}/>)}
   </div>
   <div className="mn-note">
     <p>Move over a plot or tap a checkpoint to compare all nine measures. Training positions use a log scale.</p>
     <details>
       <summary>Test details</summary>
       <div>
         <p>Each checkpoint has 982,214 parameters and uses seed 6411. The first two plots use the selected openings. Stockfish 19 always searches from the same 320 policy openings.</p>
         <p>Each opening is played from both sides. A draw scores half. The whiskers show 95% confidence intervals from resampling opening families. Score ranges cover games still undecided at the move limit. The line joins the midpoints of the ranges. Changes in game scores use percentage points (pp).</p>
         <p>A puzzle requires the full line. The L1-long subset counts the puzzles Book solved among the {fmt(panels.puzzles.n-panels.puzzles.l1)} that L1-long missed. Endings count how many theoretical wins Book converted.</p>
         <p>Policy KL measures how closely Book reproduces the 80% teacher and 20% archive distribution on 8,192 development positions. A decrease means closer agreement.</p>
       </div>
     </details>
   </div>
 </section>
}
