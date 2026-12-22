import React,{useState,useLayoutEffect,useRef} from 'react'
import {canTrace} from './chess-client.js'
import Monitor from './Monitor.jsx'
import Progression from './Progression.jsx'
import './benchmarks.css'

const pageTypes={overview:'Overview',progress:'Progression',games:'Games',puzzles:'Puzzles',endings:'Endgames',engine:'Stockfish'}
const suites={
  extra:['Policy openings',320,'Each start comes from a different four-ply family.'],
  realistic:['Realistic',128,'Named openings from 63 four-ply families.'],
  balanced:['Balanced',128,'Named openings within 25 centipawns of equal, from 48 families.'],
  chaotic:['Chaotic',128,'Unusual starts from 128 different families.'],
  original:['Forecast set',96,'The original development set used to check the forecasts.']
}
const lengths={puzzles:'All puzzles',puzzles_1:'One move',puzzles_2:'Two moves',puzzles_3:'Three moves',puzzles_four_plus:'Four or more moves',missed:'Missed by L1-long',solved:'Solved by L1-long'}
const first='#164eb8',second='#a3420b'
const number=n=>n.toLocaleString('en-US')
const value=(x,d=2)=>(100*x).toFixed(d)
const bounds=([lo,hi],d=2)=>value(lo,d)+(lo===hi?'':'–'+value(hi,d))+'%'
const proportion=(r,n)=>({score:[r/n,r/n],r,n})
const center=r=>(r.score[0]+r.score[1])/2
const count=r=>r.wins+r.draws+r.losses+r.incomplete

function combined(data){
  const {rows}=data.bookResults
  const e=data.pretrain?.evaluation
  if(!e)return rows
  const games=Object.fromEntries(Object.entries(e.sets).map(([key,s])=>{
    const values={}
    for(const k of ['pawn','l1','direct']){
      if(s[k])values[k]={score:s[k],ci:k==='direct'?s.interval:s.ci?.[k],...s.totals?.[k]}
    }
    return [key,values]
  }))
  return [...rows,{...e,m:180,games}]
}

function solved(r,subset){
  if(subset==='missed')return r.recoveryCount
  if(subset==='solved')return r.puzzles-r.recoveryCount
  return subset==='puzzles'?r.puzzles:r.splits[subset]
}

function series(mode,suite,length,panels){
  if(mode==='games')return [
    {label:'vs Pawn',color:first,pick:r=>r.games[suite].pawn},
    {label:'vs L1-long',color:second,pick:r=>r.games[suite].l1}
  ]
  if(mode==='engine')return [
    {label:'64 nodes',color:first,pick:r=>r.stockfish?.[64]},
    {label:'1,024 nodes',color:second,pick:r=>r.stockfish?.[1024]}
  ]
  if(mode==='puzzles')return [
    {label:'Lines solved',color:first,pick:r=>proportion(solved(r,length),panels[length].n)}
  ]
  return [
    {label:'Wins converted',color:first,pick:r=>proportion(r.wins,256)},
    {label:'Draws held',color:second,pick:r=>proportion(r.draws,256)}
  ]
}

function Chart({rows,lines,mode,selected,select,reference}){
  const host=useRef(null)
  const [w,setWidth]=useState(650)
  useLayoutEffect(()=>{
    const observer=new ResizeObserver(([entry])=>{if(entry.contentRect.width)setWidth(Math.floor(entry.contentRect.width))})
    observer.observe(host.current)
    return ()=>observer.disconnect()
  },[])
  const small=w<420
  const h=small?247:300
  const x0=small?44:57,x1=w-(small?20:30),y0=18,y1=h-18
  const plot=lines.map(line=>({...line,points:rows.map(row=>line.pick(row))}))
  const values=plot.flatMap(line=>line.points.flatMap(r=>r?.ci||r?.score||[])).filter(Number.isFinite)
  const match=['engine','games'].includes(mode)
  const rivals=['pawn','l1'].filter(k=>Number.isFinite(reference?.[k]))
  const vals=[...values,...rivals.map(k=>reference[k]/reference.n)]
  const stride=match?(mode==='engine'?15:10):mode==='endings'?5:Math.max(1,Math.ceil(25*(Math.max(...vals)-Math.min(...vals))))
  const lower=Math.max(0,Math.floor((100*Math.min(...vals)-.6)/stride)*stride)
  const upper=Math.min(100,Math.ceil((100*Math.max(...vals)+.6)/stride)*stride)
  const ticks=[lower]
  for(let t=lower+stride;t<upper;t+=stride)if(upper-t>=stride/2)ticks.push(t)
  ticks.push(upper)
  const y=v=>y1-(y1-y0)*(100*v-lower)/(upper-lower)
  const x=i=>x0+(x1-x0)*Math.log(rows[i].m/rows[0].m)/Math.log(rows.at(-1).m/rows[0].m)
  function locate(e){
    const u=e.clientX-host.current.getBoundingClientRect().left
    const i=rows.reduce((best,_,j)=>Math.abs(u-x(j))<Math.abs(u-x(best))?j:best,0)
    select(rows[i].m)
  }
  return <figure className="bm-figure" ref={host}>
    <div className="bm-key">
      {lines.map((l,i)=><span key={l.label} style={{color:l.color}}>
        <i className={i?'bm-second':''}/>{l.label}</span>)}
      {match&&<span>95% intervals</span>}
    </div>
    <svg aria-label="Checkpoint scores" role="img" width="100%" height={h} viewBox={'0 0 '+w+' '+h}
      onPointerDown={locate} onPointerMove={e=>{if(e.buttons)locate(e)}}>
      <title>Book by training budget</title>
      <desc>{rows.map(r=>r.m+' million. '+lines.map(l=>l.label+' '+(l.pick(r)?bounds(l.pick(r).score):'missing')).join(', ')).join('. ')}</desc>
      {ticks.map(t=><g key={t}>
        <text x={x0-14} y={y(t/100)+4} textAnchor="end">{t}%</text>
        <path stroke={match&&t===50?'#8f9ba9':'var(--rule)'} strokeDasharray={match&&t===50?'5 4':null}
          d={'M'+x0+' '+y(t/100)+'H'+x1}/>
      </g>)}
      {rivals.map(k=><path key={k} d={'M'+x0+' '+y(reference[k]/reference.n)+'H'+x1}
        stroke="#698297" strokeDasharray="4 6"/>)}
      {rows.map((r,i)=><path key={r.m} stroke={r.m===selected?'#96aabd':'#dfe6eb'}
        d={'M'+x(i)+' '+y0+'V'+y1}/>)}
      {plot.map(({points,color,label},k)=><g key={label} stroke={color} fill="none" strokeWidth="2.4">
        <polyline points={points.map((r,i)=>r?x(i)+','+y(center(r)):'').join(' ')}/>
        {points.map((r,i)=>r&&<g key={i} transform={'translate('+x(i)+' 0)'}>
          {r.ci&&<path strokeWidth="1.4" d={'M-6 '+y(r.ci[0])+'h12 M0 '+y(r.ci[0])+'V'+y(r.ci[1])+' M-6 '+y(r.ci[1])+'h12'}/>}
          {k?<rect x="-4" y={y(center(r))-4} width="8" height="8" fill={selected===rows[i].m?color:'var(--bg)'}/>:
            <circle cy={y(center(r))} r="5" fill={selected===rows[i].m?color:'var(--bg)'}/>}
        </g>)}
      </g>)}
    </svg>
    <div className="bm-marks" role="group" aria-label="Inspect Book checkpoint">
      {rows.map((r,i)=><button key={r.m} aria-pressed={r.m===selected} style={{left:x(i)}}
          onClick={()=>select(r.m)}>{r.m}M</button>)}
    </div>
    <figcaption>Training positions, log scale{rivals.length===1?' · Dashed line shows Pawn':reference?' · Dashed lines show Pawn and L1-long':''}</figcaption>
  </figure>
}

function Wdl({r}){
  if(!r)return null
  return <>
    {Number.isFinite(count(r))&&<p>{number(r.wins)} wins · {number(r.draws)} draws · {number(r.losses)} losses
      {r.incomplete>0?' · '+r.incomplete+' unfinished':''}</p>}
    {r.ci&&<p>95% interval {bounds(r.ci)}</p>}
  </>
}

function Scores({row,lines,mode,panels,length,suite}){
  const previous=row.m===180?60:row.m===60?30:10
  const results=row.games[suite]
  return <aside className="bm-focus" aria-live="polite">
    <h2>Book {row.m}M</h2>
    {lines.map(l=>{
      const r=l.pick(row)
      if(!r)return null
      return <div key={l.label} className="bm-detail">
        <div><strong>{l.label}</strong><b style={{color:l.color}}>{bounds(r.score)}</b></div>
        {r.n?<p>{number(r.r)} of {number(r.n)}</p>:<Wdl r={r}/>}
      </div>
    })}
    {mode==='games'&&results.direct&&<div className="bm-direct"><strong>vs Book {previous}M</strong>
      <strong>{bounds(results.direct.score)}</strong></div>}
    {mode==='puzzles'&&<div className="bm-summary">
      {['l1','pawn'].filter(k=>Number.isFinite(panels[length][k])).map(k=><div key={k}><strong>{k==='l1'?'L1-long':'Pawn'}</strong>
        <span>{number(panels[length][k])} · {value(panels[length][k]/panels[length].n)}%</span></div>)}
      {length==='missed'&&row.m===180&&<p><a href="#overview?puzzle=AF0s7">Try a mate in four Book solved →</a></p>}
      {length==='puzzles'&&Number.isFinite(row.recoveryCount)&&
        <p>Book solved <a href={'#results?test=puzzles&length=missed&budget='+row.m}>{number(row.recoveryCount)} of the {number(panels.missed.n)} lines L1-long missed</a>.</p>}
    </div>}
    {mode==='endings'&&<p>From the same 256 winning positions Pawn converted {panels.wins.pawn} and L1-long converted {panels.wins.l1}. Both held all 256 draws.</p>}
    {canTrace('book'+row.m)&&<a href={'#overview?model=book'+row.m}>Play Book {row.m}M →</a>}
  </aside>
}

export default function Benchmarks({data,params}){
  const mode=Object.hasOwn(pageTypes,params.test)?params.test:'overview'
  const rows=combined(data)
  const [mark,markValue]=useState(null)
  const [suite,suiteValue]=useState('extra')
  const [length,lengthValue]=useState('puzzles')
  useLayoutEffect(()=>{
    suiteValue(Object.hasOwn(suites,params.suite)?params.suite:'extra')
    lengthValue(Object.hasOwn(lengths,params.length)?params.length:'puzzles')
    markValue(Number.isFinite(+params.budget)?+params.budget:null)
  },[params])
  // A chart interaction changes the address but keeps the focus, scroll
  // position and active pointer. Browser back/forward restores all filters.
  const change=(key,next,store)=>{
    store(next)
    const q=new URLSearchParams(location.hash.split('?')[1]||'')
    q.set('test',mode)
    q.set(key,next)
    history.replaceState(history.state,'','#results?'+q)
  }
  const setMark=n=>change('budget',n,markValue)
  const setSuite=k=>change('suite',k,suiteValue)
  const setLength=k=>change('length',k,lengthValue)
  const {panels}=data.bookResults
  const row=rows.find(r=>r.m===mark)||rows.at(-1)
  const nav=<nav aria-label="Benchmark sets">
    {Object.entries(pageTypes).map(([k,label])=><a key={k} href={'#results?test='+k+(k!=='progress'&&mark?'&budget='+row.m:'')+(['games','overview'].includes(k)&&suite!=='extra'?'&suite='+suite:'')} aria-current={k===mode?'page':undefined}>{label}</a>)}
  </nav>
  if(mode==='progress')return <div className="bm">{nav}<Progression key={params.version} data={data} params={params}/></div>
  if(mode==='overview')return <div className="bm bm-terminal">{nav}
    <Monitor rows={rows} panels={panels} selected={row.m} select={setMark} suite={suite} suites={suites} change={setSuite}/>
  </div>
  const lines=series(mode,suite,length,panels)
  const [name,n,description]=suites[suite]
  const direct=row.games[suite].direct
  const match=mode==='games'||mode==='engine'
  const source=row.m===180?'v65':mode==='engine'?'v64-stockfish':mode==='games'?'v64-suites':'v64-recovery'
  const title={games:'Book against Pawn and L1-long',puzzles:'ChessBench puzzles',endings:'Winning and drawn endings',engine:'Book against Stockfish 19'}[mode]
  return <div className="bm">
    {nav}
    <div className="bm-heading">
      <h1>{title}</h1>
      {mode==='games'&&<select aria-label="Book benchmark openings" value={suite} onChange={e=>setSuite(e.target.value)}>
        {Object.entries(suites).map(([key,[name,starts]])=><option key={key} value={key}>{name} · {starts} starts</option>)}
      </select>}
      {mode==='puzzles'&&<select aria-label="Puzzle set" value={length} onChange={e=>setLength(e.target.value)}>
        {Object.entries(lengths).map(([key,label])=><option key={key} value={key}>{label}</option>)}
      </select>}
    </div>
    <p className="bm-desc">
      {mode==='games'&&<>{n*2} games per pairing, both colors. Draws count half. {description}</>}
      {mode==='engine'&&<>Only Stockfish searched. Each budget covers 640 games on the same 320 policy openings.</>}
      {mode==='puzzles'&&<>{number(panels[length].n)} puzzles{length==='missed'?' L1-long missed':length==='solved'?' L1-long solved':''}. A solve requires every move in the line. An alternative final mate also counts.</>}
      {mode==='endings'&&<>Each model played the same 256 wins and 256 draws. Higher is better for both.</>}
    </p>
    <div className="bm-main">
      <Chart mode={mode} rows={rows} lines={lines} reference={mode==='puzzles'?panels[length]:null} selected={row.m} select={setMark}/>
      <Scores row={row} lines={lines} mode={mode} panels={panels} length={length} suite={suite}/>
    </div>
    <details className="bm-more">
      <summary>All scores and test details</summary>
      <p>One training seed, 6411. Every Book model has 982,214 parameters and chooses a move in one forward pass.
        {match?' Each interval resamples opening families together. A score range gives the lower and upper bounds if any games reached the move limit.':''}
        {mode==='engine'?' These node limits are specific test conditions. A result here cannot establish a human rating.':''}
      </p>
      <div className="bm-table"><table>
        <thead><tr><th scope="col">Book</th>{lines.map(l=><th scope="col" key={l.label}>{l.label}</th>)}<th scope="col">Policy KL</th></tr></thead>
        <tbody>{rows.map(r=><tr key={r.m}>
          <th scope="row">{r.m}M</th>{lines.map(l=><td key={l.label}>{l.pick(r)?bounds(l.pick(r).score):'—'}</td>)}<td>{r.kl.toFixed(4)}</td>
        </tr>)}</tbody>
      </table></div>
      <p>Policy KL measures the gap from the 80% L1-long and 20% archive blend on 8,192 development boards. Smaller values mean closer agreement.</p>
      {mode==='games'&&direct&&<div className="bm-pair">
        <strong>{row.m}M vs {row.m===180?60:row.m===60?30:10}M · {name}</strong>
        <Wdl r={direct}/>
      </div>}
      <div className="bm-links"><a href={'https://github.com/Rivercraft911/GoogolEnPassant/blob/main/docs/results/'+source+'.md'} target="_blank" rel="noreferrer">Read the study ↗</a>
        <a href="#scale">Training curves →</a><a href="#results?test=progress">Earlier versions →</a></div>
    </details>
  </div>
}
