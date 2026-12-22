import {canTrace} from './chess-client.js'
import React,{useEffect,useRef,useState} from 'react'
import './progression.css'

const colors={Reply:'#45566f',Echo:'var(--teal)',Blunder:'var(--blue)',Book:'var(--accent)', 'Holy Hell':'#82489d'}
const fmt=n=>n.toLocaleString('en-US',{maximumFractionDigits:1})
const short=n=>n>=1e6?fmt(n/1e6)+'M':fmt(Math.round(n/1e3))+'K'
const signed=x=>(x<0?'−':x>0?'+':'')+fmt(Math.abs(x))
const limit=(n,a,b)=>Math.max(a,Math.min(n,b))

// Distinguish the completed 1M schedules from the snapshots at 1M in the
// 10M schedules. A partial 180M run never produces a new puzzle result.
function chaptersFor(data){
 const trial=data.shortTrial?.report?.players,run=data.pretrain
 return data.progression.chapters.map(c=>{
   if(c.id==='students'&&trial){
     const rows=['Blunder','Book','Holy Hell'].map((name,i)=>{
       const {params,puzzles,seed}=trial[['blunder','book','holyhell'][i]]
       return {name,params,version:'V63',seeds:[seed],solved:puzzles.solved,play:['blunder1','book1','holy1'][i],
         href:'docs/results/rev2-size.md#three-sizes-after-a-full-1m-schedule'}
     })
     return {...c,columns:[c.columns[0],{visits:1e6,rows},...c.columns.slice(1)]}
   }
   if(c.id==='scale'&&run?.target===180e6&&Number.isInteger(run.evaluation?.puzzles)){
     const row={name:'Book',version:'V65',params:982214,solved:run.evaluation.puzzles,seeds:[run.seed],play:'book180',run:'scale',note:'The 180M and 60M schedules share their first 45M visits.'}
     return {...c,label:'V64–65',columns:[...c.columns,{visits:run.target,rows:[row]}]}
   }
   return c
 })
}
function flatten(chapters,model){
 const previous=new Map()
 return chapters.flatMap(c=>c.columns.map(col=>{
   const rows=col.rows.filter(r=>!model||r.name===model).map(r=>{
     const point={...r,previous:previous.get(r.run)}
     if(r.run)previous.set(r.run,{visits:col.visits,solved:r.solved})
     return point
   })
   return {id:c.id,label:c.label,title:c.title,visits:col.visits,rows}
 })).filter(c=>c.rows.length)
}

function Step({value,count,change,label}){
 return <div className="pr-step">
  {[-1,1].map(k=><button key={k} type="button" disabled={value+k<0||value+k>=count}
   onClick={()=>change(value+k)} aria-label={(k<0?'Previous ':'Next ')+label}>
   <svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
    <path d={k<0?'M11 4L6 9L11 14':'M7 4L12 9L7 14'}/>
   </svg>
  </button>)}
 </div>
}
function Source({href,children}){
 return <a href={'https://github.com/Rivercraft911/GoogolEnPassant/blob/main/'+href} target="_blank" rel="noreferrer">{children} ↗</a>
}
function Mark({name}){
 return <span className="pr-dot" style={{backgroundColor:colors[name]}}/>
}
function useWidth(){
 const ref=useRef(null),[width,set]=useState(740)
 useEffect(()=>{
   const measure=new ResizeObserver(([entry])=>set(Math.round(entry.contentRect.width)))
   measure.observe(ref.current)
   return ()=>measure.disconnect()
 },[])
 return [ref,width]
}

function Tape({cols,current,change,preview,reference,zoom}){
 const [ref,width]=useWidth(),small=width<530
 const N=cols.length,left=small?37:48,right=width-(small?4:8)
 const space=(right-left)/N,x=i=>left+(i+.5)*space
 const floor=small?224:250,top=small&&zoom!=='students'?32:42,base=floor+108
 const values=cols.flatMap(c=>c.rows.map(r=>r.solved))
 const gap=zoom==='all'||zoom==='early'?2000:500
 const low=gap===2000?0:gap*Math.floor((Math.min(...values)-200)/gap)
 const high=zoom==='all'?9000:gap*Math.ceil((Math.max(...values,zoom==='scale'?reference.l1:0)+200)/gap)
 const y=n=>floor-(n-low)/(high-low)*(floor-top)
 const volHigh=Math.max(...cols.map(c=>c.visits))>1e8?2e8:1e8
 const v=n=>base-64*Math.log(n/50000)/Math.log(volHigh/50000)
 const ticks=[]
 for(let n=low;n<=high;n+=gap)ticks.push(n)
 const levels=['all','scale'].includes(zoom)?[['L1-long',reference.l1],['Pawn',reference.pawn]]:[]
 const runs=new Map(),groups=[]
 for(const [i,c] of cols.entries()){
   let {id,label,title}=c
   if(zoom==='students'){
     const {version,run}=c.rows[0]
     id=version
     label=version.replace(' confirmation','')
     title=small?(run?'10M run':'1M run'):(run?'10M schedule':'1M schedule')
   }else if(zoom==='early'||zoom==='first'){
     id=c.rows.map(r=>r.version).join('-')
     label=[...new Set(c.rows.map(r=>r.version))].join('/').replace('/V','/')
     title=''
   }
   if(groups.at(-1)?.id!==id)groups.push({id,start:i,label,title})
   groups.at(-1).end=i
   for(const r of c.rows)if(r.run){
     if(!runs.has(r.run))runs.set(r.run,{name:r.name,points:[]})
     runs.get(r.run).points.push(x(i)+','+y(r.solved))
   }
 }
 const move=e=>{
   const b=ref.current.getBoundingClientRect()
   const i=limit(Math.floor((e.clientX-b.left-left)/space),0,N-1),dy=e.clientY-b.top
   const available=cols[i].rows
   const near=available.reduce((a,b)=>Math.abs(y(a.solved)-dy)<Math.abs(y(b.solved)-dy)?a:b)
   return {i,name:dy<top||dy>floor?undefined:near.name}
 }
 function keys(e){
   const i=current.i
   const steps={ArrowLeft:i-1,ArrowDown:i-1,ArrowRight:i+1,ArrowUp:i+1,Home:0,End:N-1}
   if(Object.hasOwn(steps,e.key)){
     e.preventDefault()
     change(limit(steps[e.key],0,N-1))
   }
 }
 const r=current.row,c=cols[current.i],focusX=x(current.i)
 const above=c.rows.every(p=>p.solved<=r.solved)
 const below=!above&&c.rows.every(p=>p.solved>=r.solved)
 const activeY=y(r.solved)+(above?-11:below?19:4)
 const activeX=limit(focusX+(above||below?0:focusX>(left+right)/2?-29:29),left+16,right-21)
 const labels=space>40?cols.map((_,i)=>i):[0,...groups.map(g=>g.end)]
 const showLabel=i=>current.i===i||(labels.includes(i)&&Math.abs(x(i)-focusX)>39&&
  (space>40||i===0||x(i)-x(labels[labels.indexOf(i)-1])>39))
 return <div className="pr-tape" ref={ref} tabIndex={0} role="slider" aria-label="Checkpoint in study order"
   aria-valuemin={1} aria-valuemax={N} aria-valuenow={current.i+1}
   aria-valuetext={r.version+' '+r.name+', '+fmt(c.visits)+' visits, '+fmt(r.solved)+' solved'}
   onPointerMove={e=>{const p=move(e);if(e.pointerType==='mouse')preview(p);else if(e.buttons)change(p.i,p.name)}}
   onPointerLeave={()=>preview(null)} onClick={e=>{const p=move(e);change(p.i,p.name)}}
   onKeyDown={keys}>
   <svg width="100%" height={base+26} aria-hidden="true">
    {groups.map(({id,start,end,label,title},k)=><g key={id}>
     {k>0&&<line x1={x(start-.5)} x2={x(start-.5)} y1="5" y2={base} className="pr-grid"/>}
     <text x={x((start+end)/2)} y="15" textAnchor="middle" className="pr-era">{label}</text>
     {!!title&&(!small||zoom==='students')&&space*(end-start+1)>title.length*5.5+4&&<text x={x((start+end)/2)} y="31" textAnchor="middle">{title}</text>}
    </g>)}
    {ticks.filter(n=>!levels.some(([,l])=>Math.abs(y(n)-y(l))<17)).map(n=><g key={n}>
     <line x1={left} x2={right} y1={y(n)} y2={y(n)} className="pr-grid"/>
     <text x={left-7} y={y(n)+4} textAnchor="end">{fmt(n)}</text>
    </g>)}
    {levels.map(([label,n])=><g key={label}>
     <line x1={left} x2={right} y1={y(n)} y2={y(n)} stroke="#93a1ae" strokeDasharray="3 4"/>
     <text x={left-7} y={y(n)+(label==='Pawn'?6:2)} textAnchor="end">{fmt(n)}</text>
     <text x={left+4} y={y(n)+(label==='Pawn'?6:2)} className="pr-ref">{label}</text>
    </g>)}
    <text x={0} y={floor+27} className="pr-axis">Training visits · log scale</text>
    {[1e5,1e6,1e7,volHigh].map(n=><g key={n}>
      <line x1={left} x2={right} y1={v(n)} y2={v(n)} className="pr-grid"/>
      <text x={left-7} y={v(n)+4} textAnchor="end">{short(n)}</text>
    </g>)}
    <path d={`M${focusX} ${top}V${floor} M${focusX} ${v(volHigh)}V${base}`} stroke="#8a9cad" strokeDasharray="2 2"/>
    {[...runs].map(([id,run])=><polyline key={id} points={run.points.join(' ')}
      fill="none" stroke={colors[run.name]} strokeWidth={small?1.65:2.2} strokeLinejoin="round"/>)}
    {cols.map((col,i)=>{
      const selected=current.i===i,w=Math.min(35,space*.58)
      return <g key={i}>
       <rect x={x(i)-w/2} y={v(col.visits)} width={w} height={base-v(col.visits)} fill={selected?colors[r.name]:'#a8b9c8'}/>
       {showLabel(i)&&<text x={limit(x(i),left+7,right-12)} y={base+17} textAnchor="middle"
         className={selected?'pr-value':''}>{short(col.visits)}</text>}
       {col.rows.map(row=><circle key={row.name} cx={x(i)} cy={y(row.solved)} fill={colors[row.name]}
         r={small&&!selected?2.6:3.7} stroke="var(--bg)" strokeWidth=".9"/>)}
      </g>
    })}
    <text x={activeX} y={activeY} textAnchor="middle" className="pr-value">{fmt(r.solved)}</text>
    <circle cx={focusX} cy={y(r.solved)} r={small?4.1:5.8} stroke={colors[r.name]} strokeWidth="2.2" fill="var(--bg)"/>
   </svg>
 </div>
}

const architecture={
 Reply:'Eight blocks, four attention heads and 96 channels per square.',
 Echo:'Four blocks run twice. Each move can read four shared slots.',
 Blunder:'Four blocks run twice, with four heads and 96 channels per square.',
 Book:'Four blocks run twice, with six heads and 144 channels per square.',
 'Holy Hell':'Four blocks run twice, with 20 heads and 480 channels per square.'
}
function Inspector({cols,current,change,data}){
 const {i,row:r}=current,{visits,rows}=cols[i]
 const source=r.href||data.progression.studies.find(s=>s.version===r.version).href
 const context=r.note||(r.run?.startsWith('confirm-')?'Three seeds from 10M schedules.':
   r.run==='scale'?'The Book schedules share a seed and early updates.':
   r.version==='V61'?'80% L1-long and 20% archive policy.':
   r.version==='V63'?'All three schedules ended at 1M.':
   r.version==='V27'?'Release 1.0, archive labels.':
   r.version==='V65'?'One pass through 180M training positions.':'Shared 10M schedule.')
 const delta=r.previous&&r.solved-r.previous.solved
 return <aside className="pr-info" aria-label="Checkpoint results">
  <div className="pr-line">
   <h2><Mark name={r.name}/>{r.name} <small>{r.version.replace(' confirmation','')}</small></h2>
   <Step label="checkpoint" value={i} count={cols.length} change={change}/>
  </div>
  <div className="pr-count">{fmt(r.solved)} <small>/ 10,000{r.seeds?.length>1||r.version==='V4'?' mean':''}</small></div>
  {r.previous&&<p className="pr-delta"><strong data-loss={delta<0}>{signed(delta)}</strong> vs {short(r.previous.visits)} visits</p>}
  <dl>
   {r.version.startsWith('V63')&&visits===1e6&&<div><dt>Schedule</dt><dd>{r.run?'10M · checkpoint':'1M · complete'}</dd></div>}
   <div><dt>Training visits</dt><dd>{fmt(visits)}</dd></div>
   <div><dt>Parameters</dt><dd>{fmt(r.params)}</dd></div>
   {r.seeds&&<div><dt>{r.seeds.length>1?'Seeds':'Seed'}</dt><dd>{r.seeds.join(', ')}</dd></div>}
  </dl>
  {rows.length>1&&<div className="pr-peers">{rows.map(p=>
    <button type="button" key={p.name} onClick={()=>change(i,p.name)} aria-pressed={p.name===r.name}>
     <span><Mark name={p.name}/>{p.name}</span><span>{fmt(p.solved)}</span>
    </button>)}</div>}
  <p>{architecture[r.name]} {context}</p>
  <div className="pr-links">
    {canTrace(r.play)&&<a href={'#overview?model='+r.play}>Play {r.name} →</a>}
    <Source href={source}>Report</Source>
  </div>
 </aside>
}

function Contrast({item,study}){
 return <div className="pr-contrast">
  <dl>
   <div><dt>{item.control}</dt><dd>{fmt(item.before)}</dd></div>
   <div><dt>{item.candidate}</dt><dd>{fmt(item.after)}</dd></div>
   <div><dt>Change in solves</dt><dd>{signed(item.diff)}</dd></div>
  </dl>
  <p>{fmt(item.visits)} visits · {item.n===1?'One run per variant':'Mean of '+item.n+' runs per variant'}
    {item.ci&&<> · 95% interval {signed(item.ci[0])} to {signed(item.ci[1])}</>}</p>
  <div className="pr-links">
   <Source href={item.href||study.href}>Comparison</Source>
   {item.file?<Source href={item.file}>Data</Source>:!item.href&&study.files[0]&&<Source href={study.files[0][1]}>Data</Source>}
  </div>
 </div>
}

function Changes({items,selected,pick,study}){
 const low=Math.floor(Math.min(...items.map(a=>a.diff))/100)*100
 const high=Math.ceil(Math.max(...items.map(a=>a.diff))/100)*100
 const scale=x=>x/(high-low)*100+'%'
 return <section className="pr-effects">
  <h2>Matched changes</h2>
  <p>Change in full solves on the same 10,000 public puzzles at equal training visits. Blends use 80% L1-long policy and 20% archive policy.</p>
  <div className="pr-test-head"><span>Study</span><span>Test vs control</span><span>Visits</span><span>Change in solves</span></div>
  {items.map((item,i)=>{
   const {version,visits,diff,label}=item
   return <React.Fragment key={i}>
    <button type="button" className="pr-test" aria-pressed={selected===i} onClick={()=>pick(i)}>
     <span>{version}</span><span>{label}</span>
     <span title={fmt(visits)+' visits'}>{visits%1e6?'≈':''}{short(visits)}</span>
     <span className="pr-bar"><i style={{left:scale(-low)}}/>
      <b style={{left:scale(Math.min(0,diff)-low),width:scale(Math.abs(diff))}} data-loss={diff<0}/></span>
     <strong data-loss={diff<0}>{signed(diff)}</strong>
    </button>
    {selected===i&&<Contrast item={item} study={study}/>}
   </React.Fragment>
  })}
 </section>
}

function Journal({studies,pos,change,item,data}){
 const study=studies[pos]
 return <section className="pr-journal">
  <div className="pr-line">
   <h2>Study index</h2>
   <div className="pr-browse">
    <label className="pr-pick">
     <span aria-hidden="true">{study.version.replace(' confirmation','')}</span>
     <select value={pos} aria-label="Study" onChange={e=>change(+e.target.value)}>
      {studies.map((s,i)=><option key={i} value={i}>{s.version} · {s.title}</option>)}
     </select>
    </label>
    <Step label="study" count={studies.length} value={pos} change={change}/>
   </div>
  </div>
  <div className="pr-ruler">
   {studies.map((s,i)=><i key={i} data-active={i===pos} data-tall={(i+1)%5===0}>
     {([0,19,39,59].includes(i)||i===studies.length-1)&&<span>{s.version}</span>}
   </i>)}
   <input type="range" aria-label="Study number" aria-valuetext={study.version} min="0" max={studies.length-1} value={pos} onChange={e=>change(+e.target.value)}/>
  </div>
  {item&&<div className="pr-contrast-head">
    <h3>{item.version} · {item.label}</h3>
    <Contrast item={item} study={study}/>
  </div>}
  <div className="pr-study">
   <h3>{study.version==='V63 confirmation'?'Confirmation · ':''}{study.title}</h3>
   <p>{study.finding}</p>
   {study.version==='V65'&&data.pretrain&&<p>Saved {fmt(data.pretrain.saved)} visits. <a href="#scale">Training →</a></p>}
   <div className="pr-links">
    <Source href={study.href}>Study</Source>
    {study.files.map(([label,url])=><Source key={url} href={url}>{label==='data'?'Data':label}</Source>)}
   </div>
  </div>
 </section>
}

export default function Progression({data,params={}}){
 const {studies,changes}=data.progression
 const chapters=chaptersFor(data)
 const [zoom,setZoom]=useState('all'),[model,setModel]=useState(null)
 const shown=zoom==='all'?chapters:chapters.filter(c=>c.id===zoom)
 const cols=flatten(shown,model)
 const start=cols.findLastIndex(c=>c.rows.some(r=>r.version===params.version))
 const matching=cols[start]?.rows.filter(r=>r.version===params.version)
 const [chosen,setChosen]=useState({i:start>=0?start:cols.length-1,
   name:matching?.find(r=>r.name==='Book')?.name||matching?.[0].name||'Book'})
 const [hover,preview]=useState(null)
 const [version,study]=useState(studies.some(s=>s.version===params.version)?params.version:cols.at(-1).rows[0].version)
 const [effect,choose]=useState(null)
 useEffect(()=>{
   if(!params.version||start>=0||!studies.some(s=>s.version===params.version))return
   const id=requestAnimationFrame(()=>{
     document.querySelector('.pr-journal select')?.focus({preventScroll:true})
     document.querySelector('.pr-journal')?.scrollIntoView({block:'start'})
   })
   return ()=>cancelAnimationFrame(id)
 },[params.version])
 const pos=Math.max(0,studies.findIndex(r=>r.version===version))
 const active=hover||chosen
 const i=limit(active.i,0,cols.length-1),rows=cols[i].rows
 const row=rows.find(r=>r.name===(active.name||chosen.name))||rows.at(-1)
 const current={i,row}
 function select(next,name,items=cols){
   const options=items[next].rows
   const r=options.find(r=>r.name===(name||chosen.name))||options.at(-1)
   preview(null)
   setChosen({i:next,name:r.name})
   study(r.version)
   choose(null)
 }
 function reframe(id,name=null){
   const items=flatten(id==='all'?chapters:chapters.filter(c=>c.id===id),name)
   const dest=items.findIndex(c=>c.id===cols[i].id&&c.visits===cols[i].visits&&c.rows.some(r=>r.version===row.version))
   setZoom(id)
   setModel(name)
   select(dest===-1?items.length-1:dest,row.name,items)
 }
 const players=Object.keys(colors).filter(name=>shown.some(ch=>ch.columns.some(c=>c.rows.some(r=>r.name===name))))
 return <article className="pr">
  <div className="pr-head">
    <h1>Model progression</h1>
    <label className="pr-pick">
     <select value={zoom} aria-label="Checkpoint series" onChange={e=>reframe(e.target.value)}>
      <option value="all">All eras</option>
      {chapters.map(c=><option key={c.id} value={c.id}>{c.label} · {c.title}</option>)}
     </select>
    </label>
  </div>
  <div className="pr-main">
   <div className="pr-chart">
    <div className="pr-line">
     <h3>Public puzzles solved</h3>
     <div className="pr-key" role="group" aria-label="Isolate a model">
      {players.map(p=>players.length===1?<span key={p}><Mark name={p}/>{p}</span>:
       <button type="button" key={p} onClick={()=>reframe(zoom,model===p?null:p)}
        title={model===p?'Show all models':'Show only '+p} aria-pressed={model===p}
        data-dim={model!=null&&model!==p}><Mark name={p}/>{p}</button>)}
     </div>
    </div>
    <Tape cols={cols} current={current} preview={preview} change={select} zoom={zoom} reference={data.bookResults.reference}/>
    <p className="pr-caption">Select a point to inspect it. Lines join the same training series. {['all','scale'].includes(zoom)&&'Pawn and L1-long use V64 scoring.'}{' '}
      <a href="https://github.com/Rivercraft911/GoogolEnPassant/blob/main/docs/results/README.md">Research index ↗</a></p>
   </div>
   <Inspector data={data} cols={cols} current={current} change={select}/>
  </div>
  <div className="pr-bottom">
   <Changes items={changes} study={studies[pos]} selected={effect} pick={j=>{choose(j===effect?null:j);study(changes[j].version)}}/>
   <Journal studies={studies} pos={pos} change={n=>{study(studies[n].version);choose(null)}}
     item={changes[effect]} data={data}/>
  </div>
 </article>
}
