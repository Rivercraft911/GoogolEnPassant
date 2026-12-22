import React,{useState} from 'react'
import {roster,fullName,families,canTrace,pct} from './chess-client.js'
import './models.css'

const fmt=x=>x.toLocaleString('en-US')
const sq=i=>'abcdefgh'[i%8]+(1+Math.floor(i/8))
function Fingerprint({trace,stage}){
  const row=trace.blocks[stage]
  const [head,peek]=useState(null)
  const weights=row.attention[head??0]
  const source=weights.indexOf(Math.max(...weights))
  return <div className="md-maps">
    <div role="group" aria-label="Attention by head">
      {row.attention.map((map,i)=>{
        const high=Math.max(...map)
        return <button key={i} aria-label={'Head '+(i+1)} aria-pressed={i===head}
          onClick={()=>peek(i===head?null:i)}>
          <svg viewBox="0 0 40 40" aria-hidden="true">
            <rect width="40" height="40" fill="#0b294d"/>
            {map.map((v,j)=><rect key={j} x={5*(j%8)} y={5*(7-Math.floor(j/8))} width="4.72" height="4.72"
              fill="#73ead8" fillOpacity={.04+.94*Math.sqrt(v/high)}/>)}
            <rect x={5*(trace.focus%8)+.4} y={5*(7-Math.floor(trace.focus/8))+.4} width="4" height="4" fill="none"
              stroke="#ffb034" strokeWidth="1.5"/>
          </svg>
        </button>
      })}
    </div>
    <p>{head===null?trace.heads+' heads · '+trace.width+' channels':('Head '+(head+1)+' · '+sq(trace.focus)+' → '+sq(source)+' · '+pct(weights[source]))}</p>
  </div>
}

function Releases({pairs}){
  const range=([lo,hi])=>(lo*100).toFixed(2)+(lo===hi?'':'–'+(hi*100).toFixed(2))+'%'
  const select=id=>{
    const row=roster[id]
    const title=row.budget+' · '+(row.legacy?'V1':'Rev 2')
    return canTrace(id)?<a href={'#overview?model='+id} aria-label={'Play '+fullName(id)}>{title}</a>:title
  }
  return <details className="md-releases">
    <summary>Rev 2 against the original releases</summary>
    <p>Each pair played 640 games, both colors from 320 openings. The score is Rev 2’s share of points, counting a draw as half. Training budgets differ for Blunder and Book.</p>
    <div>{pairs.map(({current,original,wins,draws,losses,incomplete,score,ci})=>{
      const tied=ci[0]<=.5&&ci[1]>=.5
      return <section key={current}>
        <h3>{roster[current].name}</h3>
        <div>{select(current)} <span>vs</span> {select(original)}</div>
        <strong>{range(score)}</strong>
        <p>{wins} wins · {draws} draws · {losses} losses{incomplete?' · '+incomplete+' unfinished':''}</p>
        <p>95% interval {range(ci)}</p>
        <p className="md-call">{tied?'No clear winner':ci[0]>.5?'Rev 2 leads':'V1 leads'}</p>
      </section>
    })}</div>
    <p className="md-caption">One checkpoint per side. The intervals resample opening families. Training sets and seeds changed between versions. <a href="https://github.com/Rivercraft911/GoogolEnPassant/blob/main/docs/results/v64-releases.md" target="_blank" rel="noreferrer">Match details ↗</a></p>
  </details>
}

export default function Models({data,inspect}){
  const [stage,setStage]=useState(7)
  const {players,scores}=data.shortTrial.report
  const traces=families.map(f=>data.traces.find(t=>t.model===f.trial).trace)
  return <div className="md">
    <div className="md-top">
      <h1>Models</h1>
      <a href="#results?test=progress">Version history →</a>
    </div>
    <div className="md-family">
      {families.map((f,i)=>{
        const player=roster[f.main]
        return <section key={f.key}>
          <h2>{player.name}</h2>
          <p>{fmt(player.params)} parameters</p>
          <div><a className="md-play" href={'#overview?model='+f.main}>Play {player.budget} →</a>
            <button onClick={()=>inspect(f.main,data.examples[0].fen)}>Architecture</button></div>
        </section>
      })}
    </div>
    {!!data.selection?.length&&<Releases pairs={data.selection}/>}
    <div className="md-intro">
      <h2>One million positions per model</h2>
      <a href="https://github.com/Rivercraft911/GoogolEnPassant/blob/main/docs/results/rev2-size.md#three-sizes-after-a-full-1m-schedule" target="_blank" rel="noreferrer">Size study ↗</a>
    </div>
    <p>All three models saw the same positions in the same order. Each model runs the same four transformer blocks in two passes.</p>
    <table>
      <thead><tr><th scope="col">At 1M</th>{families.map(f=><th key={f.key} scope="col">{roster[f.trial].name}</th>)}</tr></thead>
      <tbody>{[
        ['Parameters',p=>fmt(p.params)],
        ['Channels per square',(p,f)=>f.width],
        ['Attention heads',(p,f)=>f.heads],
        ['Hidden width',(p,f)=>fmt(f.hidden)],
        ['Puzzles solved',p=>fmt(p.puzzles.solved)],
        ['Wins converted',p=>p.endgames.wins_converted],
        ['Score vs Pawn',(p,f)=>(100*scores[f.key+'-vs-pawn'].score).toFixed(2)+'%'],
      ].map(([label,field])=><tr key={label}><th scope="row">{label}</th>
        {families.map(f=><td key={f.key}>{field(players[f.key],f)}</td>)}</tr>)}
      </tbody>
    </table>
    <p className="md-caption">10,000 puzzle lines, 256 winning endings and 192 games against Pawn per model. One training seed, 6231.</p>
    <div className="md-intro">
      <h2>Attention after 1.e4</h2>
      <select aria-label="Transformer block" value={stage} onChange={e=>setStage(+e.target.value)}>
        {traces[0].blocks.map((r,i)=><option key={i} value={i}>Pass {r.pass}, block {r.layer}</option>)}
      </select>
    </div>
    <p>Each small board is one head. Orange marks the piece about to move. Brighter squares receive more attention within that head. Select a board to see the highest weight.</p>
    <div className="md-atlas">{families.map((f,i)=><section key={f.key}>
      <h3>{fullName(f.trial)} · {traces[i].moves[0].san}</h3>
      <Fingerprint trace={traces[i]} stage={stage}/>
      <button onClick={()=>inspect(f.main,traces[i].fen)}>Inspect {fullName(f.main)} →</button>
    </section>)}</div>
  </div>
}
