import React,{useState} from 'react'
import forecasts from '../records/forecasts.json'
import './scale.css'

const fraction=x=>(100*x).toFixed(2)+'%'
const criteria={
  ce:{title:'Policy loss',read:d=>d.ce,format:x=>x.toFixed(4),unit:'nats',
      help:'Cross-entropy on the same 8,192 development boards. Lower loss means Book assigns more probability to moves favored by the archive.'},
  hits:{title:'Top moves',read:d=>d.hits/8192,format:fraction,
      help:'How often Book chose a top-scoring move on those boards. Ties for the best archived score count as matches.'},
  unscored:{title:'Unscored moves',read:d=>d.unscored/8192,format:fraction,
      help:'How often Book chose a move with no archived score. We cannot tell from this test whether those moves were good.'}
}

function Curve({grades}){
  const [key,setKey]=useState('ce')
  const [index,setIndex]=useState(grades.length-1)
  const {read,format,unit,help}=criteria[key]
  const last=grades.length-1,points=grades.map(read)
  const high=Math.max(...points),low=Math.min(...points)
  const x=i=>100*i/last
  const y=value=>95-90*(value-low)/(high-low)
  const change=e=>{
    const rect=e.currentTarget.getBoundingClientRect()
    setIndex(Math.max(0,Math.min(last,Math.round(last*(e.clientX-rect.left)/rect.width))))
  }
  const amount=i=>(grades[i].positions/1e6)+'M'
  return <>
    <div className="scale-tabs" role="group" aria-label="Development metric">
      {Object.entries(criteria).map(([id,c])=>
        <button key={id} aria-pressed={key===id} onClick={()=>setKey(id)}>{c.title}</button>)}
    </div>
    <div className="scale-reading">
      <strong>{amount(index)} <small>positions</small></strong>
      <output htmlFor="training-step">{format(points[index])} <small>{unit}</small></output>
    </div>
    <div className="scale-plot" onPointerDown={e=>{e.currentTarget.setPointerCapture(e.pointerId);change(e)}}
      onPointerMove={e=>{if(e.buttons===1)change(e)}} aria-hidden="true">
      {[0,.25,.5,.75,1].map(n=>{
        const level=low+n*(high-low)
        return <div key={n} className="scale-grid" style={{top:y(level)+'%'}}><span>{format(level)}</span></div>
      })}
      <svg viewBox="0 0 100 100" preserveAspectRatio="none">
        <polyline points={points.map((v,i)=>x(i)+','+y(v)).join(' ')} vectorEffect="non-scaling-stroke"/>
      </svg>
      <div className="scale-marker" style={{left:x(index)+'%'}}><i style={{top:y(points[index])+'%'}}/></div>
    </div>
    <div className="scale-control">
      <input id="training-step" aria-label="Training positions" type="range" min={0} max={last}
        value={index} aria-valuetext={amount(index)+' positions, '+format(points[index])}
        onChange={e=>setIndex(+e.target.value)}/>
      <div>{[0,44,89,last].map(i=><span key={i}>{amount(i)}</span>)}</div>
    </div>
    <p>{help}</p>
  </>
}

function Forecast(){
  const {predicted,observed}=forecasts
  const estimators={flat:'Stay at 60M',log_positions:'Gain per doubling',zero:'Zero floor',free:'Fitted floor'}
  const game=(id,key)=>fraction(predicted.matches[id][key].bounds[0])
  return <section>
    <h2>Forecasts for 180 million positions</h2>
    <p>We used runs up to 60M to predict how Book would play at 180M. The two floor models differ in how much prediction error they assume will remain with more data.</p>
    <table>
      <thead><tr><th scope="col">Estimate</th><th scope="col">Policy KL</th><th scope="col">vs L1-long</th><th scope="col">vs Pawn</th></tr></thead>
      <tbody>
        {Object.entries(estimators).map(([id,name])=><tr key={id}>
          <th scope="row">{name}</th><td>{predicted.policy[id]?.estimate.toFixed(5)??'N/A'}</td>
          <td>{game('l1',id)}</td><td>{game('pawn',id)}</td>
        </tr>)}
        <tr><th scope="row">Measured</th><td>{observed.kl.toFixed(5)}</td>
         <td>{fraction(observed.scores.l1[0])}</td><td>{fraction(observed.scores.pawn[0])}</td></tr>
      </tbody>
    </table>
    <p>Policy KL measures the extra loss against the 80% L1-long and 20% archive training target, in nats. The fitted floor came closest on KL. The zero floor came closest on games against L1-long.</p>
    <p>Each match used the original 96 openings with colors reversed, 192 games per opponent. These scores differ from the 320-opening comparison on the results page.</p>
    <nav><a href="#results?test=games&suite=original&budget=180">Match scores →</a>
      <a href="https://github.com/Rivercraft911/GoogolEnPassant/blob/main/docs/results/v65.md#forecast-check">Forecast methods ↗</a></nav>
  </section>
}

export default function Scale({run}){
  return <article className="scale-page">
    <h1>Training Book</h1>
    <p>The 60M and 180M runs shared their first 45 million positions. This curve follows the longer run from the split, with one measurement every million positions.</p>
    <Curve grades={run.grades}/>
    <Forecast/>
  </article>
}
