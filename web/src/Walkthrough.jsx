import React,{useId,useMemo,useState} from 'react'
import {Chess} from 'chess.js'
import Piece from './Piece.jsx'
import './walkthrough.css'

const files='abcdefgh'
const sq=i=>files[i%8]+(1+(i>>3))
const order=Array.from({length:64},(_,i)=>i^56) // a8 to h1
const xy=i=>[i%8+.5,7.5-(i>>3)]
const fmt=n=>n.toLocaleString('en-US',{maximumFractionDigits:1})
const pct=n=>(100*n).toFixed(1)+'%'
const share=n=>n<.00001?'under 0.001%':n<.01?(100*n).toPrecision(2)+'%':pct(n)
const signed=n=>n===0?'0':(n<0?'−':'+')+(Math.abs(n)<.005?Math.abs(n).toPrecision(2):Math.abs(n).toFixed(2))
function Source({path,children}){
  return <a href={'https://github.com/Rivercraft911/GoogolEnPassant/blob/main/'+path} target="_blank" rel="noreferrer">{children}</a>
}

// Same ordering as gep.models.backbone.sightlines: the endpoints do not count.
const masks=['Clear rank or file','Clear diagonal','One blocker on a rank or file','One blocker on a diagonal']
function between(pieces,a,b){
  const x=b%8-a%8, y=(b>>3)-(a>>3)
  const diagonal=Math.abs(x)===Math.abs(y)
  const length=Math.max(Math.abs(x),Math.abs(y))
  if(!length || (x && y && !diagonal))return {mask:-1,blockers:[],via:[],length:0}
  const step=Math.sign(x)+8*Math.sign(y)
  const via=Array.from({length:length-1},(_,i)=>a+(i+1)*step)
  const blockers=via.filter(i=>pieces[i])
  const mask=blockers.length>1?-1:2*blockers.length+Number(diagonal)
  return {mask,blockers,via,length}
}
function examples(pieces,start,destination){
  // Use the chosen move where possible. A knight move has no line to inspect.
  const pair=i=>between(pieces,start,i)
  const byLength=order.slice().sort((i,j)=>pair(j).length-pair(i).length)
  const clear=[0,1].includes(pair(destination).mask)?destination:byLength.find(i=>pair(i).mask===0)
  const obstructed=byLength.find(i=>pair(i).mask>=2)
  return {clear,obstructed,blocker:obstructed===undefined?null:pair(obstructed).blockers[0]}
}
function nextSquare(i,key){
  const delta={ArrowLeft:-1,ArrowRight:1,ArrowUp:8,ArrowDown:-8}[key]
  if(!delta)return null
  const j=i+delta
  return j<0||j>=64||Math.abs(j%8-i%8)>1?i:j
}
function pieceNames(trace){
  return trace.pieces.map(id=>id
    ?(((id<=6)===(trace.turn==='w'))?'w':'b')+'PNBRQK'[(id-1)%6]
    :null)
}
const types={P:'pawn',N:'knight',B:'bishop',R:'rook',Q:'queen',K:'king'}
const describe=code=>code?(code[0]==='w'?'White ':'Black ')+types[code[1]]:'empty'
function Arrow({a,b,color,dashed=false,weight}){
  const [x,y]=xy(a),[xx,yy]=xy(b)
  const length=Math.hypot(xx-x,yy-y)
  if(!length)return null
  const angle=Math.atan2(yy-y,xx-x)*180/Math.PI
  const end=length-.25
  const size=weight==null ? 1 : .73+.65*weight
  const stroke=weight==null ? .075 : .04+.1*weight
  return <g transform={'translate('+x+' '+y+') rotate('+angle+')'}>
    <path d={'M.31 0H'+(end-.13*size)} fill="none" stroke={color} strokeWidth={stroke}
      strokeDasharray={dashed?'.14 .1':undefined}/>
    <path d="M0 0L-.26 -.16V.16Z" fill={color} transform={'translate('+end+' 0) scale('+size+')'}/>
  </g>
}

// A single stop in the tab order. Arrow keys move the inspected endpoint.
function Board({pieces,start,to,onPick,blocked=[],via=[],children,label}){
  function navigate(e,i){
    const j=nextSquare(i,e.key)
    if(j===null)return
    e.preventDefault()
    onPick(j)
    e.currentTarget.parentElement.querySelector('[data-i="'+j+'"]').focus({preventScroll:true})
  }
  return <div className="wt-board" role={onPick?'group':'img'} aria-label={label}>
    {order.map(i=>{
      const bg=((i%8+(i>>3))%2?'':' dark')+
        (via.includes(i)?' ray':'')+(blocked.includes(i)?' blocked':'')+
        (i===start?' source':'')+(i===to?' target':'')
      const image=<Piece code={pieces[i]}/>
      return onPick?
        <button type="button" key={i} data-i={i} tabIndex={i===to?0:-1} className={'wt-square'+bg}
          aria-pressed={i===to} aria-label={sq(i)+', '+describe(pieces[i])+(i===start?', source':'')}
          onKeyDown={e=>navigate(e,i)} onClick={()=>onPick(i)}>{image}</button>:
        <span key={i} className={'wt-square'+bg}>{image}</span>
    })}
    <svg className="wt-overlay" viewBox="0 0 8 8" aria-hidden="true">{children}</svg>
    <div className="wt-files" aria-hidden="true">{[...files].map(f=><span key={f}>{f}</span>)}</div>
    <div className="wt-ranks" aria-hidden="true">{[...'87654321'].map(r=><span key={r}>{r}</span>)}</div>
  </div>
}

function Sightlines({trace}){
  const {focus:a,pieces,blocks,heads,width}=trace
  const last=blocks.at(-1)
  const {clear,obstructed,blocker}=useMemo(()=>examples(pieces,a,trace.moves[0].to),[trace])
  const codes=pieceNames(trace)
  const [to,setTo]=useState(clear)
  const [head,setHead]=useState(()=>{
    const m=between(pieces,a,clear).mask
    const strength=last.lanes.map(row=>Math.abs(row[m]))
    return strength.indexOf(Math.max(...strength))
  })
  const {mask,blockers,via,length}=between(pieces,a,to)
  const lane=last.lanes[head]
  const prob=last.attention[head][to]
  // Hold every other attention score fixed. The rounded CPU trace is
  // sufficient to display this one-score counterfactual to two digits.
  const without=mask<0?prob:prob/(prob+(1-prob)*Math.exp(lane[mask]))
  const note=blockers.length>0?'Blocked by '+blockers.map(sq).join(', '):
    length?'No pieces between':a===to?'Same square':'Off the rank, file and diagonals'
  const option=i=><button type="button" className="wt-try" onClick={()=>setTo(i)}>{sq(i)}</button>
  return <section className="wt-spread">
    <div className="wt-prose">
      <h2>Attention between squares</h2>
      <p>The model’s top move, <b>{trace.moves[0].san}</b>, starts on {sq(a)}. Each of the {heads} attention heads
        reads all 64 squares from there. Its score for a square depends in part on
        whether the line to it is clear or has one piece in the way.</p>
      <p>The line to {option(clear)} is clear.{blocker!=null&&<> A {types[codes[blocker][1]]} on {sq(blocker)}
        {' '}blocks the line to {option(obstructed)}.</>} Select a square or a head to compare scores.</p>
      <details>
        <summary>Attention score calculation</summary>
        <p>The network averages the {width} numbers at each square in four groups.
          A small network compresses the resulting 256 numbers to 32, then produces
          20 coefficients per head. Sixteen mix learned patterns over the 225 possible
          file and rank offsets. The other four weight these sightlines.</p>
        <div className="wt-formula">score = (q · k) / √{width/heads} + offset + sightline</div>
        <p>The query <b>q</b> belongs to {sq(a)} and the key <b>k</b> to {sq(to)}.
          The sightline term is zero for two or more blockers or an unaligned pair.
          Softmax turns all 64 scores into weights for reading the board.</p>
        <p>The default head has the largest absolute sightline term for {sq(a)} to {sq(clear)}
          {' '}in the last block. Removing the term <b>b</b> from this pair alone changes
          its share of attention from <b>p</b> to <b>p / (p + (1 − p) × exp(b))</b>.</p>
        <p>This estimate uses the rounded trace for one head. All other scores stay fixed.</p>
        <Source path="src/gep/models/backbone.py">Geometry and attention code</Source>
      </details>
    </div>
    <figure className="wt-pair">
      <Board pieces={codes} start={a} to={to} onPick={setTo}
        blocked={blockers} via={via} label={'Select a target square from '+sq(a)+' with the arrow keys or a pointer'}>
        <Arrow a={a} b={to} color="var(--wt-blue)" dashed={!length||blockers.length>1}/>
      </Board>
      <figcaption className="wt-caption">
        <div className="wt-pair-head">
          <h3>{sq(a)} → {sq(to)}</h3>
          <select value={head} aria-label="Attention head in the final block" onChange={e=>setHead(+e.target.value)}>
            {Array.from({length:heads},(_,h)=><option key={h} value={h}>Head {h+1}</option>)}
          </select>
        </div>
        <p className="wt-muted">{note}</p>
        <dl className="wt-lanes">{masks.map((m,i)=>
          <div key={m} className={mask===i?'active':''}>
            <dt>{mask===i&&<span className="sr-only">Active. </span>}{m}</dt><dd>{signed(lane[i])}</dd>
          </div>)}
        </dl>
        <p className="wt-reading" aria-live="polite">In the last block, {sq(to)} receives <b>{share(prob)}</b> of
          this head’s attention from {sq(a)}. {mask<0?'None of the four patterns applies.':
            <>Removing just this <b>{signed(lane[mask])}</b> term would give it <b>{share(without)}</b>.</>}</p>
      </figcaption>
    </figure>
  </section>
}

// A single scale across both passes. Light tones need more range because
// an individual square in the last pass can have a very large response.
function tint(t){
  const u=Math.sqrt(t)
  return 'rgb('+[[244,10],[246,52],[251,125]].map(([a,b])=>Math.round(a+(b-a)*u)).join(',')+')'
}
function ChangeMap({block,focus,peak}){
  return <svg className="wt-map" viewBox="0 0 8 8" aria-hidden="true">
    {order.map(i=>{
      const [x,y]=xy(i)
      return <rect key={i} data-cell={i} x={x-.5} y={y-.5} width="1" height="1" fill={tint(block.change[i]/peak)}/>
    })}
    <g className="wt-selected" style={{transform:'translate('+focus%8+'px,'+(7-(focus>>3))+'px)'}}>
      <rect x=".06" y=".06" width=".88" height=".88" stroke="white" strokeWidth=".25" fill="none"/>
      <rect x=".06" y=".06" width=".88" height=".88" stroke="#ce4b09" strokeWidth=".15" fill="none"/>
    </g>
  </svg>
}

function Sharing({trace,name}){
  const {blocks,layers,params,counts,width,heads,hidden}=trace
  const peak=Math.max(...blocks.flatMap(b=>b.change),1e-9)
  const [selected,setSelected]=useState(0)
  const [focus,setFocus]=useState(trace.focus)
  const [first,second]=[blocks[selected],blocks[selected+layers]]
  function pick(e,i){
    const cell=e.target.dataset.cell
    if(cell!=null)setFocus(Number(cell))
    setSelected(i)
  }
  function navigate(e,i){
    const next=nextSquare(focus,e.key)
    if(next===null)return
    e.preventDefault()
    setFocus(next)
    setSelected(i)
  }
  const rows=[
    ['Piece, square and state embeddings',counts.embedding],
    ['Four blocks at '+fmt(counts.block)+' each',layers*counts.block],
    ['Relative position templates',counts.templates],
    ['Final normalization',counts.norm],
    ['Direct move score',counts.direct],
    ['Two reads and move correction',counts.echo],
    ['Position value',counts.value]
  ]
  return <section className="wt-spread">
    <div className="wt-prose">
      <h2>Shared weights</h2>
      <p>Each square starts with {width} numbers. Four blocks update them in sequence.
        The second pass starts from the updated state and uses the same four blocks.</p>
      <p>{name} has <b>{fmt(params)} parameters</b>. Giving the second pass its own
        copies of all four blocks would raise that total to <b>{fmt(params+layers*counts.block)}</b>.</p>
      <details>
        <summary>Parameter counts by component</summary>
        <p>Blunder uses four attention heads per block, Book six and Holy Hell twenty.
          Each head has {width/heads} channels. In {name}, a gated network expands
          each square from {width} channels to {fmt(hidden)} and back to {width}.</p>
        <dl className="wt-ledger">{rows.map(([key,n])=>
          <div key={key}><dt>{key}</dt><dd>{fmt(n)}</dd></div>)}
          <div><dt>Total</dt><dd>{fmt(params)}</dd></div>
        </dl>
        <p>The value head contributes to the training loss. During play the model chooses
          the legal move with the highest policy score.</p>
        <Source path="benchmarks/training/split_qkv.py">Board updates</Source>
        {' · '}<Source path="src/gep/models/echo.py">Move and value heads</Source>
        {' · '}<Source path="docs/results/rev2-size.md#three-sizes-after-a-full-1m-schedule">Matched runs</Source>
      </details>
    </div>
    <figure className="wt-pass">
      <div className="wt-layers" role="group" aria-label="Compare a block across both passes">
        <span className="wt-pass-a">Pass 1</span><span className="wt-pass-b">Pass 2</span>
        {blocks.slice(0,layers).map((block,i)=>
          <button type="button" key={i} aria-pressed={selected===i} onClick={e=>pick(e,i)}
            onKeyDown={e=>navigate(e,i)} title="Click a square or use the arrow keys">
            <span>Block {i+1}</span>
            <ChangeMap block={block} focus={focus} peak={peak}/>
            <ChangeMap block={blocks[i+layers]} focus={focus} peak={peak}/>
          </button>)}
      </div>
      <div className="wt-key">
        <span>Change per square</span>
        <span>0</span>
        <svg viewBox="0 0 108 10" aria-hidden="true">
          {Array.from({length:12},(_,i)=><rect key={i} x={i*9} width="9" height="10" fill={tint(i/11)}/>)}
        </svg>
        <span>{fmt(peak)}</span>
      </div>
      <figcaption className="wt-change">
        <p aria-live="polite">At <b>{sq(focus)}</b>, block {selected+1} changes the state by <b>{fmt(first.change[focus])}</b> on
          the first pass and <b>{fmt(second.change[focus])}</b> on the second. Select any square to compare.</p>
        <p className="wt-muted">Each value is the root mean square of {width} channel changes.
          Darker squares show larger changes on a square-root color scale.</p>
      </figcaption>
    </figure>
  </section>
}

const labels=['Kh2','Bf1']
const colors=['var(--wt-orange)','var(--wt-blue)']
function BlendPlot({weight,setWeight,blend,teacher,archive}){
  const id=useId()
  function adjust(event){
    const {left,width}=event.currentTarget.getBoundingClientRect()
    setWeight(Math.max(0,Math.min(100,Math.round((event.clientX-left)/width*100))))
  }
  return <div className="wt-blend">
    <div className="wt-prediction" aria-live="polite">
      {labels.map((san,i)=><span key={san} style={{color:colors[i]}}>{san} <b>{pct(blend[i])}</b></span>)}
    </div>
    <div className="wt-plot">
      <svg viewBox="0 0 260 118" aria-hidden="true"
        onPointerDown={e=>{
          if(e.button!==0)return
          e.currentTarget.setPointerCapture(e.pointerId)
          adjust(e)
        }}
        onPointerMove={e=>{if(e.currentTarget.hasPointerCapture(e.pointerId))adjust(e)}}>
        {[.5,1,0].map(p=><g key={p}>
          <line x1="0" y1={110-p*102} x2="260" y2={110-p*102} stroke="#c4cdda"
            strokeDasharray={p===.5?'3 3':undefined}/>
          <text x="-9" y={114-p*102} fill="var(--wt-muted)" textAnchor="end" fontSize="13">{p*100}%</text>
        </g>)}
        <line x1={weight*2.6} y1={8} x2={weight*2.6} y2={116} stroke="var(--wt-ink)" strokeWidth="1.3"/>
        {blend.map((p,i)=><g key={i}>
          <line x1={0} y1={110-archive[i]*102} x2={260} y2={110-teacher[i]*102} stroke={colors[i]}
            strokeWidth="2.7" strokeDasharray={i===0?'6 3':undefined}/>
          <circle cx={weight*2.6} cy={110-p*102} r="4.4" fill={colors[i]} stroke="white" strokeWidth="1.3"/>
        </g>)}
      </svg>
      <input type="range" id={id} min="0" max="100" value={weight} aria-valuetext={weight+'% L1-long and '+(100-weight)+'% archive'}
        onChange={e=>setWeight(Number(e.target.value))}/>
      <div className="wt-axis"><span>Archive</span><span>L1-long</span></div>
    </div>
    <div className="wt-weight">
      <label htmlFor={id}>Teacher share <b aria-hidden="true">{weight}%</b></label>
      <button type="button" onClick={()=>setWeight(80)} disabled={weight===80}>
        {weight===80?'Training mix':'Reset to 80%'}</button>
    </div>
  </div>
}
function Training({name,model,lesson}){
  const [weight,setWeight]=useState(80)
  const {fen,scores,teacher,bishop}=lesson
  const trainingBoard=useMemo(()=>{
    const positions=new Chess(fen).board().flat()
    return order.map(i=>positions[i]?positions[i].color+positions[i].type.toUpperCase():null)
  },[fen])
  const raw=scores.map(s=>Math.exp((s-Math.max(...scores))/.02))
  const archive=raw.map(v=>v/(raw[0]+raw[1]))
  const targets=share=>teacher.map((p,i)=>p*share+archive[i]*(1-share))
  const switchAt=(.5-archive[0])/(teacher[0]-archive[0])
  const p=bishop[model]
  const blend=targets(weight/100)
  return <section className="wt-spread">
    <div className="wt-prose">
      <h2>Move probabilities in training</h2>
      <p>White has two legal replies to check in this position from Book’s training set.
        L1-long, the teacher, favors moving the king to <b>h2</b>. The archived scores
        favor blocking with the bishop on <b>f1</b>.</p>
      <p>The training target combines 80% teacher and 20% archive probabilities.
        It gives <b>Bf1</b> a {pct(targets(.8)[1])} share. Above {pct(switchAt)} teacher,
        <b> Kh2</b> receives the larger share.</p>
      <details>
        <summary>From scores to a training target</summary>
        <p>In row 913 of Book’s first 500,000 positions the recorded scores
          are {scores[0].toFixed(5)} for Kh2 and {scores[1].toFixed(5)} for Bf1.
          Softmax at temperature 0.02 turns those scores into archive probabilities.
          Unscored moves receive zero archive mass.</p>
        <dl className="wt-ledger">
          <div><dt>Probability of Bf1</dt><dd/></div>
          <div><dt>Archive</dt><dd>{pct(archive[1])}</dd></div>
          <div><dt>L1-long</dt><dd>{pct(teacher[1])}</dd></div>
          <div><dt>Training target</dt><dd>{pct(targets(.8)[1])}</dd></div>
        </dl>
        <p>The policy loss is cross-entropy against the blended distribution.
          Training adds half the binary cross-entropy between the predicted value
          and the highest archived score, {scores[1].toFixed(5)} here.</p>
        <p>The mix changed the top choice on 99,431 of these 500,000 boards.
          In 11,370 cases, including this one, the archive gave the teacher’s move a
          lower score. In the other 88,061 cases that score was missing.</p>
        <Source path="benchmarks/training/rev2.py">Target mixing</Source>
        {' · '}<Source path="src/gep/training/scale_core.py">Training loss</Source>
        {' · '}<Source path="docs/datasets/rev2-supply.md#how-often-does-the-archive-change-the-teachers-first-choice">Data audit</Source>
      </details>
    </div>
    <figure className="wt-pair wt-teaching">
      <Board pieces={trainingBoard} label="White is in check from the queen on c1. Kh2 and Bf1 are the only legal moves.">
        <Arrow a={6} b={15} color={colors[0]} weight={blend[0]}/>
        <Arrow a={19} b={5} color={colors[1]} weight={blend[1]}/>
      </Board>
      <BlendPlot weight={weight} setWeight={setWeight} teacher={teacher} archive={archive} blend={blend}/>
      <figcaption className="wt-change">
        <p>{p!=null?<>{name} assigns <b>{pct(p)}</b> to Bf1 and <b>{pct(1-p)}</b> to Kh2. </>:null}
          The slider changes the target for this example. The model’s prediction stays fixed.</p>
      </figcaption>
    </figure>
  </section>
}

export default function Walkthrough({trace,fen,name,model,lesson}){
  if(!trace?.moves?.length || !trace.blocks?.at(-1)?.lanes || !trace.counts)return null
  return <article className="wt" aria-label="Architecture and training">
    <Sightlines key={'rays-'+name+'-'+(trace.fen||fen)} trace={trace}/>
    <Sharing key={'blocks-'+name+'-'+(trace.fen||fen)} trace={trace} name={name}/>
    <Training name={name} model={model} lesson={lesson}/>
  </article>
}
