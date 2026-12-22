// Reference probabilities were recorded by the CPU MLX player, independently
// of the JavaScript implementation. They include both colors, castling,
// en passant, promotion and the public mate puzzle.
import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import {models,verified} from '../scripts/files.mjs'
import {kernel} from '../scripts/kernel.mjs'
import {weights} from '../src/weights.js'
import {forward} from '../src/echo.js'
import {trace,detail} from '../src/display.js'

const examples=JSON.parse(await readFile(new URL('./mlx.json',import.meta.url),'utf8'))
const wasm=await WebAssembly.compile(await kernel())
function close(a,b,tolerance=2e-5) {
  assert.ok(Math.abs(a-b)<=tolerance, a+' vs '+b)
}

for(const [name,spec] of Object.entries(models)){
  test(name+' matches MLX on every legal move',async()=>{
    const source=await verified(spec)
    const net=await weights(source,spec,wasm)
    const cases=examples.filter(t=>t.model===name)
    assert.equal(cases.length,10)
    for(const sample of cases){
      const position=forward(net,sample.fen)
      const t=trace(position)
      assert.equal(t.moves.length,Object.keys(sample.p).length)
      assert.equal(t.moves[0].uci,Object.keys(sample.p)[0])
      for(const {uci,p} of t.moves) close(p,sample.p[uci])
      close(t.value.raw,sample.value,.0005)
      assert.equal(t.focus,sample.focus)
      for(const [i,b] of t.blocks.entries()){
        close(Math.max(...b.attention[0]),sample.attention[i],.0003)
        close(b.sample[t.focus][1],sample.sample[i],.0001*Math.max(1,Math.abs(sample.sample[i])))
      }
      const d=detail(position,7,0)
      for(const row of d.attention) close(row.reduce((x,y)=>x+y),1)
      assert.equal(d.output.data,t.blocks[7].activations.data)
      assert.deepEqual(d.attention[t.focus],t.blocks[7].attention[0])
    }
  })
}
test('the JavaScript fallback works without SIMD',async()=>{
  const spec=models.blunder10
  const net=await weights(await verified(spec),spec,null)
  const sample=examples.find(t=>t.model==='blunder10')
  for(const {uci,p} of forward(net,sample.fen).moves) close(p,sample.p[uci])
})
test('reject an unexpected file before parsing',async()=>{
  await assert.rejects(weights(new ArrayBuffer(12),models.book180,wasm),/download/)
})
