import {DEFAULT_POSITION} from 'chess.js'
import {weights} from '../src/weights.js'
import {forward} from '../src/echo.js'
import {kernel} from './kernel.mjs'
import {models,verified} from './files.mjs'

const [name='book180',fen=DEFAULT_POSITION]=process.argv.slice(2)
if(!Object.hasOwn(models,name)) throw Error('Choose '+Object.keys(models).join(', '))
const spec=models[name]
const binary=await WebAssembly.compile(await kernel())
const net=await weights(await verified(spec,true),spec,binary)
const result=forward(net,fen)
console.log(name,fen)
for(const move of result.moves.slice(0,5)){
  console.log(move.san,move.uci,(move.p*100).toFixed(3)+'%')
}
