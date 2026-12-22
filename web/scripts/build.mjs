import {copyFile,mkdir,readFile,rm,writeFile} from 'node:fs/promises'
import {createHash} from 'node:crypto'
import {basename,extname} from 'node:path'
import {build} from 'esbuild'
import {kernel} from './kernel.mjs'
import {models,verified} from './files.mjs'

// All URLs used by the player are relative to the project site, including
// those resolved in the worker. Only the three published files go to Pages.
await rm('dist',{recursive:true,force:true})
await mkdir('dist/weights',{recursive:true})
for(const spec of Object.values(models)){
  await writeFile('dist/weights/'+spec.file,new Uint8Array(await verified(spec,true)))
}
const bytes=await kernel()
const wasm='linear-'+createHash('sha256').update(bytes).digest('hex').slice(0,12)+'.wasm'
await writeFile('dist/'+wasm,bytes)

async function bundle(entry,define){
  const {metafile}=await build({
    entryPoints:[entry],bundle:true,minify:true,metafile:true,format:'iife',
    target:['chrome103','safari16','firefox103'],outdir:'dist',
    entryNames:'[name]-[hash]',loader:{'.woff2':'file'},legalComments:'inline',define
  })
  return Object.fromEntries(Object.keys(metafile.outputs).map(f=>[extname(f),basename(f)]))
}
const worker=await bundle('src/worker.js',{WASM_URL:JSON.stringify('./'+wasm)})
const app=await bundle('src/entry.jsx',{WORKER_URL:JSON.stringify('./'+worker['.js'])})
const template=await readFile('index.html','utf8')
await writeFile('dist/index.html',template.replace('APP_JS',app['.js']).replace('APP_CSS',app['.css']))
await copyFile('../docs/figures/banner.jpg','dist/banner.jpg')
await copyFile('icon.svg','dist/icon.svg')

const packages=['chess.js','three','react','react-dom','scheduler',
  '@fontsource-variable/hanken-grotesk','@fontsource-variable/newsreader','@fontsource/ibm-plex-mono']
const licenses=await Promise.all(packages.map(async name=>
  name+'\n'+await readFile('node_modules/'+name+'/LICENSE','utf8')))
await writeFile('dist/licenses.txt',[
  'Googol En Passant\nRiver Dowdy\nhttps://github.com/Rivercraft911/GoogolEnPassant',
  'Puzzle positions from ChessBench and the Lichess puzzle database.\nhttps://database.lichess.org/#puzzles\nhttps://github.com/google-deepmind/searchless_chess',
  'Pawn\nhttps://github.com/d3xvn/pawn\n'+await readFile('../licenses/Pawn.txt','utf8'),
  'TinyPawn\nhttps://github.com/Xtardy/tinypawn\n'+await readFile('../licenses/TinyPawn.txt','utf8'),
  ...licenses
].join('\n\n'))
console.log('Built dist/index.html and',worker['.js'])
