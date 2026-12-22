// Exercise the uploaded layout under a project prefix, or check a live Pages URL.
import assert from 'node:assert/strict'
import {chromium} from 'playwright-core'
import {createServer} from 'node:http'
import {readFile} from 'node:fs/promises'
import {extname} from 'node:path'
import {once} from 'node:events'
import {models} from '../scripts/files.mjs'

const types={'.html':'text/html','.css':'text/css','.js':'text/javascript',
  '.wasm':'application/wasm','.woff2':'font/woff2','.jpg':'image/jpeg','.svg':'image/svg+xml'}
const server=createServer(async(req,res)=>{
  const path=new URL(req.url,'http://localhost').pathname
  const file=path.slice('/GoogolEnPassant/'.length)||'index.html'
  if(!path.startsWith('/GoogolEnPassant/')||!/^(weights\/)?[\w.-]+$/.test(file)){
    res.writeHead(404).end()
    return
  }
  try{
    const bytes=await readFile(new URL('../dist/'+file,import.meta.url))
    res.writeHead(200,{'Content-Type':types[extname(file)]||'application/octet-stream'})
    res.end(bytes)
  }catch{res.writeHead(404).end()}
})
async function preview(){
  server.listen(0,'127.0.0.1')
  await once(server,'listening')
  return 'http://127.0.0.1:'+server.address().port+'/GoogolEnPassant/'
}
const base=process.argv[2]||await preview()
let browser
try{
  browser=await chromium.launch({channel:'chrome',args:['--enable-unsafe-swiftshader']})
  const page=await browser.newPage({reducedMotion:'reduce',viewport:{width:1320,height:820}})
  const errors=[],files=[]
  page.on('pageerror',e=>errors.push(e.message))
  page.on('request',r=>{
    if(r.method()!=='GET'||!r.url().startsWith(base))errors.push(r.method()+' '+r.url())
  })
  page.on('response',r=>{
    if(!r.ok()&&r.status()!==304)errors.push(r.status()+' '+r.url())
    if(r.url().endsWith('.safetensors'))files.push(r.url().split('/').pop())
  })
  page.setDefaultTimeout(25000)
  const click=name=>page.getByRole('button',{name,exact:true}).click()
  const route=hash=>page.goto(base+'#'+hash)
  await page.goto(base)
  await page.getByRole('button',{name:'Play as Black'}).waitFor()
  assert.equal(files.length,0)
  for(const name of ['Blunder','Book','Holy Hell']){
    await click(name)
    await click('Play as Black')
    await page.locator('.ct-status').getByText(/played 1\. d4/).waitFor()
    if(name!=='Holy Hell')await click('New game')
  }
  await click('Compare')
  await page.locator('.ct-prefs').waitFor()
  assert.deepEqual(files.sort(),Object.values(models).map(x=>x.file).sort())
  await click('Trace Holy Hell 1M')
  await click('Open block 2 of pass 1')
  const heads=page.getByLabel('Head in 3D',{exact:true})
  await heads.waitFor()
  assert.equal(await heads.locator('option').count(),20)
  await heads.selectOption({index:19})
  await page.locator('.nx-error').waitFor({state:'hidden'})
  await click('Calculations')
  await page.locator('.inside-foot').getByText(/9,882,134 parameters/).waitFor()
  await page.setViewportSize({width:375,height:800})
  for(const [path,selector] of [
    ['models','.md-atlas'],['scale','#training-step'],['results','.mn-plot'],
    ['results?test=progress&version=V65','a[href$="/docs/results/v65.md"]'],
    ['results?test=puzzles&length=missed&budget=180','a[href*="puzzle=AF0s7"]'],
    ['overview?puzzle=AF0s7','.ct-citation']
  ]){
    await route(path)
    await page.locator('main '+selector).first().waitFor()
    await page.evaluate(()=>document.fonts.ready)
    await page.waitForFunction(()=>document.documentElement.scrollWidth<=innerWidth,null,{timeout:3000})
  }
  await click('Show solution')
  await page.locator('.ct-puzzle-grades').waitFor()
  await route('inside?puzzle=AF0s7')
  await page.locator('.nx').getByText('Rxh6+',{exact:true}).first().waitFor()
  assert.equal(await page.getByLabel('Position to explain').locator('option:checked').textContent(),'Mate in four')
  assert.deepEqual(errors,[])
  console.log('All three models played. Comparison, inspection, results and puzzle review passed.')
}finally{
  await browser?.close()
  server.close()
}
