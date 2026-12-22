import {readFile,writeFile,mkdir} from 'node:fs/promises'
import {createHash} from 'node:crypto'
import {fileURLToPath} from 'node:url'
import {resolve} from 'node:path'

export const project = new URL('../',import.meta.url)
export const models = JSON.parse(await readFile(new URL('models.json',project),'utf8'))
const release='https://github.com/Rivercraft911/GoogolEnPassant/releases/download/checkpoints-v65/'

export async function verified(spec, fetchIfMissing=false) {
  const path=new URL('.weights/'+spec.file,project)
  let data, downloaded=false
  try { data=await readFile(path) }
  catch(error) {
    if(error.code!=='ENOENT'||!fetchIfMissing) throw error
    const response=await fetch(release+spec.file)
    if(!response.ok) throw Error(spec.file+' download failed ('+response.status+')')
    data=Buffer.from(await response.arrayBuffer())
    downloaded=true
  }
  if(data.length!==spec.bytes||createHash('sha256').update(data).digest('hex')!==spec.sha256)
    throw Error('Checkpoint verification failed for '+spec.file)
  if(downloaded){
    await mkdir(new URL('.weights/',project),{recursive:true})
    await writeFile(path,data)
  }
  return new Uint8Array(data).buffer
}

if(process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  for(const spec of Object.values(models)){
    await verified(spec,true)
    console.log('Verified',spec.file)
  }
}
