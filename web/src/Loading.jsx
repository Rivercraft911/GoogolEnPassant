import React,{useSyncExternalStore} from 'react'
import specs from '../models.json'
import {downloads,subscribe} from './inference.js'
import {roster} from './chess-client.js'

export default function Loading(){
  const models=useSyncExternalStore(subscribe,downloads)
  return <div className="weight-status" role="status">{models.length>0&&
    <>Loading {models.map(k=>roster[k].name).join(', ')} · {(models.reduce((sum,k)=>sum+specs[k].bytes,0)/1e6).toFixed(1)} MB</>
  }</div>
}
