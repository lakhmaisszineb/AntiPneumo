import { useEffect, useState } from 'react'
import { Boxes, Cpu, Radio, Server, Activity } from 'lucide-react'
import { api, loadTrainingHistory } from '../services/api'
import type { ModelInfo, TrainingHistoryEntry } from '../types/api'
import StatusBadge from '../components/StatusBadge'
import { useApp } from '../contexts/AppContext'

export default function Monitoring() {
  const {t}=useApp(); const [model,setModel]=useState<ModelInfo|null>(null); const [history,setHistory]=useState<TrainingHistoryEntry[]|null>(null); const [backendStatus,setBackendStatus]=useState<'online'|'offline'|'unknown'>('unknown')
  useEffect(()=>{api.health().then(()=>setBackendStatus('online')).catch(()=>setBackendStatus('offline'));api.modelInfo().then(setModel).catch(()=>setModel(null));loadTrainingHistory().then(setHistory)},[])
  const components=[{name:'Backend API',icon:<Server/>,status:backendStatus,label:backendStatus==='unknown'?t('notVerified'):backendStatus==='online'?t('online'):t('offline')},{name:'Global Model',icon:<Cpu/>,status:model?.model_loaded?'loaded':model?'missing':'not_verified',label:model?.model_loaded?t('modelLoaded'):model?t('modelMissing'):t('notVerified')},{name:'Kafka',icon:<Radio/>,status:'not_verified',label:t('notVerified')},{name:'Spark Streaming',icon:<Activity/>,status:'not_verified',label:t('notVerified')},{name:'Training metrics',icon:<Boxes/>,status:history?.length?'loaded':'not_verified',label:history?.length?(t('validationMetrics')+` — ${history.length}`):t('notVerified')}]
  return <div><div className="page-heading"><p className="eyebrow">Infrastructure</p><h1>{t('monitoring')}</h1></div><section className="monitor-grid">{components.map(c=><article className="panel monitor-card" key={c.name}><div className="monitor-icon">{c.icon}</div><div><h2>{c.name}</h2><StatusBadge status={c.status as never} label={c.label}/></div></article>)}</section><section className="panel"><div className="panel-header"><h2>{t('validationMetrics')}</h2></div>{history?.length?<div className="timeline">{history.map(h=><div key={`${h.round_id}-${h.run_id}`}><span>R{h.round_id}</span><strong>{Object.keys(h.client_metrics).length} {t('simulatedClients')}</strong></div>)}</div>:<div className="empty-state">{t('noData')}</div>}</section></div>
}
