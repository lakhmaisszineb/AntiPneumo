import { useEffect, useState } from 'react'
import { ArrowDown, ArrowRight, Building2, Cpu, Network } from 'lucide-react'
import { loadTrainingHistory } from '../services/api'
import type { TrainingHistoryEntry } from '../types/api'
import { useApp } from '../contexts/AppContext'

export default function Federated() {
  const { t, language } = useApp()
  const [history,setHistory]=useState<TrainingHistoryEntry[]|null>(null)
  useEffect(()=>{loadTrainingHistory().then(setHistory)},[])
  const latest=history?.[history.length-1]
  return <div>
    <div className="page-heading"><p className="eyebrow">FedAvg Workflow</p><h1>{t('federated')}</h1></div>
    <section className="panel workflow-panel">
      <div className="workflow"><div className="workflow-node global"><Cpu/><strong>Global Model</strong></div><ArrowDown/><div className="workflow-node"><Network/><strong>{t('coordinator')}</strong></div><div className="clients-row">{[1,2,3].map(i=><div className="workflow-node" key={i}><Building2/><strong>Client {i}</strong><small>{language==='fr'?'Hôpital simulé':'Simulated hospital'}</small></div>)}</div></div>
      <div className="workflow-steps"><span>1. {t('localTraining')}</span><ArrowRight/><span>2. {t('transmission')}</span><ArrowRight/><span>3. FedAvg</span><ArrowRight/><span>4. {t('redistribution')}</span></div>
    </section>
    <div className="info-banner">{t('startNoApi')}</div>
    <section className="panel"><div className="panel-header"><div><p className="eyebrow">{t('validationMetrics')}</p><h2>{language==='fr'?'Historique des métriques disponibles':'Available metrics history'}</h2></div></div>
      {!history?.length?<div className="empty-state">{t('noData')}</div>:<div className="round-list">{history.map(entry=>{const isLatest=entry.round_id===latest?.round_id; return <article className="round-card" key={`${entry.round_id}-${entry.run_id??''}`}><header><strong>Round {entry.round_id}</strong>{isLatest&&<span className="tag">{t('latest')}</span>}</header><div className="client-metrics">{Object.entries(entry.client_metrics).map(([client,m])=><div key={client}><h3>{client}</h3><dl><div><dt>{t('trainingLoss')}</dt><dd>{typeof m.train_loss==='number'?m.train_loss.toFixed(4):'—'}</dd></div><div><dt>{language==='fr'?'Perte de validation':'Validation loss'}</dt><dd>{typeof m.validation_loss==='number'?m.validation_loss.toFixed(4):'—'}</dd></div><div><dt>{language==='fr'?'Accuracy validation':'Validation accuracy'}</dt><dd>{typeof m.validation_accuracy==='number'?`${(m.validation_accuracy*100).toFixed(2)}%`:'—'}</dd></div><div><dt>{language==='fr'?'F1 validation':'Validation F1'}</dt><dd>{typeof m.validation_f1==='number'?m.validation_f1.toFixed(4):'—'}</dd></div></dl></div>)}</div></article>})}</div>}
    </section>
  </div>
}
