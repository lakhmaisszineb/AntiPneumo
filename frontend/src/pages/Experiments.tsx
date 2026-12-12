import { useEffect, useState } from 'react'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Legend, LineChart, Line } from 'recharts'
import { loadComparisonResults } from '../services/api'
import type { ComparisonResults } from '../types/api'
import { useApp } from '../contexts/AppContext'

export default function Experiments() {
  const { t }=useApp(); const [results,setResults]=useState<ComparisonResults|null>(null)
  useEffect(()=>{loadComparisonResults().then(setResults)},[])
  const chart=results?Object.entries(results.methods).map(([name,m])=>({name: name.replaceAll('_',' '), accuracy:(m.accuracy??0)*100, macroF1:(m.macro_f1??0)*100, normalRecall:(m.normal_recall??0)*100})) : []
  const learning=results?.learning_curves?.centralized as Array<{epoch?:number;train_loss?:number}>|undefined
  const curve=learning?.map(x=>({epoch:x.epoch,loss:x.train_loss}))??[]
  return <div><div className="page-heading"><p className="eyebrow">{t('scientificBenchmark')}</p><h1>{t('experiments')}</h1></div>
  {!results?<div className="panel empty-state">{t('noData')}</div>:<>
    <section className="panel"><div className="panel-header"><div><p className="eyebrow">Test</p><h2>{t('testMetrics')}</h2></div></div>{results.test_usage&&<p className="muted-note">{results.test_usage}</p>}<div className="chart-box"><ResponsiveContainer width="100%" height={320}><BarChart data={chart}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="name"/><YAxis domain={[0,100]} unit="%"/><Tooltip/><Legend/><Bar dataKey="accuracy" name="Accuracy" fill="#218C74" radius={[6,6,0,0]}/><Bar dataKey="macroF1" name="Macro F1" fill="#F28C28" radius={[6,6,0,0]}/><Bar dataKey="normalRecall" name="NORMAL recall" fill="#145A46" radius={[6,6,0,0]}/></BarChart></ResponsiveContainer></div></section>
    <section className="experiment-grid">{Object.entries(results.methods).map(([name,m])=><article className="panel experiment-card" key={name}><h2>{name.replaceAll('_',' ').replace('local client','Local client').replace('federated','Federated').replace('centralized','Centralized')}</h2><div className="metric-table"><div><span>{t('accuracy')}</span><strong>{m.accuracy!==undefined?`${(m.accuracy*100).toFixed(2)}%`:'—'}</strong></div><div><span>{t('precisionPneumonia')}</span><strong>{(m.precision_pneumonia ?? m.precision)!==undefined?`${((m.precision_pneumonia ?? m.precision)!*100).toFixed(2)}%`:'—'}</strong></div><div><span>{t('recallPneumonia')}</span><strong>{(m.recall_pneumonia ?? m.recall)!==undefined?`${((m.recall_pneumonia ?? m.recall)!*100).toFixed(2)}%`:'—'}</strong></div><div><span>{t('f1Pneumonia')}</span><strong>{(m.f1_pneumonia ?? m.f1)!==undefined?`${((m.f1_pneumonia ?? m.f1)!*100).toFixed(2)}%`:'—'}</strong></div><div><span>{t('macroF1')}</span><strong>{m.macro_f1!==undefined?`${(m.macro_f1*100).toFixed(2)}%`:'—'}</strong></div><div><span>{t('normalRecall')}</span><strong>{m.normal_recall!==undefined?`${(m.normal_recall*100).toFixed(2)}%`:'—'}</strong></div><div><span>{t('trainingTime')}</span><strong>{m.training_time_seconds!==undefined?`${m.training_time_seconds.toFixed(1)} s`:'—'}</strong></div></div>{m.confusion_matrix&&<div className="confusion"><h3>{t('confusionMatrix')}</h3><table><thead><tr><th/><th>NORMAL</th><th>PNEUMONIA</th></tr></thead><tbody>{m.confusion_matrix.map((row,i)=><tr key={i}><th>{i===0?t('actualNormal'):t('actualPneumonia')}</th>{row.map((v,j)=><td key={j}>{v}</td>)}</tr>)}</tbody></table></div>}</article>)}</section>
    {curve.length>0&&<section className="panel"><div className="panel-header"><h2>{t('centralizedCurve')}</h2></div><div className="chart-box"><ResponsiveContainer width="100%" height={280}><LineChart data={curve}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="epoch"/><YAxis/><Tooltip/><Legend/><Line type="monotone" dataKey="loss" name={t('trainingLoss')} stroke="#F28C28" strokeWidth={3}/></LineChart></ResponsiveContainer></div></section>}
  </>}
  </div>
}
