import { useEffect, useState } from 'react'
import { Activity, BrainCircuit, Database, Server, Users } from 'lucide-react'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Legend } from 'recharts'
import { API_BASE_URL, api, loadComparisonResults } from '../services/api'
import type { ComparisonResults, ModelInfo } from '../types/api'
import { useApp } from '../contexts/AppContext'
import StatusBadge from '../components/StatusBadge'

export default function Dashboard() {
  const { t, language } = useApp()
  const [results, setResults] = useState<ComparisonResults|null>(null)
  const [model, setModel] = useState<ModelInfo|null>(null)
  const [backendStatus, setBackendStatus] = useState<'unknown'|'online'|'offline'>('unknown')

  useEffect(() => {
    api.health().then(() => setBackendStatus('online')).catch(() => setBackendStatus('offline'))
    api.modelInfo().then(setModel).catch(() => setModel(null))
    loadComparisonResults().then(setResults)
  }, [])

  const chart = results ? Object.entries(results.methods).map(([name, m]) => ({ name: name.replaceAll('_', ' '), accuracy: Number(((m.accuracy ?? 0)*100).toFixed(2)), normalRecall: Number(((m.normal_recall ?? 0)*100).toFixed(2)) })) : []
  const rounds = results?.conditions?.rounds ?? 1

  return <div>
    <section className="hero-section"><div><p className="eyebrow">AntiPneumo / AI Research</p><h1>{t('overview')}</h1><p>{language === 'fr' ? 'Plateforme de détection expérimentale et de monitoring fédéré.' : 'Experimental detection platform and federated monitoring.'}</p></div><img src="/logo.png" alt="AntiPneumo logo"/></section>
    <section className="metric-grid">
      <article className="metric-card"><Server/><div><span>{t('backend')}</span><strong><StatusBadge status={backendStatus} label={backendStatus==='unknown'?t('notVerified'):backendStatus==='online'?t('online'):t('offline')}/></strong></div></article>
      <article className="metric-card"><BrainCircuit/><div><span>{t('model')}</span><strong><StatusBadge status={model?.model_loaded?'loaded':model?'missing':'not_verified'} label={model?.model_loaded?t('modelLoaded'):model?t('modelMissing'):t('notVerified')}/></strong></div></article>
      <article className="metric-card"><Users/><div><span>{t('simulatedClients')}</span><strong>3</strong></div></article>
      <article className="metric-card"><Activity/><div><span>{t('rounds')}</span><strong>{String(rounds)}</strong></div></article>
    </section>

    <section className="dashboard-grid">
      <article className="panel"><div className="panel-header"><div><p className="eyebrow">Test</p><h2>{t('testMetrics')}</h2></div></div>{results ? <div className="comparison-chart"><ResponsiveContainer width="100%" height={280}><BarChart data={chart}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="name"/><YAxis domain={[0,100]} unit="%"/><Tooltip/><Legend/><Bar dataKey="accuracy" name={language==='fr'?'Accuracy':'Accuracy'} fill="#218C74" radius={[6,6,0,0]}/></BarChart></ResponsiveContainer></div> : <div className="empty-state">{t('noData')}</div>}</article>
      <article className="panel"><div className="panel-header"><div><p className="eyebrow">System</p><h2>{t('architecture')}</h2></div></div><div className="architecture-mini"><span>3 {t('simulatedClients').toLowerCase()}</span><b>→</b><span>CNN</span><b>→</b><span>Kafka</span><b>→</b><span>FedAvg</span></div><ul className="detail-list"><li><Database/> {t('classes')}: {model?.classes?.join(', ') ?? 'NORMAL, PNEUMONIA'}</li><li><Activity/> {t('imageSize')}: {model?.image_size ?? 128} × {model?.image_size ?? 128}</li><li><Server/> {t('backend')}: {API_BASE_URL}</li></ul></article>
    </section>
  </div>
}

