import { useRef, useState } from 'react'
import { UploadCloud, RotateCcw, ShieldCheck, LoaderCircle } from 'lucide-react'
import { api } from '../services/api'
import type { PredictionResponse } from '../types/api'
import { useApp } from '../contexts/AppContext'

const allowed = ['image/jpeg','image/png','image/webp']

export default function Detection() {
  const { t, language } = useApp()
  const input = useRef<HTMLInputElement>(null)
  const [file, setFile] = useState<File|null>(null)
  const [preview, setPreview] = useState<string|null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string|null>(null)
  const [result, setResult] = useState<PredictionResponse|null>(null)
  const [drag, setDrag] = useState(false)

  function choose(selected: File) {
    setError(null); setResult(null)
    if (!allowed.includes(selected.type)) { setError(t('invalidFormat')); return }
    if (selected.size > 10*1024*1024) { setError(t('tooLarge')); return }
    if (preview) URL.revokeObjectURL(preview)
    setFile(selected); setPreview(URL.createObjectURL(selected))
  }
  function reset() { if (preview) URL.revokeObjectURL(preview); setFile(null); setPreview(null); setError(null); setResult(null); if(input.current) input.current.value='' }
  async function predict() {
    if (!file) return
    setLoading(true); setError(null); setResult(null)
    try { setResult(await api.predict(file)) } catch (e) {
      const message = e instanceof Error ? e.message : ''
      if (/Failed to fetch|NetworkError/i.test(message)) setError(t('backendUnavailable'))
      else if (/503|model/i.test(message)) setError(t('modelUnavailable'))
      else if (/400|unreadable/i.test(message)) setError(t('unreadable'))
      else setError(message || t('backendUnavailable'))
    } finally { setLoading(false) }
  }

  return <div>
    <div className="page-heading"><p className="eyebrow">AI Inference</p><h1>{language==='fr'?'Détection de pneumonie':'Pneumonia Detection'}</h1></div>
    <div className="detection-layout">
      <section className="panel upload-panel">
        <div className="mode-tabs"><button className="active">{t('apiMode')}</button><button disabled title={t('localUnavailable')}>{t('localMode')} — {t('localUnavailable')}</button></div>
        <div className={drag?'drop-zone drag':'drop-zone'} onDragOver={e=>{e.preventDefault();setDrag(true)}} onDragLeave={()=>setDrag(false)} onDrop={e=>{e.preventDefault();setDrag(false);const f=e.dataTransfer.files[0];if(f)choose(f)}}>
          {preview ? <img className="xray-preview" src={preview} alt="X-ray preview"/> : <><UploadCloud/><h3>{t('uploadTitle')}</h3><p>{t('uploadHelp')}</p></>}
          <input ref={input} type="file" accept="image/jpeg,image/png,image/webp" onChange={e=>e.target.files?.[0]&&choose(e.target.files[0])}/>
        </div>
        {error && <div className="alert error" role="alert">{error}</div>}
        <div className="action-row"><button className="primary-button" disabled={!file||loading} onClick={predict}>{loading?<LoaderCircle className="spin"/>:<ShieldCheck/>}{loading?(language==='fr'?'Analyse…':'Analyzing…'):t('predict')}</button><button className="secondary-button" disabled={!file&&!preview&&!result&&!error} onClick={reset}><RotateCcw/> {t('reset')}</button></div>
      </section>
      <section className="panel result-panel">
        {!result?<div className="empty-result"><p>{language==='fr'?'Résultat':'Result'}</p><h3>{language==='fr'?'En attente d’une image':'Waiting for an image'}</h3></div>:<div><p className="eyebrow">{t('confidence')}: {(result.confidence*100).toFixed(2)}%</p><h2 className={result.class_name==='NORMAL'?'result-normal':'result-pneumonia'}>{result.class_name}</h2><div className="probability-list">{Object.entries(result.probabilities).map(([name,value])=>{const pct=value*100;return <div key={name}><div><span>{name}</span><strong>{pct.toFixed(2)}%</strong></div><div className="probability-track"><span style={{width:`${pct}%`}}/></div></div>})}</div></div>}
      </section>
    </div>
    <div className="disclaimer">{t('disclaimer')}</div>
  </div>
}
