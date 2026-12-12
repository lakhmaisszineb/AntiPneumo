import type { HealthResponse, ModelInfo, PredictionResponse, TrainingStatus, TrainingHistoryEntry, ComparisonResults, ArchitectureConfig, ArchitectureSummary, ClientConfig, DatasetInfo, ExperimentConfig, TrainingRun, ModelVersion, PartitionPreview } from '../types/api'

export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') || 'http://127.0.0.1:8001'

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`)
  if (!response.ok) throw await responseError(response)
  return response.json() as Promise<T>
}

async function responseError(response: Response) {
  let detail = `HTTP ${response.status}`
  try { const body = await response.json() as {detail?:string}; if (body.detail) detail = body.detail } catch { /* keep status */ }
  return new Error(detail)
}

async function sendJson<T>(path:string, method:string, payload?:unknown):Promise<T> {
  const response=await fetch(`${API_BASE_URL}${path}`,{method,headers:{'Content-Type':'application/json'},body:payload===undefined?undefined:JSON.stringify(payload)})
  if(!response.ok) throw await responseError(response)
  return response.json() as Promise<T>
}

export const api = {
  health: () => getJson<HealthResponse>('/health'),
  modelInfo: () => getJson<ModelInfo>('/api/model/info'),
  trainingStatus: () => getJson<TrainingStatus>('/api/training/status'),
  trainingMetrics: () => getJson<TrainingHistoryEntry[]>('/api/training/metrics'),
  predict: async (file: File): Promise<PredictionResponse> => {
    const form = new FormData()
    form.append('file', file)
    const response = await fetch(`${API_BASE_URL}/api/predict`, { method: 'POST', body: form })
    if (!response.ok) {
      throw await responseError(response)
    }
    return response.json() as Promise<PredictionResponse>
  },
  architecture: () => getJson<ArchitectureSummary>('/api/config/architecture'),
  defaultArchitecture: () => getJson<ArchitectureSummary>('/api/config/architecture/default'),
  validateArchitecture: (config:ArchitectureConfig) => sendJson<ArchitectureSummary>('/api/config/architecture/validate','POST',config),
  saveArchitecture: (config:ArchitectureConfig) => sendJson<ArchitectureSummary>('/api/config/architecture','PUT',config),
  clients: (datasetId?:string,version?:string) => getJson<ClientConfig[]>(`/api/clients${datasetId?`?dataset_id=${encodeURIComponent(datasetId)}${version?`&version=${encodeURIComponent(version)}`:''}`:''}`),
  addClient: (client:Pick<ClientConfig,'client_id'|'name'|'active'|'local_epochs'|'batch_size'>) => sendJson<ClientConfig>('/api/clients','POST',client),
  updateClient: (id:string,updates:Partial<ClientConfig>) => sendJson<ClientConfig>(`/api/clients/${encodeURIComponent(id)}`,'PATCH',updates),
  deleteClient: async (id:string) => { const response=await fetch(`${API_BASE_URL}/api/clients/${encodeURIComponent(id)}`,{method:'DELETE'});if(!response.ok)throw await responseError(response);return response.json() },
  datasets: () => getJson<DatasetInfo[]>('/api/datasets'),
  datasetDetails: (id:string,version:string) => getJson<DatasetInfo>(`/api/datasets/${encodeURIComponent(id)}/${encodeURIComponent(version)}`),
  partitionPreview: (datasetId:string,version:string,strategy:string) => getJson<PartitionPreview>(`/api/datasets/partition-preview?${new URLSearchParams({dataset_id:datasetId,version,strategy})}`),
  uploadDataset: async (datasetId:string,split:string,label:string,clientId:string,files:File[]) => {
    const form=new FormData();files.forEach(file=>form.append('files',file))
    const query=new URLSearchParams({dataset_id:datasetId,split,label});if(clientId)query.set('client_id',clientId)
    const response=await fetch(`${API_BASE_URL}/api/datasets/upload?${query}`,{method:'POST',body:form});if(!response.ok)throw await responseError(response);return response.json() as Promise<DatasetInfo>
  },
  uploadDatasetZip: async(datasetId:string,file:File)=>{const form=new FormData();form.append('file',file);const query=new URLSearchParams({dataset_id:datasetId});const response=await fetch(`${API_BASE_URL}/api/datasets/upload-zip?${query}`,{method:'POST',body:form});if(!response.ok)throw await responseError(response);return response.json() as Promise<DatasetInfo>},
  deleteDataset: async(id:string,version:string)=>{const response=await fetch(`${API_BASE_URL}/api/datasets/${encodeURIComponent(id)}/${encodeURIComponent(version)}?confirmed=true`,{method:'DELETE'});if(!response.ok)throw await responseError(response);return response.json()},
  reassignDataset:(id:string,version:string,assignments:Record<string,string|null>)=>sendJson<DatasetInfo>(`/api/datasets/${encodeURIComponent(id)}/${encodeURIComponent(version)}/reassign`,'POST',{assignments}),
  startExperiment:(config:ExperimentConfig)=>sendJson<TrainingRun>('/api/experiments','POST',config),
  experiments:()=>getJson<TrainingRun[]>('/api/experiments'),
  experiment:(id:string)=>getJson<TrainingRun>(`/api/experiments/${encodeURIComponent(id)}`),
  stopExperiment:(id:string)=>sendJson<TrainingRun>(`/api/experiments/${encodeURIComponent(id)}/stop`,'POST'),
  models:()=>getJson<ModelVersion[]>('/api/models'),
  activateModel:(id:string)=>sendJson<ModelVersion>(`/api/models/${encodeURIComponent(id)}/activate`,'POST'),
}

export async function loadComparisonResults(): Promise<ComparisonResults | null> {
  try {
    const response = await fetch('/data/comparative_results.json')
    if (!response.ok) return null
    const raw = await response.json() as Record<string, unknown>
    // The checked-in report uses experiment_conditions/results; accept the earlier UI shape too.
    return {
      conditions: (raw.experiment_conditions ?? raw.conditions ?? {}) as ComparisonResults['conditions'],
      methods: (raw.results ?? raw.methods ?? {}) as ComparisonResults['methods'],
      learning_curves: raw.learning_curves as ComparisonResults['learning_curves'],
      test_usage: raw.test_usage as string | undefined,
      distributed_status: raw.distributed_status as string | undefined,
    }
  } catch { return null }
}

export async function loadTrainingHistory(): Promise<TrainingHistoryEntry[] | null> {
  try { const response = await fetch('/data/training_history.json'); if (!response.ok) return null; return response.json() } catch { return null }
}
