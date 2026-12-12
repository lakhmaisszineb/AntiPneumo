import type { HealthResponse, ModelInfo, PredictionResponse, TrainingStatus, TrainingHistoryEntry, ComparisonResults } from '../types/api'

export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') || 'http://127.0.0.1:8001'

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`)
  if (!response.ok) throw new Error(`HTTP ${response.status}`)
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
      let detail = `HTTP ${response.status}`
      try { const body = await response.json() as { detail?: string }; if (body.detail) detail = body.detail } catch { /* keep status */ }
      throw new Error(detail)
    }
    return response.json() as Promise<PredictionResponse>
  },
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
