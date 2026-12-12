export type HealthResponse = { status: string; model_loaded: boolean }
export type ModelInfo = { model_path: string; image_size: number; classes: string[]; model_loaded: boolean }
export type PredictionResponse = { class_name: 'NORMAL' | 'PNEUMONIA'; confidence: number; probabilities: Record<string, number> }
export type TrainingStatus = { state: string; current_round: number; metrics: unknown[] }
export type ClientMetric = Record<string, number | number[][] | undefined>
export type TrainingHistoryEntry = { run_id?: string; round_id: number; client_metrics: Record<string, Record<string, number | number[][]>> }
export type ComparisonMethod = { accuracy?: number; loss?: number; precision?: number; precision_pneumonia?: number; recall?: number; recall_pneumonia?: number; f1?: number; f1_pneumonia?: number; macro_f1?: number; normal_recall?: number; confusion_matrix?: number[][]; training_time_seconds?: number; classification_report?: Record<string, unknown> }
export type ComparisonResults = { conditions: Record<string, string | number | boolean>; methods: Record<string, ComparisonMethod>; learning_curves?: Record<string, unknown[]>; test_usage?: string; distributed_status?: string }
