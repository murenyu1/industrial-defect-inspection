// 与 docs/api-contract.yaml 一一对应；契约变更先改 yaml 再改这里。

export type Detector = 'yolov8n' | 'yolov11n'

export interface BBox {
  x1: number
  y1: number
  x2: number
  y2: number
  label: string
  confidence: number
  source: 'yolo' | 'pseudo'
}

export type Route = 'known_defect' | 'unknown_defect' | 'normal'

export interface AnomalyResult {
  score: number
  is_anomaly: boolean
  heatmap_url: string | null
}

export interface LatencyMs {
  detection: number
  anomaly: number
  vlm: number
}

export type Severity = 'none' | 'minor' | 'moderate' | 'severe'
export type VlmStatus = 'ok' | 'failed' | 'disabled'

export interface Report {
  id: string
  summary: string
  severity: Severity
  suggestions: string[]
  vlm_status: VlmStatus
  created_at: string
}

export interface DetectionResult {
  image_id: string
  route: Route
  boxes: BBox[]
  anomaly: AnomalyResult | null
  report: Report | null
  latency_ms: LatencyMs
}

export type TaskStatus = 'pending' | 'running' | 'succeeded' | 'failed'

export interface BatchTask {
  task_id: string
  status: TaskStatus
  progress: number
  total: number
  finished: number
  results: DetectionResult[]
}

export interface HealthResp {
  status: string
  models: Record<'yolov8n' | 'yolov11n' | 'efficientad' | 'vlm', boolean>
}

export type ReviewDecision = 'approved' | 'modified' | 'rejected'

export interface ReviewRequest {
  image_id: string
  decision: ReviewDecision
  boxes: BBox[]
}

export interface ReviewHistoryItem {
  image_id: string
  decision: ReviewDecision
  ts?: string
  boxes: BBox[]
}

export interface ReportsPage {
  total: number
  page: number
  page_size: number
  items: Report[]
}

export const ROUTE_TEXT: Record<Route, string> = {
  known_defect: '已知缺陷',
  unknown_defect: '疑似未知缺陷',
  normal: '正常',
}

export const ROUTE_TYPE: Record<Route, 'danger' | 'warning' | 'success'> = {
  known_defect: 'danger',
  unknown_defect: 'warning',
  normal: 'success',
}

export const SEVERITY_TEXT: Record<Severity, string> = {
  none: '无缺陷',
  minor: '轻微',
  moderate: '中等',
  severe: '严重',
}