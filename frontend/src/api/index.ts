import axios from 'axios'
import type {
  BatchTask, DetectionResult, HealthResp, ReportsPage, Report,
  ReviewRequest, ReviewHistoryItem, AnomalyResult, BBox, Detector,
} from './types'

const http = axios.create({ baseURL: '/', timeout: 120000 })

export async function getHealth(): Promise<HealthResp> {
  const { data } = await http.get<HealthResp>('/api/health')
  return data
}

export async function detect(params: {
  file: File
  detector?: Detector
  enableAnomaly?: boolean
  enableVlm?: boolean
}): Promise<DetectionResult> {
  const form = new FormData()
  form.append('image', params.file)
  form.append('detector', params.detector ?? 'yolov8n')
  form.append('enable_anomaly', String(params.enableAnomaly ?? true))
  form.append('enable_vlm', String(params.enableVlm ?? true))
  const { data } = await http.post<DetectionResult>('/api/detect', form)
  return data
}

export async function createBatch(files: File[], detector: Detector): Promise<string> {
  const form = new FormData()
  files.forEach((f) => form.append('images', f))
  form.append('detector', detector)
  const { data } = await http.post<BatchTask>('/api/tasks/batch', form)
  return data.task_id
}

export async function getTask(taskId: string): Promise<BatchTask> {
  const { data } = await http.get<BatchTask>(`/api/tasks/${taskId}`)
  return data
}

export async function analyzeAnomaly(file: File, category: string): Promise<AnomalyResult> {
  const form = new FormData()
  form.append('image', file)
  form.append('category', category)
  const { data } = await http.post<AnomalyResult>('/api/anomaly', form)
  return data
}

export async function pseudoLabel(file: File): Promise<{ image_id: string; candidates: BBox[] }> {
  const form = new FormData()
  form.append('image', file)
  const { data } = await http.post<{ image_id: string; candidates: BBox[] }>('/api/weak/pseudo-label', form)
  return data
}

export async function submitReview(body: ReviewRequest): Promise<void> {
  await http.post('/api/weak/review', body)
}

export async function getReviews(limit = 20): Promise<{ total: number; items: ReviewHistoryItem[] }> {
  const { data } = await http.get<{ total: number; items: ReviewHistoryItem[] }>('/api/weak/reviews', {
    params: { limit },
  })
  return data
}

export async function listReports(page = 1): Promise<ReportsPage> {
  const { data } = await http.get<ReportsPage>('/api/reports', { params: { page, page_size: 20 } })
  return data
}

export async function getReport(id: string): Promise<Report> {
  const { data } = await http.get<Report>(`/api/reports/${id}`)
  return data
}

export function reportExportUrl(id: string): string {
  return `/api/reports/${id}/export`
}
