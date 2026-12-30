<template>
  <AppLayout>
    <el-tabs v-model="tab">
      <!-- ============ 单图检测 ============ -->
      <el-tab-pane label="单图检测" name="single">
        <el-row :gutter="16">
          <el-col :span="9">
            <el-card shadow="never">
              <template #header>输入</template>
              <el-upload drag :auto-upload="false" :show-file-list="false" accept="image/*"
                         :on-change="onPick" style="margin-bottom: 12px">
                <el-icon class="el-icon--upload"><upload-filled /></el-icon>
                <div class="el-upload__text">拖拽或<em>点击选择</em>图片</div>
              </el-upload>
              <el-form label-width="92px">
                <el-form-item label="检测器">
                  <el-radio-group v-model="detector">
                    <el-radio value="yolov8n">YOLOv8n（A）</el-radio>
                    <el-radio value="yolov11n">YOLO11n（B）</el-radio>
                  </el-radio-group>
                </el-form-item>
                <el-form-item label="异常复核">
                  <el-switch v-model="enableAnomaly" />
                </el-form-item>
                <el-form-item label="VLM 报告">
                  <el-switch v-model="enableVlm" />
                </el-form-item>
                <el-form-item>
                  <el-button type="primary" :loading="loading" :disabled="!file" @click="runDetect">
                    开始检测
                  </el-button>
                </el-form-item>
              </el-form>
            </el-card>
          </el-col>

          <el-col :span="15">
            <el-card shadow="never">
              <template #header>
                结果
                <el-tag v-if="result" :type="ROUTE_TYPE[result.route]" style="margin-left: 10px">
                  {{ ROUTE_TEXT[result.route] }}
                </el-tag>
              </template>
              <ResultCanvas v-if="imageUrl" :image-url="imageUrl" :boxes="result?.boxes ?? []"
                            :heatmap-url="result?.anomaly?.heatmap_url ?? null" />
              <el-empty v-else description="上传图片后开始检测" />

              <el-descriptions v-if="result" :column="3" border style="margin-top: 14px" size="small">
                <el-descriptions-item label="检测耗时">{{ result.latency_ms.detection }} ms</el-descriptions-item>
                <el-descriptions-item label="异常分析">{{ result.latency_ms.anomaly }} ms</el-descriptions-item>
                <el-descriptions-item label="VLM">{{ result.latency_ms.vlm }} ms</el-descriptions-item>
                <el-descriptions-item v-if="result.anomaly" label="异常分数">
                  {{ result.anomaly.score.toFixed(3) }}（{{ result.anomaly.is_anomaly ? '异常' : '正常' }}）
                </el-descriptions-item>
                <el-descriptions-item label="缺陷框数">{{ result.boxes.length }}</el-descriptions-item>
              </el-descriptions>

              <el-card v-if="result?.report" shadow="never" style="margin-top: 12px"
                       :body-style="{ background: '#f8f9fb' }">
                <template #header>
                  VLM 质检报告
                  <el-tag size="small" style="margin-left: 8px"
                          :type="result.report.vlm_status === 'ok' ? 'success' : 'info'">
                    {{ result.report.vlm_status === 'ok' ? '生成成功' : '未生成/降级' }}
                  </el-tag>
                  <el-tag size="small" type="warning" style="margin-left: 6px">
                    严重度：{{ SEVERITY_TEXT[result.report.severity] }}
                  </el-tag>
                </template>
                <p style="margin: 0 0 8px">{{ result.report.summary || '（无描述）' }}</p>
                <ul v-if="result.report.suggestions.length" style="margin: 0; padding-left: 18px">
                  <li v-for="(s, i) in result.report.suggestions" :key="i">{{ s }}</li>
                </ul>
              </el-card>
            </el-card>
          </el-col>
        </el-row>
      </el-tab-pane>

      <!-- ============ 批量检测 ============ -->
      <el-tab-pane label="批量检测" name="batch">
        <el-card shadow="never">
          <el-upload drag :auto-upload="false" multiple accept="image/*" :on-change="onPickMany"
                     :on-remove="onRemoveMany" :file-list="fileList">
            <el-icon class="el-icon--upload"><upload-filled /></el-icon>
            <div class="el-upload__text">批量选择图片（自动异步处理，不调用 VLM 以节省额度）</div>
          </el-upload>
          <div style="margin: 12px 0">
            <el-radio-group v-model="batchDetector" style="margin-right: 16px">
              <el-radio value="yolov8n">YOLOv8n</el-radio>
              <el-radio value="yolov11n">YOLO11n</el-radio>
            </el-radio-group>
            <el-button type="primary" :disabled="!files.length || batchRunning" @click="runBatch">
              提交批量任务
            </el-button>
          </div>
          <el-progress v-if="task" :percentage="Math.round(task.progress * 100)" :status="progressStatus" />
          <el-table v-if="task" :data="task.results" size="small" style="margin-top: 12px">
            <el-table-column prop="image_id" label="图片ID" width="140" />
            <el-table-column label="路由" width="130">
              <template #default="{ row }">
                <el-tag :type="ROUTE_TYPE[row.route as Route]">{{ ROUTE_TEXT[row.route as Route] }}</el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="boxes.length" label="缺陷框" width="80" />
            <el-table-column label="异常分数" width="100">
              <template #default="{ row }">{{ row.anomaly ? row.anomaly.score.toFixed(3) : '-' }}</template>
            </el-table-column>
            <el-table-column label="检测耗时(ms)" width="110">
              <template #default="{ row }">{{ row.latency_ms.detection }}</template>
            </el-table-column>
          </el-table>
        </el-card>
      </el-tab-pane>
    </el-tabs>
  </AppLayout>
</template>

<script setup lang="ts">
import { ref, computed } from 'vue'
import { ElMessage } from 'element-plus'
import type { UploadFile } from 'element-plus'
import AppLayout from '../components/AppLayout.vue'
import ResultCanvas from '../components/ResultCanvas.vue'
import { detect, createBatch, getTask } from '../api'
import { ROUTE_TEXT, ROUTE_TYPE, SEVERITY_TEXT } from '../api/types'
import type { DetectionResult, BatchTask, Detector, Route } from '../api/types'

const tab = ref('single')
const file = ref<File | null>(null)
const imageUrl = ref('')
const detector = ref<Detector>('yolov8n')
const enableAnomaly = ref(true)
const enableVlm = ref(true)
const loading = ref(false)
const result = ref<DetectionResult | null>(null)

function onPick(uploadFile: UploadFile) {
  file.value = uploadFile.raw!
  imageUrl.value = URL.createObjectURL(file.value)
  result.value = null
}

async function runDetect() {
  if (!file.value) return
  loading.value = true
  try {
    result.value = await detect({
      file: file.value, detector: detector.value,
      enableAnomaly: enableAnomaly.value, enableVlm: enableVlm.value,
    })
  } catch (e: any) {
    ElMessage.error('检测失败：' + (e?.response?.data?.detail ?? e.message))
  } finally {
    loading.value = false
  }
}

// ---- 批量 ----
const files = ref<File[]>([])
const fileList = ref<UploadFile[]>([])
const batchDetector = ref<Detector>('yolov8n')
const task = ref<BatchTask | null>(null)
const batchRunning = ref(false)
let timer: number | undefined

const progressStatus = computed(() => {
  if (!task.value) return ''
  return task.value.status === 'failed' ? 'exception' : task.value.status === 'succeeded' ? 'success' : ''
})

function onPickMany(_f: UploadFile, list: UploadFile[]) {
  fileList.value = list
  files.value = list.map((x) => x.raw!).filter(Boolean) as File[]
}
function onRemoveMany(_f: UploadFile, list: UploadFile[]) {
  fileList.value = list
  files.value = list.map((x) => x.raw!).filter(Boolean) as File[]
}

async function runBatch() {
  batchRunning.value = true
  try {
    const id = await createBatch(files.value, batchDetector.value)
    task.value = await getTask(id)
    timer = window.setInterval(async () => {
      task.value = await getTask(id)
      if (task.value.status === 'succeeded' || task.value.status === 'failed') {
        clearInterval(timer)
        batchRunning.value = false
      }
    }, 800)
  } catch (e: any) {
    ElMessage.error('批量任务失败：' + (e?.response?.data?.detail ?? e.message))
    batchRunning.value = false
  }
}
</script>