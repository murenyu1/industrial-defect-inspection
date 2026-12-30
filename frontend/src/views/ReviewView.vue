<template>
  <AppLayout>
    <el-row :gutter="16">
      <el-col :span="14">
        <el-card shadow="never">
          <template #header>弱监督伪标注（视觉大模型自动出缺陷框，橙色虚线为候选）</template>
          <el-upload drag :auto-upload="false" :show-file-list="false" accept="image/*" :on-change="onPick">
            <el-icon class="el-icon--upload"><upload-filled /></el-icon>
            <div class="el-upload__text">选择图片生成候选标注</div>
          </el-upload>
          <ResultCanvas v-if="imageUrl" :image-url="imageUrl" :boxes="candidates" style="margin-top: 12px" />
          <el-empty v-else description="上传图片后生成候选框" />
        </el-card>
      </el-col>
      <el-col :span="10">
        <el-card shadow="never">
          <template #header>人工审核（通过样本回灌训练集）</template>
          <el-button type="primary" :loading="loading" :disabled="!file" @click="generate"
                     style="margin-bottom: 12px">
            生成候选框
          </el-button>
          <el-table :data="candidates" size="small" v-if="candidates.length">
            <el-table-column label="标签">
              <template #default="{ row }">
                <el-input v-model="row.label" size="small" />
              </template>
            </el-table-column>
            <el-table-column label="置信度" width="90">
              <template #default="{ row }">{{ (row.confidence * 100).toFixed(0) }}%</template>
            </el-table-column>
          </el-table>
          <div v-if="candidates.length" style="margin-top: 14px">
            <el-button type="success" @click="review('approved')">通过</el-button>
            <el-button type="warning" @click="review('modified')">修改后通过</el-button>
            <el-button type="danger" @click="review('rejected')">驳回</el-button>
          </div>
          <el-alert v-if="doneMsg" :title="doneMsg" type="success" :closable="false" style="margin-top: 14px" />
          <el-alert type="info" :closable="false" style="margin-top: 14px"
                    title="候选框由视觉大模型(qwen3-vl)弱监督生成，可在表格改标签；通过/修改后通过的样本写入 data/processed 回灌 YOLOv5n。批量 CLIP+Grad-CAM+MobileSAM 伪标注见 Kaggle notebook。" />
        </el-card>
      </el-col>
    </el-row>
    <el-card shadow="never" style="margin-top: 16px">
      <template #header>
        回灌记录（通过 / 修改后通过的样本已写入 YOLO 标签，用于 YOLOv5n 弱监督训练）
      </template>
      <el-table :data="history" size="small" v-if="history.length" empty-text="暂无审核记录">
        <el-table-column prop="ts" label="时间" width="170" />
        <el-table-column prop="image_id" label="图片 ID" width="180" />
        <el-table-column label="审核结论" width="120">
          <template #default="{ row }">
            <el-tag :type="decisionTag(row.decision)" size="small">{{ decisionText(row.decision) }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column label="候选框">
          <template #default="{ row }">
            {{ row.boxes.length }} 个框（{{ row.boxes.map((b: BBox) => b.label).join('、') || '无' }}）
          </template>
        </el-table-column>
      </el-table>
      <el-empty v-else description="暂无审核记录，通过一张图后这里会留痕" :image-size="60" />
    </el-card>
  </AppLayout>
</template>

<script setup lang="ts">
import { ref, onMounted } from 'vue'
import type { UploadFile } from 'element-plus'
import { ElMessage } from 'element-plus'
import AppLayout from '../components/AppLayout.vue'
import ResultCanvas from '../components/ResultCanvas.vue'
import { pseudoLabel, submitReview, getReviews } from '../api'
import type { BBox, ReviewDecision, ReviewHistoryItem } from '../api/types'

const file = ref<File | null>(null)
const imageUrl = ref('')
const imageId = ref('')
const candidates = ref<BBox[]>([])
const loading = ref(false)
const doneMsg = ref('')
const history = ref<ReviewHistoryItem[]>([])

const DECISION_TEXT: Record<ReviewDecision, string> = {
  approved: '通过', modified: '修改后通过', rejected: '驳回',
}
const DECISION_TAG: Record<ReviewDecision, 'success' | 'warning' | 'danger'> = {
  approved: 'success', modified: 'warning', rejected: 'danger',
}
const decisionText = (d: ReviewDecision) => DECISION_TEXT[d] ?? d
const decisionTag = (d: ReviewDecision) => DECISION_TAG[d] ?? 'info'

async function loadHistory() {
  try {
    const res = await getReviews(20)
    history.value = res.items
  } catch {
    // 历史加载失败不阻断主流程
  }
}
onMounted(loadHistory)

function onPick(uploadFile: UploadFile) {
  file.value = uploadFile.raw!
  imageUrl.value = URL.createObjectURL(file.value)
  candidates.value = []
  doneMsg.value = ''
}

async function generate() {
  if (!file.value) return
  loading.value = true
  try {
    const res = await pseudoLabel(file.value)
    candidates.value = res.candidates
    imageId.value = res.image_id
  } catch (e: any) {
    ElMessage.error('生成失败：' + (e?.response?.data?.detail ?? e.message))
  } finally {
    loading.value = false
  }
}

async function review(decision: ReviewDecision) {
  await submitReview({
    image_id: imageId.value,
    decision,
    boxes: decision === 'rejected' ? [] : candidates.value,
  })
  doneMsg.value = `已记录审核结果：${decision}；通过样本已写入 data/processed/pseudo_labels 用于 YOLOv5n 弱监督训练。`
  await loadHistory()
}
</script>

