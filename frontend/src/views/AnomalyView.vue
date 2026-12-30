<template>
  <AppLayout>
    <el-row :gutter="16">
      <el-col :xs="24" :md="9">
        <el-card shadow="never">
          <template #header>无监督异常分析（EfficientAD，仅正常样本训练）</template>
          <el-upload drag :auto-upload="false" :show-file-list="false" accept="image/*" :on-change="onPick">
            <el-icon class="el-icon--upload"><upload-filled /></el-icon>
            <div class="el-upload__text">选择待测图片</div>
          </el-upload>
          <div style="margin-top: 12px">
            <el-button type="primary" :loading="loading" :disabled="!file" @click="run">分析</el-button>
          </div>
          <el-alert type="success" :closable="false" style="margin-top: 12px"
                    title="当前可用模型：MVTec Bottle EfficientAD" />
        </el-card>
      </el-col>
      <el-col :xs="24" :md="15">
        <el-card shadow="never">
          <template #header>
            原图与异常热力图
            <el-tag v-if="result" :type="result.is_anomaly ? 'danger' : 'success'" style="margin-left: 10px">
              {{ result.is_anomaly ? '检出异常' : '正常' }}
            </el-tag>
          </template>
          <div v-if="imageUrl" class="comparison-grid">
            <section class="comparison-pane">
              <div class="pane-title">原始图</div>
              <ResultCanvas :image-url="imageUrl" :boxes="[]" />
            </section>
            <section class="comparison-pane">
              <div class="pane-title">
                <span>异常热力图</span>
                <span class="heat-legend"><i />异常响应 弱 → 强</span>
              </div>
              <ResultCanvas v-if="result" :image-url="imageUrl"
                            :heatmap-url="result.heatmap_url" :boxes="[]" />
              <el-empty v-else class="heat-placeholder" description="等待分析" :image-size="72" />
            </section>
          </div>
          <el-empty v-else description="上传图片后分析" />
          <el-descriptions v-if="result" :column="2" border size="small" style="margin-top: 14px">
            <el-descriptions-item label="图像级异常分数">
              {{ result.score.toFixed(4) }}
            </el-descriptions-item>
            <el-descriptions-item label="判定阈值">0.50（可在后端配置调整）</el-descriptions-item>
          </el-descriptions>
        </el-card>
      </el-col>
    </el-row>
  </AppLayout>
</template>

<script setup lang="ts">
import { ref } from 'vue'
import type { UploadFile } from 'element-plus'
import { ElMessage } from 'element-plus'
import AppLayout from '../components/AppLayout.vue'
import ResultCanvas from '../components/ResultCanvas.vue'
import { analyzeAnomaly } from '../api'
import type { AnomalyResult } from '../api/types'

const file = ref<File | null>(null)
const imageUrl = ref('')
const loading = ref(false)
const result = ref<AnomalyResult | null>(null)

function onPick(uploadFile: UploadFile) {
  file.value = uploadFile.raw!
  imageUrl.value = URL.createObjectURL(file.value)
  result.value = null
}

async function run() {
  if (!file.value) return
  loading.value = true
  try {
    result.value = await analyzeAnomaly(file.value, 'bottle')
  } catch (e: any) {
    ElMessage.error('分析失败：' + (e?.response?.data?.detail ?? e.message))
  } finally {
    loading.value = false
  }
}
</script>

<style scoped>
.comparison-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  gap: 14px;
}

.comparison-pane {
  min-width: 0;
}

.pane-title {
  display: flex;
  align-items: center;
  justify-content: space-between;
  min-height: 32px;
  color: #303133;
  font-size: 14px;
  font-weight: 600;
}

.heat-legend {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  color: #606266;
  font-size: 12px;
  font-weight: 400;
}

.heat-legend i {
  width: 64px;
  height: 12px;
  border-radius: 2px;
  background: linear-gradient(90deg,
    #faf082, #fac846 35%, #f68c28 60%, #e4321c 80%, #a00812);
}

.heat-placeholder {
  min-height: 220px;
  border: 1px solid #ebeef5;
  background: #fafafa;
}

@media (max-width: 900px) {
  .comparison-grid {
    grid-template-columns: 1fr;
  }

  :deep(.el-row) {
    margin-right: 0 !important;
    margin-left: 0 !important;
  }

  :deep(.el-col) {
    min-width: 0;
    padding-right: 0 !important;
    padding-left: 0 !important;
  }

  :deep(.el-card__header) {
    overflow-wrap: anywhere;
  }

  :deep(.el-upload),
  :deep(.el-upload-dragger) {
    width: 100%;
  }
}
</style>
