<template>
  <AppLayout>
    <el-row :gutter="16">
      <el-col :span="6" v-for="card in cards" :key="card.label">
        <el-card shadow="never" class="stat-card">
          <div class="stat-value" :style="{ color: card.color }">{{ card.value }}</div>
          <div class="stat-label">{{ card.label }}</div>
        </el-card>
      </el-col>
    </el-row>
    <el-card shadow="never" style="margin-top: 16px">
      <template #header>模型就绪状态（/api/health）</template>
      <el-table :data="modelRows" size="small">
        <el-table-column prop="name" label="模型" width="220" />
        <el-table-column prop="owner" label="负责人" width="120" />
        <el-table-column label="状态">
          <template #default="{ row }">
            <el-tag :type="row.ready ? 'success' : 'info'">
              {{ row.ready ? 'ONNX 已就绪' : '未就绪（MOCK 模式）' }}
            </el-tag>
          </template>
        </el-table-column>
      </el-table>
    </el-card>
    <el-card shadow="never" style="margin-top: 16px">
      <template #header>技术路线</template>
      <el-descriptions :column="1" border size="small">
        <el-descriptions-item label="A · 林新耀">YOLOv8n 全监督检测基线（部署）</el-descriptions-item>
        <el-descriptions-item label="B · 李伟健">YOLO11n 全监督检测对比（部署）+ 前端</el-descriptions-item>
        <el-descriptions-item label="C · 廖泽楷">EfficientAD 无监督异常检测（部署）+ YOLOv10n 监督上限基线（实验）</el-descriptions-item>
        <el-descriptions-item label="D · 李腾">CLIP/Grad-CAM/MobileSAM 弱监督伪标注 + YOLOv5n 弱监督训练（实验）+ VLM 报告</el-descriptions-item>
      </el-descriptions>
    </el-card>
  </AppLayout>
</template>

<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import AppLayout from '../components/AppLayout.vue'
import { getHealth } from '../api'
import type { HealthResp } from '../api/types'

const health = ref<HealthResp | null>(null)

const modelRows = computed(() => {
  const m = health.value?.models
  return [
    { name: 'YOLOv8n（NEU-DET）', owner: 'A', ready: !!m?.yolov8n },
    { name: 'YOLO11n（NEU-DET）', owner: 'B', ready: !!m?.yolov11n },
    { name: 'EfficientAD（MVTec）', owner: 'C', ready: !!m?.efficientad },
    { name: 'VLM 报告服务', owner: 'D', ready: !!m?.vlm },
  ]
})

const cards = computed(() => [
  { label: '后端连接', value: health.value ? '正常' : '未连接', color: health.value ? '#67c23a' : '#f56c6c' },
  { label: '检测模型就绪', value: `${(health.value?.models.yolov8n ? 1 : 0) + (health.value?.models.yolov11n ? 1 : 0)}/2`, color: '#409eff' },
  { label: '异常模型', value: health.value?.models.efficientad ? '就绪' : 'MOCK', color: '#e6a23c' },
  { label: 'VLM 服务', value: health.value?.models.vlm ? '可用' : '未配置', color: health.value?.models.vlm ? '#67c23a' : '#909399' },
])

onMounted(async () => {
  try {
    health.value = await getHealth()
  } catch {
    health.value = null
  }
})
</script>

<style scoped>
.stat-card { text-align: center; }
.stat-value { font-size: 30px; font-weight: 700; }
.stat-label { color: #909399; margin-top: 6px; }
</style>