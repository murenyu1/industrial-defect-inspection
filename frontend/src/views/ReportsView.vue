<template>
  <AppLayout>
    <el-card shadow="never">
      <template #header>
        检测报告历史（当前为后端内存存储，阶段 5 切换 SQLite）
        <el-button size="small" style="float: right" @click="load">刷新</el-button>
      </template>
      <el-table :data="reports" v-loading="loading" size="small">
        <el-table-column prop="id" label="报告ID" width="160">
          <template #default="{ row }">{{ row.id.slice(0, 8) }}</template>
        </el-table-column>
        <el-table-column label="严重度" width="100">
          <template #default="{ row }">
            <el-tag size="small" :type="severityType(row.severity)">
              {{ SEVERITY_TEXT[row.severity as Severity] }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column label="VLM 状态" width="110">
          <template #default="{ row }">
            <el-tag size="small" :type="row.vlm_status === 'ok' ? 'success' : 'info'">
              {{ row.vlm_status }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="summary" label="报告内容" show-overflow-tooltip />
        <el-table-column label="时间" width="180">
          <template #default="{ row }">{{ new Date(row.created_at).toLocaleString() }}</template>
        </el-table-column>
        <el-table-column label="操作" width="100">
          <template #default="{ row }">
            <el-button size="small" @click="exportPdf(row.id)">导出 PDF</el-button>
          </template>
        </el-table-column>
      </el-table>
      <el-pagination style="margin-top: 12px" layout="prev, pager, next" :total="total"
                     :page-size="pageSize" :current-page="page" @current-change="onPage" />
      <el-empty v-if="!loading && !reports.length" description="暂无报告（单图检测且开启 VLM 后生成）" />
    </el-card>
  </AppLayout>
</template>

<script setup lang="ts">
import { onMounted, ref } from 'vue'
import AppLayout from '../components/AppLayout.vue'
import { listReports, reportExportUrl } from '../api'
import { SEVERITY_TEXT } from '../api/types'
import type { Report, Severity } from '../api/types'

const reports = ref<Report[]>([])
const total = ref(0)
const page = ref(1)
const pageSize = 20
const loading = ref(false)

function severityType(s: Severity) {
  return { none: 'success', minor: 'info', moderate: 'warning', severe: 'danger' }[s] as 'success' | 'info' | 'warning' | 'danger'
}

async function load() {
  loading.value = true
  try {
    const data = await listReports(page.value)
    reports.value = data.items
    total.value = data.total
  } finally {
    loading.value = false
  }
}

function onPage(p: number) {
  page.value = p
  load()
}

function exportPdf(id: string) {
  window.open(reportExportUrl(id), '_blank')
}

onMounted(load)
</script>