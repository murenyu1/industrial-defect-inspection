<template>
  <el-container style="height: 100vh">
    <el-aside width="220px" class="aside">
      <div class="logo">缺陷检测系统</div>
      <el-menu :default-active="active" router class="menu" background-color="#001529" text-color="#b7c0cd"
               active-text-color="#ffffff">
        <el-menu-item index="/detect"><el-icon><Aim /></el-icon><span>检测工作台</span></el-menu-item>
        <el-menu-item index="/anomaly"><el-icon><Warning /></el-icon><span>异常分析</span></el-menu-item>
        <el-menu-item index="/review"><el-icon><EditPen /></el-icon><span>伪标注审核</span></el-menu-item>
        <el-menu-item index="/reports"><el-icon><Document /></el-icon><span>报告与历史</span></el-menu-item>
        <el-menu-item index="/dashboard"><el-icon><DataAnalysis /></el-icon><span>统计看板</span></el-menu-item>
      </el-menu>
    </el-aside>
    <el-container>
      <el-header class="header">
        <span class="title">{{ route.meta.title }}</span>
        <el-tag :type="health?.status === 'ok' ? 'success' : 'danger'" effect="dark" size="small">
          后端 {{ health ? '已连接' : '未连接' }}
        </el-tag>
      </el-header>
      <el-main>
        <slot />
      </el-main>
    </el-container>
  </el-container>
</template>

<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { useRoute } from 'vue-router'
import { getHealth } from '../api'
import type { HealthResp } from '../api/types'

const route = useRoute()
const active = route.path
const health = ref<HealthResp | null>(null)

onMounted(async () => {
  try {
    health.value = await getHealth()
  } catch {
    health.value = null
  }
})
</script>

<style scoped>
.aside { background: #001529; }
.logo {
  height: 60px; line-height: 60px; text-align: center;
  color: #fff; font-size: 17px; font-weight: 700; letter-spacing: 1px;
}
.menu { border-right: none; }
.header {
  background: #fff; display: flex; align-items: center; justify-content: space-between;
  border-bottom: 1px solid #e4e7ed;
}
.title { font-size: 18px; font-weight: 600; }

@media (max-width: 768px) {
  .aside { width: 64px !important; }
  .logo { font-size: 0; }
  .logo::before { content: '质检'; font-size: 14px; letter-spacing: 0; }
  :deep(.menu .el-menu-item) { justify-content: center; padding: 0 !important; }
  :deep(.menu .el-menu-item span) { display: none; }
  :deep(.menu .el-menu-item .el-icon) { margin-right: 0; }
  :deep(.el-main) { padding: 12px; }
  .header { padding: 0 12px; }
}
</style>
