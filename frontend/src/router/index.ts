import { createRouter, createWebHistory } from 'vue-router'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', redirect: '/detect' },
    { path: '/detect', name: 'detect', component: () => import('../views/DetectView.vue'), meta: { title: '检测工作台' } },
    { path: '/anomaly', name: 'anomaly', component: () => import('../views/AnomalyView.vue'), meta: { title: '异常分析' } },
    { path: '/review', name: 'review', component: () => import('../views/ReviewView.vue'), meta: { title: '伪标注审核' } },
    { path: '/reports', name: 'reports', component: () => import('../views/ReportsView.vue'), meta: { title: '报告与历史' } },
    { path: '/dashboard', name: 'dashboard', component: () => import('../views/DashboardView.vue'), meta: { title: '统计看板' } },
  ],
})

export default router