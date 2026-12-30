# frontend/ — Vue3 前端

技术栈：Vue3 + TypeScript + Vite + Element Plus + ECharts。

## 页面（Owner：B，D/C/A 各认领本模块联调）

1. 检测工作台：单图/批量上传、Canvas 叠加检测框与热力图、VLM 报告展示
2. 异常分析：EfficientAD 热力图、异常分数曲线、未知缺陷提示
3. 伪标注审核：候选框/掩码确认、修改、驳回
4. 报告与历史：报告列表、详情、PDF 导出
5. 统计看板：类别分布、置信度分布、检测量趋势

## 纪律

- API 调用统一封装在 `src/api/`，以 `docs/api-contract.yaml` 为唯一事实源；契约未定先 mock。
- `node_modules/`、`dist/` 不进 Git。