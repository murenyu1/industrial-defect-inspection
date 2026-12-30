<template>
  <div class="canvas-wrap" ref="wrap">
    <canvas ref="canvas" />
  </div>
</template>

<script setup lang="ts">
import { onMounted, ref, watch } from 'vue'
import type { BBox } from '../api/types'

const props = defineProps<{
  imageUrl: string          // 底图（objectURL 或 /uploads 路径）
  boxes?: BBox[]            // 检测框/候选框（原图坐标）
  heatmapUrl?: string | null
}>()

const wrap = ref<HTMLDivElement>()
const canvas = ref<HTMLCanvasElement>()

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.crossOrigin = 'anonymous'
    img.onload = () => resolve(img)
    img.onerror = reject
    img.src = src
  })
}

async function draw() {
  const cv = canvas.value
  const wrapEl = wrap.value
  if (!cv || !wrapEl || !props.imageUrl) return
  const base = await loadImage(props.imageUrl)
  const maxW = wrapEl.clientWidth || 640
  const scale = Math.min(1, maxW / base.width)
  const w = Math.round(base.width * scale)
  const h = Math.round(base.height * scale)
  cv.width = w
  cv.height = h
  const ctx = cv.getContext('2d')!
  ctx.clearRect(0, 0, w, h)
  ctx.drawImage(base, 0, 0, w, h)

  if (props.heatmapUrl) {
    try {
      const heat = await loadImage(props.heatmapUrl)
      // 后端返回的已经是原图与热力图的叠加结果，直接显示可避免二次透明化。
      ctx.drawImage(heat, 0, 0, w, h)
    } catch { /* 热力图加载失败不遮挡底图 */ }
  }

  for (const b of props.boxes ?? []) {
    const x = b.x1 * scale, y = b.y1 * scale
    const bw = (b.x2 - b.x1) * scale, bh = (b.y2 - b.y1) * scale
    const pseudo = b.source === 'pseudo'
    ctx.lineWidth = 2.5
    ctx.strokeStyle = pseudo ? '#e6a23c' : '#f56c6c'
    ctx.setLineDash(pseudo ? [8, 5] : [])
    ctx.strokeRect(x, y, bw, bh)
    ctx.setLineDash([])
    const text = `${b.label} ${(b.confidence * 100).toFixed(0)}%`
    ctx.font = '13px sans-serif'
    const tw = ctx.measureText(text).width + 10
    ctx.fillStyle = pseudo ? '#e6a23c' : '#f56c6c'
    ctx.fillRect(x, Math.max(0, y - 20), tw, 20)
    ctx.fillStyle = '#fff'
    ctx.fillText(text, x + 5, Math.max(14, y - 6))
  }
}

onMounted(draw)
watch(() => [props.imageUrl, props.boxes, props.heatmapUrl], draw, { deep: true })
</script>

<style scoped>
.canvas-wrap { width: 100%; overflow: auto; background: #fafafa; border: 1px solid #ebeef5; border-radius: 6px; }
canvas { display: block; margin: 0 auto; }
</style>
