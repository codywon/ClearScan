package com.codywon.clearscan.engine

import android.os.SystemClock
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import com.codywon.clearscan.data.QuadPoint
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

data class LiveQuadState(
    val quad: List<QuadPoint>?,
    val frameWidth: Int,
    val frameHeight: Int,
    val stabilityProgress: Float, // 0f..1f，达到 1f 表示文档已稳定锁定
    val isLocked: Boolean,
    val isSharp: Boolean = true   // 实时文档框内拉普拉斯清晰度门控（失焦时暂缓自动拍）
)

/**
 * 全能扫描王级实时取景 AI 锁边追踪器：
 * 1. 优先用 DocAligner ONNX 直接对彩色预览帧进行毫秒级文档四角锁定（浅桌、阴影、骑缝章边缘照样稳锁！）
 * 2. 若 AI 不可用自动回退 OpenCV 快速轮廓追踪
 * 3. 自适应 EMA 平滑滤波 + 稳定性计时（连续稳住 ~0.75s 自动锁定并可触发自动稳拍）
 * 4. 透传旋转后真实帧宽高，供 CameraScreen 做精确 Center-Crop 映射，浮窗框 100% 贴死纸边！
 */
class RealtimeQuadAnalyzer(
    private val aiModels: OnnxAiModels,
    private val onStateUpdated: (LiveQuadState) -> Unit
) : ImageAnalysis.Analyzer {

    private var lastRunMs = 0L
    private var smoothedQuad: List<QuadPoint>? = null
    private var missCount = 0
    private var stableStartMs = 0L
    private var blurHoldStartMs = 0L
    private var lastAnchorQuad: List<QuadPoint>? = null

    override fun analyze(image: ImageProxy) {
        val now = SystemClock.elapsedRealtime()
        if (now - lastRunMs < 110L) {
            image.close()
            return
        }
        lastRunMs = now

        try {
            val rotation = image.imageInfo.rotationDegrees
            val bgr = yuv420ToSmallBgr(image, rotation, targetLongSide = 320)
            if (bgr == null) {
                image.close()
                return
            }

            val fw = bgr.cols()
            val fh = bgr.rows()
            try {
                // 1. 优先 DocAligner ONNX 实时锁边（复杂背景、浅色桌面、骑缝章边缘均稳定）
                var detected: List<QuadPoint>? = null
                if (aiModels.isDocAlignerReady) {
                    val aiPts = aiModels.detectCorners(bgr)
                    if (aiPts != null && aiPts.size == 4) {
                        val pxPts = aiPts.map { Point((it.x * fw).toDouble(), (it.y * fh).toDouble()) }
                        if (isReasonableQuad(pxPts, fw, fh)) {
                            detected = orderPoints(pxPts).map {
                                QuadPoint((it.x / fw).toFloat().coerceIn(0f, 1f), (it.y / fh).toFloat().coerceIn(0f, 1f))
                            }
                        }
                    }
                }

                // 2. AI 未命中时回退 OpenCV 快速轮廓
                if (detected == null) {
                    detected = detectQuadFastCv(bgr)
                }

                if (detected != null) {
                    missCount = 0
                    val prev = smoothedQuad
                    val nextQuad = if (prev != null && prev.size == 4) {
                        val maxJump = maxCornerShift(prev, detected)
                        // 大幅移动时迅速跟手(0.55)，微抖时强平滑锁死(0.24)
                        val alpha = if (maxJump > 0.08f) 0.58f else 0.24f
                        List(4) { i ->
                            QuadPoint(
                                prev[i].x * (1f - alpha) + detected[i].x * alpha,
                                prev[i].y * (1f - alpha) + detected[i].y * alpha
                            )
                        }
                    } else {
                        detected
                    }
                    smoothedQuad = nextQuad

                    // 实时评估文档框内清晰度（拉普拉斯方差 < 14 判定失焦/手抖，最多等待 1.6s 触发中心对焦防白纸卡死）
                    val lapVar = computeQuadSharpness(bgr, nextQuad)
                    val sharpNow = lapVar >= 14.0
                    if (!sharpNow) {
                        if (blurHoldStartMs == 0L) blurHoldStartMs = now
                    } else {
                        blurHoldStartMs = 0L
                    }
                    val blurTimedOut = blurHoldStartMs > 0L && (now - blurHoldStartMs) > 1600L

                    // 计算锁定稳定性进度（连续 780ms 位移 < 2.4% 且对焦清晰即锁定）
                    val anchor = lastAnchorQuad
                    if (anchor == null || maxCornerShift(anchor, nextQuad) > 0.024f) {
                        lastAnchorQuad = nextQuad
                        stableStartMs = now
                    }
                    val elapsed = (now - stableStartMs).coerceAtLeast(0L)
                    val rawProgress = (elapsed / 780f).coerceIn(0f, 1f)
                    val progress = if (!sharpNow && !blurTimedOut) min(rawProgress, 0.35f) else rawProgress
                    onStateUpdated(
                        LiveQuadState(
                            quad = nextQuad,
                            frameWidth = fw,
                            frameHeight = fh,
                            stabilityProgress = progress,
                            isLocked = progress >= 0.99f,
                            isSharp = sharpNow || blurTimedOut
                        )
                    )
                } else {
                    missCount++
                    if (missCount >= 4) {
                        smoothedQuad = null
                        lastAnchorQuad = null
                        stableStartMs = 0L
                        blurHoldStartMs = 0L
                        onStateUpdated(LiveQuadState(null, fw, fh, 0f, false, true))
                    }
                }
            } finally {
                bgr.release()
            }
        } catch (_: Exception) {
            // 实时预览帧偶发异常静默跳过
        } finally {
            image.close()
        }
    }

    /**
     * 快速提取降采样 BGR 预览帧（避免高分辨率 YUV 全量转换开销，单帧 < 6ms）。
     */
    private fun yuv420ToSmallBgr(image: ImageProxy, rotationDegrees: Int, targetLongSide: Int): Mat? {
        val w = image.width
        val h = image.height
        if (image.planes.size < 3 || w <= 0 || h <= 0) return null

        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]

        val yBuf = yPlane.buffer
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer

        val yRowStride = yPlane.rowStride
        val uvRowStride = uPlane.rowStride
        val uvPixelStride = uPlane.pixelStride

        val step = max(1, max(w, h) / targetLongSide)
        val outW = max(16, w / step)
        val outH = max(16, h / step)
        val bgrBytes = ByteArray(outW * outH * 3)

        val yCap = yBuf.limit()
        val uCap = uBuf.limit()
        val vCap = vBuf.limit()

        var dst = 0
        for (oy in 0 until outH) {
            val sy = oy * step
            val yRowOff = sy * yRowStride
            val uvRowOff = (sy shr 1) * uvRowStride
            for (ox in 0 until outW) {
                val sx = ox * step
                val yIdx = (yRowOff + sx).coerceIn(0, yCap - 1)
                val uvIdx = (uvRowOff + (sx shr 1) * uvPixelStride).coerceIn(0, min(uCap, vCap) - 1)

                val yv = (yBuf.get(yIdx).toInt() and 0xFF)
                val uv = (uBuf.get(uvIdx).toInt() and 0xFF) - 128
                val vv = (vBuf.get(uvIdx).toInt() and 0xFF) - 128

                val r = (yv + ((1436 * vv) shr 10)).coerceIn(0, 255)
                val g = (yv - ((352 * uv + 731 * vv) shr 10)).coerceIn(0, 255)
                val b = (yv + ((1815 * uv) shr 10)).coerceIn(0, 255)

                bgrBytes[dst++] = b.toByte()
                bgrBytes[dst++] = g.toByte()
                bgrBytes[dst++] = r.toByte()
            }
        }

        val rawMat = Mat(outH, outW, CvType.CV_8UC3)
        rawMat.put(0, 0, bgrBytes)
        if (rotationDegrees == 0) return rawMat

        val rotated = Mat()
        try {
            when (rotationDegrees) {
                90 -> Core.rotate(rawMat, rotated, Core.ROTATE_90_CLOCKWISE)
                180 -> Core.rotate(rawMat, rotated, Core.ROTATE_180)
                270 -> Core.rotate(rawMat, rotated, Core.ROTATE_90_COUNTERCLOCKWISE)
                else -> rawMat.copyTo(rotated)
            }
            return rotated
        } finally {
            rawMat.release()
        }
    }

    private fun detectQuadFastCv(bgr: Mat): List<QuadPoint>? {
        val sw = bgr.cols()
        val sh = bgr.rows()
        val gray = Mat()
        val blur = Mat()
        val edges = Mat()
        val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(5.0, 5.0))
        val hierarchy = Mat()
        val contours = ArrayList<MatOfPoint>()
        try {
            Imgproc.cvtColor(bgr, gray, Imgproc.COLOR_BGR2GRAY)
            Imgproc.GaussianBlur(gray, blur, Size(5.0, 5.0), 0.0)
            val meanVal = Core.mean(blur).`val`[0]
            val lo = max(18.0, 0.55 * meanVal)
            val hi = min(230.0, max(lo + 35.0, 1.35 * meanVal))
            Imgproc.Canny(blur, edges, lo, hi)
            Imgproc.dilate(edges, edges, kernel)
            Imgproc.findContours(edges, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)
            contours.sortByDescending { Imgproc.contourArea(it) }

            val totalArea = (sw * sh).toDouble()
            for (cnt in contours.take(6)) {
                val area = Imgproc.contourArea(cnt)
                if (area < totalArea * 0.12 || area > totalArea * 0.96) continue
                val hullIdx = MatOfInt()
                val ptsArr = cnt.toArray()
                Imgproc.convexHull(cnt, hullIdx)
                val hullPts = hullIdx.toArray().map { ptsArr[it] }.toTypedArray()
                hullIdx.release()
                val hull2f = MatOfPoint2f(*hullPts)
                val peri = Imgproc.arcLength(hull2f, true)
                val approx = MatOfPoint2f()
                Imgproc.approxPolyDP(hull2f, approx, 0.03 * peri, true)
                val arr = approx.toArray()
                hull2f.release()
                approx.release()
                if (arr.size == 4 && isReasonableQuad(arr.toList(), sw, sh)) {
                    return orderPoints(arr.toList()).map {
                        QuadPoint((it.x / sw).toFloat().coerceIn(0f, 1f), (it.y / sh).toFloat().coerceIn(0f, 1f))
                    }
                }
            }
            return null
        } finally {
            gray.release()
            blur.release()
            edges.release()
            kernel.release()
            hierarchy.release()
            contours.forEach { it.release() }
        }
    }

    private fun maxCornerShift(a: List<QuadPoint>, b: List<QuadPoint>): Float {
        var m = 0f
        for (i in 0 until 4) {
            val d = hypot((a[i].x - b[i].x).toDouble(), (a[i].y - b[i].y).toDouble()).toFloat()
            if (d > m) m = d
        }
        return m
    }

    /**
     * 毫秒级实时评估文档四角包围盒内的拉普拉斯方差（< 0.4ms），拦截明显失焦或手抖帧。
     */
    private fun computeQuadSharpness(bgr: Mat, quad: List<QuadPoint>): Double {
        val w = bgr.cols()
        val h = bgr.rows()
        if (w < 32 || h < 32 || quad.size != 4) return 100.0
        val minX = (quad.minOf { it.x } * w).toInt().coerceIn(0, w - 16)
        val maxX = (quad.maxOf { it.x } * w).toInt().coerceIn(minX + 16, w)
        val minY = (quad.minOf { it.y } * h).toInt().coerceIn(0, h - 16)
        val maxY = (quad.maxOf { it.y } * h).toInt().coerceIn(minY + 16, h)
        val roi = bgr.submat(minY, maxY, minX, maxX)
        val gray = Mat()
        val lap = Mat()
        val mean = MatOfDouble()
        val std = MatOfDouble()
        return try {
            Imgproc.cvtColor(roi, gray, Imgproc.COLOR_BGR2GRAY)
            fun regionLapVar(subGray: Mat): Double {
                val lapSub = Mat()
                val mSub = MatOfDouble()
                val sSub = MatOfDouble()
                return try {
                    Imgproc.Laplacian(subGray, lapSub, CvType.CV_64F)
                    Core.meanStdDev(lapSub, mSub, sSub)
                    val sd = sSub.toArray().firstOrNull() ?: 10.0
                    sd * sd
                } finally {
                    lapSub.release()
                    mSub.release()
                    sSub.release()
                }
            }
            if (gray.rows() >= 32) {
                val gh = gray.rows()
                val gw = gray.cols()
                val topEnd = max(16, (gh * 0.45).toInt()).coerceAtMost(gh)
                val midStart = (gh * 0.25).toInt().coerceIn(0, max(0, gh - 16))
                val midEnd = max(midStart + 16, (gh * 0.75).toInt()).coerceAtMost(gh)
                val topSub = gray.submat(0, topEnd, 0, gw)
                val midSub = gray.submat(midStart, midEnd, 0, gw)
                val varTop: Double
                val varMid: Double
                try {
                    varTop = regionLapVar(topSub)
                    varMid = regionLapVar(midSub)
                } finally {
                    topSub.release()
                    midSub.release()
                }
                val minVar = min(varTop, varMid)
                val maxVar = max(varTop, varMid)
                if (varTop > 4.5 && varMid > 4.5 && minVar < 18.0 && maxVar > minVar * 3.8) {
                    return minVar * 0.7
                }
            }
            Imgproc.Laplacian(gray, lap, CvType.CV_64F)
            Core.meanStdDev(lap, mean, std)
            val s = std.toArray().firstOrNull() ?: 10.0
            s * s
        } catch (_: Exception) {
            100.0
        } finally {
            roi.release()
            gray.release()
            lap.release()
            mean.release()
            std.release()
        }
    }

    private fun orderPoints(pts: List<Point>): List<Point> {
        val cx = pts.map { it.x }.average()
        val cy = pts.map { it.y }.average()
        val sorted = pts.sortedBy { atan2(it.y - cy, it.x - cx) }
        var tlIdx = 0
        var minSum = Double.MAX_VALUE
        for (i in sorted.indices) {
            val s = sorted[i].x + sorted[i].y
            if (s < minSum) {
                minSum = s
                tlIdx = i
            }
        }
        val rolled = List(4) { i -> sorted[(tlIdx + i) % 4] }
        val v1x = rolled[1].x - rolled[0].x
        val v1y = rolled[1].y - rolled[0].y
        val v2x = rolled[3].x - rolled[0].x
        val v2y = rolled[3].y - rolled[0].y
        return if (v1x * v2y - v1y * v2x < 0.0) {
            listOf(rolled[0], rolled[3], rolled[2], rolled[1])
        } else {
            rolled
        }
    }

    private fun isReasonableQuad(pts: List<Point>, w: Int, h: Int): Boolean {
        val ordered = orderPoints(pts)
        val mop = MatOfPoint(*ordered.toTypedArray())
        val isConvex = Imgproc.isContourConvex(mop)
        val area = Imgproc.contourArea(mop)
        mop.release()
        if (!isConvex) return false
        val ratio = area / max(1.0, (w * h).toDouble())
        if (ratio < 0.08 || ratio > 0.97) return false
        for (i in 0 until 4) {
            val p0 = ordered[(i + 3) % 4]
            val p1 = ordered[i]
            val p2 = ordered[(i + 1) % 4]
            val v1x = p0.x - p1.x
            val v1y = p0.y - p1.y
            val v2x = p2.x - p1.x
            val v2y = p2.y - p1.y
            val n1 = hypot(v1x, v1y)
            val n2 = hypot(v2x, v2y)
            if (n1 < 16.0 || n2 < 16.0) return false
            val cosA = ((v1x * v2x + v1y * v2y) / (n1 * n2)).coerceIn(-1.0, 1.0)
            val deg = Math.toDegrees(acos(cosA))
            if (deg < 42.0 || deg > 138.0) return false
        }
        return true
    }
}
