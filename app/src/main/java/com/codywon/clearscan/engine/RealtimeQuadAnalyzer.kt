package com.codywon.clearscan.engine

import android.os.SystemClock
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import com.codywon.clearscan.data.QuadPoint
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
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

/**
 * CameraX 实时取景文档四边追踪器：
 * - 仅取 Y 亮度平面，极速 10~12fps 运行，零卡顿不掉帧
 * - 内置 EMA 指数平滑滤波 + 丢帧宽容，青绿追踪框丝滑跟手不抖动
 */
class RealtimeQuadAnalyzer(
    private val onQuadUpdated: (List<QuadPoint>?) -> Unit
) : ImageAnalysis.Analyzer {

    private var lastRunMs = 0L
    private var smoothedQuad: List<QuadPoint>? = null
    private var missCount = 0

    override fun analyze(image: ImageProxy) {
        val now = SystemClock.elapsedRealtime()
        if (now - lastRunMs < 95L) {
            image.close()
            return
        }
        lastRunMs = now

        try {
            val yPlane = image.planes[0]
            val yBuffer = yPlane.buffer
            val rowStride = yPlane.rowStride
            val width = image.width
            val height = image.height
            val rotation = image.imageInfo.rotationDegrees

            val yMat = Mat(height, width, CvType.CV_8UC1)
            val rotated = Mat()
            val small = Mat()
            val blur = Mat()
            val edges = Mat()
            val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(5.0, 5.0))
            val hierarchy = Mat()
            val contours = ArrayList<MatOfPoint>()

            try {
                if (rowStride == width) {
                    val data = ByteArray(width * height)
                    yBuffer.get(data)
                    yMat.put(0, 0, data)
                } else {
                    val rowBuf = ByteArray(rowStride)
                    val packed = ByteArray(width * height)
                    for (r in 0 until height) {
                        yBuffer.position(r * rowStride)
                        val toRead = min(rowStride, yBuffer.remaining())
                        yBuffer.get(rowBuf, 0, toRead)
                        System.arraycopy(rowBuf, 0, packed, r * width, width)
                    }
                    yMat.put(0, 0, packed)
                }

                when (rotation) {
                    90 -> Core.rotate(yMat, rotated, Core.ROTATE_90_CLOCKWISE)
                    180 -> Core.rotate(yMat, rotated, Core.ROTATE_180)
                    270 -> Core.rotate(yMat, rotated, Core.ROTATE_90_COUNTERCLOCKWISE)
                    else -> yMat.copyTo(rotated)
                }

                val rw = rotated.cols()
                val rh = rotated.rows()
                val scale = min(1.0, 320.0 / max(rw, rh).toDouble())
                val sw = max(32, (rw * scale).toInt())
                val sh = max(32, (rh * scale).toInt())

                Imgproc.resize(rotated, small, Size(sw.toDouble(), sh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
                Imgproc.GaussianBlur(small, blur, Size(5.0, 5.0), 0.0)
                val meanVal = Core.mean(blur).`val`[0]
                val lo = max(18.0, 0.55 * meanVal)
                val hi = min(230.0, max(lo + 35.0, 1.35 * meanVal))
                Imgproc.Canny(blur, edges, lo, hi)
                Imgproc.dilate(edges, edges, kernel)
                Imgproc.findContours(edges, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)
                contours.sortByDescending { Imgproc.contourArea(it) }

                var best: List<QuadPoint>? = null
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
                    if (arr.size == 4 && isReasonableQuad(arr.toList())) {
                        val ordered = orderPoints(arr.toList())
                        best = ordered.map {
                            QuadPoint((it.x / sw).toFloat().coerceIn(0f, 1f), (it.y / sh).toFloat().coerceIn(0f, 1f))
                        }
                        break
                    }
                }

                if (best != null) {
                    missCount = 0
                    val prev = smoothedQuad
                    smoothedQuad = if (prev != null && prev.size == 4) {
                        val alpha = 0.38f
                        List(4) { i ->
                            QuadPoint(
                                prev[i].x * (1f - alpha) + best[i].x * alpha,
                                prev[i].y * (1f - alpha) + best[i].y * alpha
                            )
                        }
                    } else {
                        best
                    }
                    onQuadUpdated(smoothedQuad)
                } else {
                    missCount++
                    if (missCount >= 4) {
                        smoothedQuad = null
                        onQuadUpdated(null)
                    }
                }
            } finally {
                yMat.release()
                rotated.release()
                small.release()
                blur.release()
                edges.release()
                kernel.release()
                hierarchy.release()
                contours.forEach { it.release() }
            }
        } catch (_: Exception) {
            // 实时预览帧偶发异常静默跳过
        } finally {
            image.close()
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

    private fun isReasonableQuad(pts: List<Point>): Boolean {
        val ordered = orderPoints(pts)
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
            if (deg < 45.0 || deg > 135.0) return false
        }
        return true
    }
}
