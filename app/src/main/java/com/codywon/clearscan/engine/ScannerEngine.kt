package com.codywon.clearscan.engine

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import android.os.SystemClock
import androidx.exifinterface.media.ExifInterface
import com.codywon.clearscan.data.AspectMode
import com.codywon.clearscan.data.EnhanceOptions
import com.codywon.clearscan.data.QuadPoint
import com.codywon.clearscan.data.ScanFilterMode
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.io.File
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

data class QuadDetectionResult(
    val quad: List<QuadPoint>,
    val source: String,
    val confidence: Float
)

data class ScanPipelineResult(
    val warped: Bitmap,
    val processed: Bitmap,
    val processMs: Int,
    val dewarpEngine: String
)

/**
 * ClearScan 核心文档光学与几何扫描引擎（100% 离线 OpenCV + ONNX 混合管线）：
 * - 智能混合切边（DocAligner ONNX + 多通道 Lab/HSV OpenCV 轮廓评分）
 * - Zhang-He 透视比例估计与高精度拉直
 * - UVDoc ONNX 书页曲面展平 + 几何行展平兜底
 * - 大尺度光照场除法归一化（彻底剥离阴影、折痕与纸张泛黄）
 * - 印章/彩色批注保护掩码 + 改进型抗锯齿软 Sauvola + 多尺度文字边缘锐化
 */
class ScannerEngine(private val aiModels: OnnxAiModels) {

    fun decodeOrientedBitmapFromFile(file: File, maxLongSide: Int = 3000): Bitmap? {
        if (!file.exists()) return null
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.absolutePath, bounds)
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null

        val sample = computeInSampleSize(bounds.outWidth, bounds.outHeight, maxLongSide)
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val raw = BitmapFactory.decodeFile(file.absolutePath, opts) ?: return null
        val orientation = try {
            ExifInterface(file.absolutePath).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL
            )
        } catch (_: Exception) {
            ExifInterface.ORIENTATION_NORMAL
        }
        return applyExifAndScale(raw, orientation, maxLongSide)
    }

    fun decodeOrientedBitmapFromUri(context: Context, uri: Uri, maxLongSide: Int = 3000): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        context.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, bounds)
        }
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null

        val sample = computeInSampleSize(bounds.outWidth, bounds.outHeight, maxLongSide)
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val raw = context.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, opts)
        } ?: return null

        val orientation = try {
            context.contentResolver.openInputStream(uri)?.use {
                ExifInterface(it).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION,
                    ExifInterface.ORIENTATION_NORMAL
                )
            } ?: ExifInterface.ORIENTATION_NORMAL
        } catch (_: Exception) {
            ExifInterface.ORIENTATION_NORMAL
        }
        return applyExifAndScale(raw, orientation, maxLongSide)
    }

    private fun computeInSampleSize(w: Int, h: Int, maxLongSide: Int): Int {
        var sample = 1
        var longSide = max(w, h)
        while (longSide / 2 >= maxLongSide) {
            sample *= 2
            longSide /= 2
        }
        return sample
    }

    private fun applyExifAndScale(raw: Bitmap, orientation: Int, maxLongSide: Int): Bitmap {
        val m = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> m.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> m.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> m.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> m.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> m.postScale(1f, -1f)
        }
        val longSide = max(raw.width, raw.height)
        if (longSide > maxLongSide) {
            val s = maxLongSide.toFloat() / longSide.toFloat()
            m.postScale(s, s)
        }
        if (m.isIdentity) return raw
        val out = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, m, true)
        if (out !== raw) raw.recycle()
        return out
    }

    fun makeThumbnail(src: Bitmap, maxSide: Int = 480): Bitmap {
        val longSide = max(src.width, src.height)
        if (longSide <= maxSide) return src
        val ratio = maxSide.toFloat() / longSide.toFloat()
        return Bitmap.createScaledBitmap(
            src,
            max(1, (src.width * ratio).roundToInt()),
            max(1, (src.height * ratio).roundToInt()),
            true
        )
    }

    fun bitmapToBgrMat(bitmap: Bitmap): Mat {
        val rgba = Mat()
        val bgr = Mat()
        try {
            Utils.bitmapToMat(bitmap, rgba)
            Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR)
            return bgr
        } finally {
            rgba.release()
        }
    }

    fun bgrMatToBitmap(bgr: Mat): Bitmap {
        val rgba = Mat()
        try {
            Imgproc.cvtColor(bgr, rgba, Imgproc.COLOR_BGR2RGBA)
            val bmp = Bitmap.createBitmap(rgba.cols(), rgba.rows(), Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(rgba, bmp)
            return bmp
        } finally {
            rgba.release()
        }
    }

    fun detectDocumentQuad(bitmap: Bitmap, useAi: Boolean = true): QuadDetectionResult {
        val bgr = bitmapToBgrMat(bitmap)
        return try {
            detectDocumentQuadMat(bgr, useAi)
        } finally {
            bgr.release()
        }
    }

    fun detectDocumentQuadMat(bgr: Mat, useAi: Boolean = true): QuadDetectionResult {
        val w = bgr.cols()
        val h = bgr.rows()

        if (useAi) {
            val aiPts = aiModels.detectCorners(bgr)
            if (aiPts != null && aiPts.size == 4) {
                val pxPts = aiPts.map { Point((it.x * w).toDouble(), (it.y * h).toDouble()) }
                val (valid, score) = validateConvexQuad(pxPts, w, h)
                if (valid) {
                    val ordered = orderQuadPoints(pxPts).map {
                        QuadPoint((it.x / w).toFloat().coerceIn(0f, 1f), (it.y / h).toFloat().coerceIn(0f, 1f))
                    }
                    return QuadDetectionResult(ordered, "docaligner", max(0.75f, score))
                }
            }
        }

        val (cvPts, cvScore) = detectQuadOpenCv(bgr)
        if (cvPts != null && cvScore > 0.25f) {
            val ordered = orderQuadPoints(cvPts).map {
                QuadPoint((it.x / w).toFloat().coerceIn(0f, 1f), (it.y / h).toFloat().coerceIn(0f, 1f))
            }
            return QuadDetectionResult(ordered, "opencv", cvScore)
        }

        val fallback = listOf(
            QuadPoint(0.03f, 0.03f),
            QuadPoint(0.97f, 0.03f),
            QuadPoint(0.97f, 0.97f),
            QuadPoint(0.03f, 0.97f)
        )
        return QuadDetectionResult(fallback, "fallback", 0.1f)
    }

    fun detectQuadOpenCv(bgr: Mat, maxDim: Int = 720): Pair<List<Point>?, Float> {
        val w = bgr.cols()
        val h = bgr.rows()
        val scale = min(1.0, maxDim.toDouble() / max(w, h).toDouble())
        val small = Mat()
        val cleaned = Mat()
        val lab = Mat()
        val hsv = Mat()
        val labChannels = ArrayList<Mat>(3)
        val hsvChannels = ArrayList<Mat>(3)
        val kernelBig = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(9.0, 9.0))
        val kernelMid = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(5.0, 5.0))
        val edgeMaps = ArrayList<Mat>(4)

        try {
            if (scale < 1.0) {
                Imgproc.resize(bgr, small, Size((w * scale).roundToInt().toDouble(), (h * scale).roundToInt().toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            } else {
                bgr.copyTo(small)
            }
            val sw = small.cols()
            val sh = small.rows()

            Imgproc.morphologyEx(small, cleaned, Imgproc.MORPH_CLOSE, kernelBig, Point(-1.0, -1.0), 2)
            Imgproc.cvtColor(cleaned, lab, Imgproc.COLOR_BGR2Lab)
            Core.split(lab, labChannels)
            Imgproc.cvtColor(cleaned, hsv, Imgproc.COLOR_BGR2HSV)
            Core.split(hsv, hsvChannels)

            val lCh = labChannels[0]
            val sCh = hsvChannels[1]
            val clahe = Imgproc.createCLAHE(2.5, Size(8.0, 8.0))
            val lEq = Mat()
            clahe.apply(lCh, lEq)

            try {
                for (ch in listOf(lCh, lEq, sCh)) {
                    val blur = Mat()
                    val edge = Mat()
                    try {
                        Imgproc.GaussianBlur(ch, blur, Size(5.0, 5.0), 0.0)
                        val meanVal = Core.mean(blur).`val`[0]
                        val lo = max(12.0, 0.55 * meanVal)
                        val hi = min(240.0, max(lo + 32.0, 1.35 * meanVal))
                        Imgproc.Canny(blur, edge, lo, hi)
                        Imgproc.dilate(edge, edge, kernelMid)
                        edgeMaps.add(edge.clone())
                    } finally {
                        blur.release()
                        edge.release()
                    }
                }

                // Otsu 亮纸前景候选
                val lBlur = Mat()
                val otsu = Mat()
                val otsuEdge = Mat()
                try {
                    Imgproc.GaussianBlur(lCh, lBlur, Size(7.0, 7.0), 0.0)
                    Imgproc.threshold(lBlur, otsu, 0.0, 255.0, Imgproc.THRESH_BINARY + Imgproc.THRESH_OTSU)
                    Imgproc.morphologyEx(otsu, otsu, Imgproc.MORPH_CLOSE, kernelBig, Point(-1.0, -1.0), 2)
                    Imgproc.morphologyEx(otsu, otsu, Imgproc.MORPH_OPEN, kernelMid)
                    Imgproc.Canny(otsu, otsuEdge, 50.0, 150.0)
                    edgeMaps.add(otsuEdge.clone())
                } finally {
                    lBlur.release()
                    otsu.release()
                    otsuEdge.release()
                }
            } finally {
                lEq.release()
            }

            var bestQuad: List<Point>? = null
            var bestScore = 0f
            val imgArea = (sw * sh).toDouble()

            for (emap in edgeMaps) {
                val contours = ArrayList<MatOfPoint>()
                val hierarchy = Mat()
                try {
                    Imgproc.findContours(emap, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)
                    contours.sortByDescending { Imgproc.contourArea(it) }
                    val top = contours.take(8)
                    for (cnt in top) {
                        val area = Imgproc.contourArea(cnt)
                        if (area < 0.06 * imgArea) continue
                        val hullIdx = MatOfInt()
                        val cntPts = cnt.toArray()
                        Imgproc.convexHull(cnt, hullIdx)
                        val hullPts = hullIdx.toArray().map { cntPts[it] }.toTypedArray()
                        hullIdx.release()
                        val hull2f = MatOfPoint2f(*hullPts)
                        val peri = Imgproc.arcLength(hull2f, true)
                        try {
                            for (eps in doubleArrayOf(0.015, 0.025, 0.04, 0.06)) {
                                val approx = MatOfPoint2f()
                                Imgproc.approxPolyDP(hull2f, approx, eps * peri, true)
                                val arr = approx.toArray()
                                approx.release()
                                if (arr.size == 4) {
                                    val cand = arr.toList()
                                    val (ok, sc) = validateConvexQuad(cand, sw, sh)
                                    if (ok && sc > bestScore) {
                                        bestScore = sc
                                        bestQuad = cand
                                    }
                                    break
                                }
                            }
                        } finally {
                            hull2f.release()
                        }
                    }
                } finally {
                    contours.forEach { it.release() }
                    hierarchy.release()
                }
            }

            if (bestQuad == null) return null to 0f
            val fullPts = if (scale < 1.0) {
                bestQuad.map { Point(it.x / scale, it.y / scale) }
            } else {
                bestQuad
            }
            return orderQuadPoints(fullPts) to bestScore
        } finally {
            small.release()
            cleaned.release()
            lab.release()
            hsv.release()
            labChannels.forEach { it.release() }
            hsvChannels.forEach { it.release() }
            kernelBig.release()
            kernelMid.release()
            edgeMaps.forEach { it.release() }
        }
    }

    fun orderQuadPoints(pts: List<Point>): List<Point> {
        val cx = pts.map { it.x }.average()
        val cy = pts.map { it.y }.average()
        val sorted = pts.sortedBy { atan2(it.y - cy, it.x - cx) }.toMutableList()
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

    private fun validateConvexQuad(pts: List<Point>, w: Int, h: Int): Pair<Boolean, Float> {
        if (pts.size != 4) return false to 0f
        val ordered = orderQuadPoints(pts)
        val mop = MatOfPoint(*ordered.toTypedArray())
        val isConvex = Imgproc.isContourConvex(mop)
        val area = Imgproc.contourArea(mop)
        mop.release()
        if (!isConvex) return false to 0f

        val ratio = area / max(1.0, (w * h).toDouble())
        if (ratio < 0.06 || ratio > 0.995) return false to 0f

        var anglePenalty = 0.0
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
            if (n1 < 12.0 || n2 < 12.0) return false to 0f
            val cosA = ((v1x * v2x + v1y * v2y) / (n1 * n2)).coerceIn(-1.0, 1.0)
            val deg = Math.toDegrees(acos(cosA))
            if (deg < 35.0 || deg > 145.0) return false to 0f
            anglePenalty += abs(deg - 90.0)
        }
        val rectScore = max(0.0, 1.0 - anglePenalty / 180.0)
        val score = (0.55 * min(1.0, ratio / 0.65) + 0.45 * rectScore).toFloat()
        return true to score
    }

    fun processFullPipeline(
        origBitmap: Bitmap,
        quadNorm: List<QuadPoint>,
        opts: EnhanceOptions
    ): ScanPipelineResult {
        val t0 = SystemClock.elapsedRealtime()
        val origBgr = bitmapToBgrMat(origBitmap)
        var warped = Mat()
        var rotated: Mat? = null
        var dewarped: Mat? = null
        var enhanced: Mat? = null

        try {
            warped = perspectiveWarp(origBgr, quadNorm, opts.aspectMode)
            var work = warped
            if (opts.rotation % 360 != 0) {
                rotated = rotateMat(warped, opts.rotation)
                work = rotated
            }

            var dewarpEngine = "none"
            if (opts.dewarp) {
                val aiOut = aiModels.dewarpBgr(work)
                if (aiOut != null) {
                    dewarped = aiOut
                    work = aiOut
                    dewarpEngine = "uvdoc_onnx"
                } else {
                    dewarped = dewarpGeometricFallback(work)
                    work = dewarped
                    dewarpEngine = "opencv_curve"
                }
            }

            enhanced = enhanceDocumentMat(work, opts)
            val warpedBmp = bgrMatToBitmap(work)
            val processedBmp = bgrMatToBitmap(enhanced)
            val elapsed = (SystemClock.elapsedRealtime() - t0).toInt()
            return ScanPipelineResult(
                warped = warpedBmp,
                processed = processedBmp,
                processMs = elapsed,
                dewarpEngine = dewarpEngine
            )
        } finally {
            origBgr.release()
            warped.release()
            rotated?.release()
            dewarped?.release()
            enhanced?.release()
        }
    }

    private fun perspectiveWarp(
        bgr: Mat,
        quadNorm: List<QuadPoint>,
        aspectMode: AspectMode,
        maxOutputSide: Int = 2480
    ): Mat {
        val w = bgr.cols()
        val h = bgr.rows()
        val quadPx = orderQuadPoints(
            quadNorm.map { Point((it.x * w).toDouble(), (it.y * h).toDouble()) }
        )
        val (tl, tr, br, bl) = quadPx
        val rawW = max(hypot(tr.x - tl.x, tr.y - tl.y), hypot(br.x - bl.x, br.y - bl.y))
        val rawH = max(hypot(bl.x - tl.x, bl.y - tl.y), hypot(br.x - tr.x, br.y - tr.y))

        val ratio = when (aspectMode) {
            AspectMode.A4_PORTRAIT -> 210.0 / 297.0
            AspectMode.A4_LANDSCAPE -> 297.0 / 210.0
            AspectMode.FREE -> rawW / max(1.0, rawH)
            AspectMode.AUTO -> estimatePerspectiveAspect(quadPx, w, h)
        }

        val baseLong = min(maxOutputSide, max(1200, (max(rawW, rawH) * 1.05).roundToInt()))
        val outW: Int
        val outH: Int
        if (ratio >= 1.0) {
            outW = baseLong
            outH = max(200, (outW / ratio).roundToInt())
        } else {
            outH = baseLong
            outW = max(200, (outH * ratio).roundToInt())
        }

        val srcMat = MatOfPoint2f(*quadPx.toTypedArray())
        val dstMat = MatOfPoint2f(
            Point(0.0, 0.0),
            Point((outW - 1).toDouble(), 0.0),
            Point((outW - 1).toDouble(), (outH - 1).toDouble()),
            Point(0.0, (outH - 1).toDouble())
        )
        val transform = Imgproc.getPerspectiveTransform(srcMat, dstMat)
        val warped = Mat()
        try {
            Imgproc.warpPerspective(
                bgr,
                warped,
                transform,
                Size(outW.toDouble(), outH.toDouble()),
                Imgproc.INTER_CUBIC,
                Core.BORDER_REPLICATE,
                Scalar(255.0, 255.0, 255.0)
            )
            return warped
        } finally {
            srcMat.release()
            dstMat.release()
            transform.release()
        }
    }

    private fun estimatePerspectiveAspect(quad: List<Point>, imgW: Int, imgH: Int): Double {
        val (tl, tr, br, bl) = quad
        val topW = hypot(tr.x - tl.x, tr.y - tl.y)
        val botW = hypot(br.x - bl.x, br.y - bl.y)
        val leftH = hypot(bl.x - tl.x, bl.y - tl.y)
        val rightH = hypot(br.x - tr.x, br.y - tr.y)
        val avgRatio = max(topW, botW) / max(1.0, max(leftH, rightH))

        val u0 = imgW / 2.0
        val v0 = imgH / 2.0
        val m1 = doubleArrayOf(tl.x - u0, tl.y - v0, 1.0)
        val m2 = doubleArrayOf(tr.x - u0, tr.y - v0, 1.0)
        val m3 = doubleArrayOf(bl.x - u0, bl.y - v0, 1.0)
        val m4 = doubleArrayOf(br.x - u0, br.y - v0, 1.0)

        fun cross(a: DoubleArray, b: DoubleArray) = doubleArrayOf(
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]
        )
        fun dot(a: DoubleArray, b: DoubleArray) = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

        return try {
            val c14 = cross(m1, m4)
            val d2 = dot(cross(m2, m4), m3)
            val d3 = dot(cross(m3, m4), m2)
            if (abs(d2) < 1e-6 || abs(d3) < 1e-6) return avgRatio.coerceIn(0.35, 3.0)
            val k2 = dot(c14, m3) / d2
            val k3 = dot(c14, m2) / d3
            val n2 = doubleArrayOf(k2 * m2[0] - m1[0], k2 * m2[1] - m1[1], k2 * m2[2] - m1[2])
            val n3 = doubleArrayOf(k3 * m3[0] - m1[0], k3 * m3[1] - m1[1], k3 * m3[2] - m1[2])
            val denom = n2[2] * n3[2]
            if (abs(denom) < 1e-6) return avgRatio.coerceIn(0.35, 3.0)
            val fSq = -(n2[0] * n3[0] + n2[1] * n3[1]) / denom
            if (fSq <= 100.0 || fSq > 1e10) return avgRatio.coerceIn(0.35, 3.0)
            val num = n2[0] * n2[0] + n2[1] * n2[1] + fSq * n2[2] * n2[2]
            val den = max(1e-6, n3[0] * n3[0] + n3[1] * n3[1] + fSq * n3[2] * n3[2])
            val est = sqrt(max(0.1, num / den))
            if (est in (0.45 * avgRatio)..(2.2 * avgRatio)) est.coerceIn(0.35, 3.0)
            else avgRatio.coerceIn(0.35, 3.0)
        } catch (_: Exception) {
            avgRatio.coerceIn(0.35, 3.0)
        }
    }

    private fun rotateMat(src: Mat, degrees: Int): Mat {
        val dst = Mat()
        when (((degrees % 360) + 360) % 360) {
            90 -> Core.rotate(src, dst, Core.ROTATE_90_CLOCKWISE)
            180 -> Core.rotate(src, dst, Core.ROTATE_180)
            270 -> Core.rotate(src, dst, Core.ROTATE_90_COUNTERCLOCKWISE)
            else -> src.copyTo(dst)
        }
        return dst
    }

    private fun dewarpGeometricFallback(bgr: Mat): Mat {
        // 轻量文字基线中值弯曲校正（当 UVDoc ONNX 不可用时兜底）
        val w = bgr.cols()
        val h = bgr.rows()
        val gray = Mat()
        val bin = Mat()
        val horiz = Mat()
        val hierarchy = Mat()
        val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(max(15, w / 35).toDouble(), 3.0))
        val contours = ArrayList<MatOfPoint>()
        try {
            Imgproc.cvtColor(bgr, gray, Imgproc.COLOR_BGR2GRAY)
            Imgproc.adaptiveThreshold(gray, bin, 255.0, Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C, Imgproc.THRESH_BINARY_INV, 31, 12.0)
            Imgproc.morphologyEx(bin, horiz, Imgproc.MORPH_CLOSE, kernel)
            Imgproc.findContours(horiz, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)

            val nCols = 16
            val offsets = ArrayList<FloatArray>()
            for (cnt in contours) {
                val rect = Imgproc.boundingRect(cnt)
                if (rect.width < w * 0.45 || rect.height > h * 0.12 || rect.height < 4) continue
                val pts = cnt.toArray()
                val curve = FloatArray(nCols) { Float.NaN }
                val step = w.toFloat() / nCols
                for (c in 0 until nCols) {
                    val cx = (c + 0.5f) * step
                    val ys = pts.filter { abs(it.x - cx) <= step * 0.8 }.map { it.y.toFloat() }.sorted()
                    if (ys.isNotEmpty()) curve[c] = ys[ys.size / 2]
                }
                val valid = curve.filter { !it.isNaN() }
                if (valid.size >= nCols / 2) {
                    val med = valid.sorted()[valid.size / 2]
                    val filled = FloatArray(nCols) { idx -> if (curve[idx].isNaN()) 0f else curve[idx] - med }
                    if (filled.maxOf { abs(it) } < h * 0.08f) offsets.add(filled)
                }
            }
            if (offsets.size < 3) return bgr.clone()

            val medCols = FloatArray(nCols) { c ->
                val colVals = offsets.map { it[c] }.sorted()
                colVals[colVals.size / 2]
            }
            val ptp = (medCols.maxOrNull() ?: 0f) - (medCols.minOrNull() ?: 0f)
            if (ptp < 4f) return bgr.clone()

            val mapX = Mat(h, w, CvType.CV_32FC1)
            val mapY = Mat(h, w, CvType.CV_32FC1)
            val mx = FloatArray(w * h)
            val my = FloatArray(w * h)
            val colDy = FloatArray(w) { x ->
                val pos = (x.toFloat() / max(1, w - 1)) * (nCols - 1)
                val i0 = pos.toInt().coerceIn(0, nCols - 1)
                val i1 = (i0 + 1).coerceIn(0, nCols - 1)
                val frac = pos - i0
                medCols[i0] * (1f - frac) + medCols[i1] * frac
            }
            for (y in 0 until h) {
                val base = y * w
                for (x in 0 until w) {
                    mx[base + x] = x.toFloat()
                    my[base + x] = y + colDy[x]
                }
            }
            mapX.put(0, 0, mx)
            mapY.put(0, 0, my)
            val out = Mat()
            Imgproc.remap(bgr, out, mapX, mapY, Imgproc.INTER_CUBIC, Core.BORDER_REPLICATE)
            mapX.release()
            mapY.release()
            return out
        } finally {
            gray.release()
            bin.release()
            horiz.release()
            hierarchy.release()
            kernel.release()
            contours.forEach { it.release() }
        }
    }

    /**
     * 6 大超清扫描光学增强模式（与 Python 实测验证版本严格对齐）
     */
    private fun enhanceDocumentMat(warpedBgr: Mat, opts: EnhanceOptions): Mat {
        val mode = opts.mode
        if (mode == ScanFilterMode.ORIGINAL) {
            val toned = applyToneAdjust(warpedBgr, opts.brightness, opts.contrast)
            return try {
                unsharpTextSharpen(toned, opts.sharpness * 0.4f)
            } finally {
                toned.release()
            }
        }

        // 1. 光照场除法归一化：消除阴影、折痕与泛黄底色
        val norm = illuminationNormalize(warpedBgr, opts.shadowRemoval)
        val normClean = Mat()
        try {
            Imgproc.bilateralFilter(norm, normClean, 5, 22.0, 22.0)

            return when (mode) {
                ScanFilterMode.BW_CRISP -> {
                    val gray = Mat()
                    val bw = Mat()
                    val bwBgr = Mat()
                    try {
                        Imgproc.cvtColor(normClean, gray, Imgproc.COLOR_BGR2GRAY)
                        softSauvolaBw(gray, bw, opts.contrast, opts.brightness)
                        Imgproc.cvtColor(bw, bwBgr, Imgproc.COLOR_GRAY2BGR)
                        unsharpTextSharpen(bwBgr, opts.sharpness * 0.6f)
                    } finally {
                        gray.release()
                        bw.release()
                        bwBgr.release()
                    }
                }

                ScanFilterMode.BW_STAMP -> {
                    val gray = Mat()
                    val bw = Mat()
                    val bwBgr = Mat()
                    val stampBoosted = Mat()
                    val blended = Mat()
                    try {
                        Imgproc.cvtColor(normClean, gray, Imgproc.COLOR_BGR2GRAY)
                        softSauvolaBw(gray, bw, opts.contrast, opts.brightness)
                        Imgproc.cvtColor(bw, bwBgr, Imgproc.COLOR_GRAY2BGR)

                        val redMask = computeColorInkMask(normClean, redOnly = true)
                        boostColorSaturation(normClean, stampBoosted, redMask, max(0.8f, opts.stampBoost * 1.25f))
                        alphaBlendBgr(bwBgr, stampBoosted, redMask, blended)
                        unsharpTextSharpen(blended, opts.sharpness * 0.85f)
                    } finally {
                        gray.release()
                        bw.release()
                        bwBgr.release()
                        stampBoosted.release()
                        blended.release()
                    }
                }

                ScanFilterMode.INK_SAVE -> {
                    val gray = Mat()
                    val outGray = Mat()
                    val outBgr = Mat()
                    val toned = Mat()
                    try {
                        Imgproc.cvtColor(normClean, gray, Imgproc.COLOR_BGR2GRAY)
                        applyInkSaveGray(gray, outGray)
                        Imgproc.cvtColor(outGray, outBgr, Imgproc.COLOR_GRAY2BGR)
                        val t = applyToneAdjust(outBgr, opts.brightness, opts.contrast)
                        try {
                            unsharpTextSharpen(t, opts.sharpness * 0.75f)
                        } finally {
                            t.release()
                        }
                    } finally {
                        gray.release()
                        outGray.release()
                        outBgr.release()
                        toned.release()
                    }
                }

                ScanFilterMode.MAGIC_COLOR -> {
                    val magic = applyMagicColor(normClean, opts.stampBoost)
                    val toned = applyToneAdjust(magic, opts.brightness, opts.contrast)
                    magic.release()
                    try {
                        unsharpTextSharpen(toned, opts.sharpness * 1.05f)
                    } finally {
                        toned.release()
                    }
                }

                ScanFilterMode.SUPER_HD, ScanFilterMode.ORIGINAL -> {
                    val superHd = applySuperHd(normClean, opts)
                    val toned = applyToneAdjust(superHd, opts.brightness, opts.contrast)
                    superHd.release()
                    try {
                        unsharpTextSharpen(toned, opts.sharpness * 1.15f)
                    } finally {
                        toned.release()
                    }
                }
            }
        } finally {
            norm.release()
            normClean.release()
        }
    }

    private fun illuminationNormalize(bgr: Mat, shadowRemoval: Float): Mat {
        val w = bgr.cols()
        val h = bgr.rows()
        val strength = shadowRemoval.coerceIn(0f, 1f).toDouble()
        val workW = min(w, 480)
        val scale = workW.toDouble() / w.toDouble()
        val workH = max(16, (h * scale).roundToInt())

        val small = Mat()
        val bgSmall = Mat()
        val blurSmall = Mat()
        val bgFull = Mat()
        val bgFloat = Mat()
        val srcFloat = Mat()
        val divFloat = Mat()
        val out = Mat()

        val kMorph = max(15, (workW * 0.055).roundToInt() or 1)
        val kBlur = max(15, (workW * 0.07).roundToInt() or 1)
        val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(kMorph.toDouble(), kMorph.toDouble()))

        try {
            Imgproc.resize(bgr, small, Size(workW.toDouble(), workH.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            Imgproc.morphologyEx(small, bgSmall, Imgproc.MORPH_CLOSE, kernel)
            Imgproc.GaussianBlur(bgSmall, bgSmall, Size(kBlur.toDouble(), kBlur.toDouble()), 0.0)
            Imgproc.GaussianBlur(small, blurSmall, Size(kBlur.toDouble(), kBlur.toDouble()), 0.0)
            Core.max(bgSmall, blurSmall, bgSmall)
            Imgproc.resize(bgSmall, bgFull, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)

            bgFull.convertTo(bgFloat, CvType.CV_32FC3)
            if (strength < 0.999) {
                val whiteMat = Mat(bgFloat.size(), CvType.CV_32FC3, Scalar(255.0, 255.0, 255.0))
                try {
                    Core.addWeighted(bgFloat, strength, whiteMat, 1.0 - strength, 0.0, bgFloat)
                } finally {
                    whiteMat.release()
                }
            }
            Core.max(bgFloat, Scalar(28.0, 28.0, 28.0), bgFloat)
            bgr.convertTo(srcFloat, CvType.CV_32FC3)
            Core.divide(srcFloat, bgFloat, divFloat, 255.0)
            divFloat.convertTo(out, CvType.CV_8UC3)
            return out
        } finally {
            small.release()
            bgSmall.release()
            blurSmall.release()
            bgFull.release()
            bgFloat.release()
            srcFloat.release()
            divFloat.release()
            kernel.release()
        }
    }

    private fun computeColorInkMask(bgrNorm: Mat, redOnly: Boolean): FloatArray {
        val w = bgrNorm.cols()
        val h = bgrNorm.rows()
        val n = w * h
        val hsv = Mat()
        val lab = Mat()
        val maskMat = Mat(h, w, CvType.CV_32FC1)
        val maskBlur = Mat()
        try {
            Imgproc.cvtColor(bgrNorm, hsv, Imgproc.COLOR_BGR2HSV)
            Imgproc.cvtColor(bgrNorm, lab, Imgproc.COLOR_BGR2Lab)
            val hsvBytes = ByteArray(n * 3)
            val labBytes = ByteArray(n * 3)
            hsv.get(0, 0, hsvBytes)
            lab.get(0, 0, labBytes)

            val mask = FloatArray(n)
            var idx = 0
            for (i in 0 until n) {
                val hv = hsvBytes[idx].toInt() and 0xFF
                val sv = (hsvBytes[idx + 1].toInt() and 0xFF).toFloat()
                val vv = (hsvBytes[idx + 2].toInt() and 0xFF).toFloat()

                val aOff = (labBytes[idx + 1].toInt() and 0xFF) - 128f
                val bOff = (labBytes[idx + 2].toInt() and 0xFF) - 128f
                idx += 3

                mask[i] = if (redOnly) {
                    if (hv <= 16 || hv >= 162) {
                        val satScore = ((sv - 42f) / 55f).coerceIn(0f, 1f)
                        val aScore = ((aOff - 14f) / 22f).coerceIn(0f, 1f)
                        val strongA = ((aOff - 22f) / 24f).coerceIn(0f, 1f)
                        val valScore = ((252f - vv) / 25f).coerceIn(0f, 1f)
                        max(satScore * aScore, strongA) * valScore
                    } else 0f
                } else {
                    val chroma = hypot(aOff.toDouble(), bOff.toDouble()).toFloat()
                    val satScore = ((sv - 34f) / 50f).coerceIn(0f, 1f)
                    val cScore = ((chroma - 13f) / 20f).coerceIn(0f, 1f)
                    val strongC = ((chroma - 20f) / 22f).coerceIn(0f, 1f)
                    max(satScore * cScore, strongC)
                }
            }
            maskMat.put(0, 0, mask)
            Imgproc.GaussianBlur(maskMat, maskBlur, Size(3.0, 3.0), 0.0)
            val smooth = FloatArray(n)
            maskBlur.get(0, 0, smooth)
            for (i in 0 until n) smooth[i] = smooth[i].coerceIn(0f, 1f)
            return smooth
        } finally {
            hsv.release()
            lab.release()
            maskMat.release()
            maskBlur.release()
        }
    }

    private fun boostColorSaturation(srcBgr: Mat, dstBgr: Mat, mask: FloatArray, boost: Float) {
        if (boost <= 0.01f) {
            srcBgr.copyTo(dstBgr)
            return
        }
        val hsv = Mat()
        try {
            Imgproc.cvtColor(srcBgr, hsv, Imgproc.COLOR_BGR2HSV)
            val n = srcBgr.cols() * srcBgr.rows()
            val bytes = ByteArray(n * 3)
            hsv.get(0, 0, bytes)
            var idx = 0
            for (i in 0 until n) {
                val m = mask[i]
                if (m > 0.01f) {
                    val s = (bytes[idx + 1].toInt() and 0xFF) * (1f + 0.42f * boost * m)
                    val v = (bytes[idx + 2].toInt() and 0xFF) * (1f - 0.08f * boost * m)
                    bytes[idx + 1] = s.roundToInt().coerceIn(0, 255).toByte()
                    bytes[idx + 2] = v.roundToInt().coerceIn(0, 255).toByte()
                }
                idx += 3
            }
            hsv.put(0, 0, bytes)
            Imgproc.cvtColor(hsv, dstBgr, Imgproc.COLOR_HSV2BGR)
        } finally {
            hsv.release()
        }
    }

    private fun alphaBlendBgr(baseBgr: Mat, overlayBgr: Mat, mask: FloatArray, outBgr: Mat) {
        val w = baseBgr.cols()
        val h = baseBgr.rows()
        val n = w * h
        val b1 = ByteArray(n * 3)
        val b2 = ByteArray(n * 3)
        baseBgr.get(0, 0, b1)
        overlayBgr.get(0, 0, b2)
        val out = ByteArray(n * 3)
        var idx = 0
        for (i in 0 until n) {
            val m = mask[i]
            val inv = 1f - m
            out[idx] = ((b1[idx].toInt() and 0xFF) * inv + (b2[idx].toInt() and 0xFF) * m).roundToInt().coerceIn(0, 255).toByte()
            out[idx + 1] = ((b1[idx + 1].toInt() and 0xFF) * inv + (b2[idx + 1].toInt() and 0xFF) * m).roundToInt().coerceIn(0, 255).toByte()
            out[idx + 2] = ((b1[idx + 2].toInt() and 0xFF) * inv + (b2[idx + 2].toInt() and 0xFF) * m).roundToInt().coerceIn(0, 255).toByte()
            idx += 3
        }
        outBgr.create(h, w, CvType.CV_8UC3)
        outBgr.put(0, 0, out)
    }

    private fun softSauvolaBw(grayU8: Mat, outU8: Mat, contrast: Float, brightness: Int) {
        val w = grayU8.cols()
        val h = grayU8.rows()
        val n = w * h
        val gFloat = Mat()
        val gSq = Mat()
        val meanMat = Mat()
        val sqMeanMat = Mat()
        val win = max(25, (min(w, h) * 0.032).roundToInt() or 1)
        try {
            grayU8.convertTo(gFloat, CvType.CV_32FC1)
            Core.multiply(gFloat, gFloat, gSq)
            Imgproc.boxFilter(gFloat, meanMat, CvType.CV_32FC1, Size(win.toDouble(), win.toDouble()), Point(-1.0, -1.0), true, Core.BORDER_REPLICATE)
            Imgproc.boxFilter(gSq, sqMeanMat, CvType.CV_32FC1, Size(win.toDouble(), win.toDouble()), Point(-1.0, -1.0), true, Core.BORDER_REPLICATE)

            val gArr = FloatArray(n)
            val mArr = FloatArray(n)
            val sArr = FloatArray(n)
            gFloat.get(0, 0, gArr)
            meanMat.get(0, 0, mArr)
            sqMeanMat.get(0, 0, sArr)

            val shift = brightness * 0.8f
            val slope = 0.16f * max(0.5f, contrast)
            val outBytes = ByteArray(n)

            for (i in 0 until n) {
                val g = gArr[i]
                val m = mArr[i]
                val std = sqrt(max(0f, sArr[i] - m * m))
                var thresh = m * (1f + 0.22f * (std / 128f - 1f))
                if (m > 228f && std < 9f) thresh = min(thresh, 205f)
                val center = (thresh - 8f + shift).coerceIn(45f, 240f)
                val z = ((g - center) * slope).coerceIn(-12f, 12f)
                var v = 255f / (1f + exp(-z))
                if (v > 243f) v = 255f else if (v < 12f) v = 0f
                outBytes[i] = v.roundToInt().coerceIn(0, 255).toByte()
            }
            outU8.create(h, w, CvType.CV_8UC1)
            outU8.put(0, 0, outBytes)
        } finally {
            gFloat.release()
            gSq.release()
            meanMat.release()
            sqMeanMat.release()
        }
    }

    private fun percentileFromGrayBytes(bytes: ByteArray, pct: Double): Float {
        val hist = IntArray(256)
        for (b in bytes) hist[b.toInt() and 0xFF]++
        val target = (bytes.size * pct / 100.0).toInt()
        var acc = 0
        for (v in 0..255) {
            acc += hist[v]
            if (acc >= target) return v.toFloat()
        }
        return 255f
    }

    private fun applyInkSaveGray(grayU8: Mat, outU8: Mat) {
        val w = grayU8.cols()
        val h = grayU8.rows()
        val bytes = ByteArray(w * h)
        grayU8.get(0, 0, bytes)
        val pWhite = percentileFromGrayBytes(bytes, 86.0)
        val pBlack = percentileFromGrayBytes(bytes, 2.0)
        val denom = max(35f, pWhite - pBlack)
        val out = ByteArray(bytes.size)
        for (i in bytes.indices) {
            val g = (bytes[i].toInt() and 0xFF).toFloat()
            val s = ((g - pBlack) / denom * 255f).coerceIn(0f, 255f)
            val v = if (s > 218f) 255f else 42f + s * (213f / 218f)
            out[i] = v.roundToInt().coerceIn(0, 255).toByte()
        }
        outU8.create(h, w, CvType.CV_8UC1)
        outU8.put(0, 0, out)
    }

    private fun applyMagicColor(normClean: Mat, stampBoost: Float): Mat {
        val w = normClean.cols()
        val h = normClean.rows()
        val n = w * h
        val lab = Mat()
        val out = Mat()
        try {
            Imgproc.cvtColor(normClean, lab, Imgproc.COLOR_BGR2Lab)
            val bytes = ByteArray(n * 3)
            lab.get(0, 0, bytes)

            val lHist = IntArray(256)
            var idx = 0
            for (i in 0 until n) {
                lHist[bytes[idx].toInt() and 0xFF]++
                idx += 3
            }
            fun pctFromHist(p: Double): Float {
                val target = (n * p / 100.0).toInt()
                var acc = 0
                for (v in 0..255) {
                    acc += lHist[v]
                    if (acc >= target) return v.toFloat()
                }
                return 255f
            }

            val whitePt = max(185f, pctFromHist(88.0))
            val blackPt = min(65f, pctFromHist(1.5))
            val denom = max(30f, whitePt - blackPt)
            val satFactor = 1f + 0.18f * stampBoost

            idx = 0
            for (i in 0 until n) {
                val l = (bytes[idx].toInt() and 0xFF).toFloat()
                val lStretch = ((l - blackPt) / denom * 255f).coerceIn(0f, 255f)
                val lNorm = lStretch / 255f
                val lCurve = if (lNorm > 0.82f) {
                    lStretch
                } else {
                    (lNorm.toDouble().pow(1.08) * 255.0).toFloat()
                }
                val bgWhiteMask = ((lCurve - 224f) / 24f).coerceIn(0f, 1f)
                val lFinal = if (lCurve > 240f) 255f else lCurve.coerceIn(0f, 255f)
                val chromaScale = (1f - 0.85f * bgWhiteMask) * satFactor
                val aVal = 128f + ((bytes[idx + 1].toInt() and 0xFF) - 128f) * chromaScale
                val bVal = 128f + ((bytes[idx + 2].toInt() and 0xFF) - 128f) * chromaScale

                bytes[idx] = lFinal.roundToInt().coerceIn(0, 255).toByte()
                bytes[idx + 1] = aVal.roundToInt().coerceIn(0, 255).toByte()
                bytes[idx + 2] = bVal.roundToInt().coerceIn(0, 255).toByte()
                idx += 3
            }
            lab.put(0, 0, bytes)
            Imgproc.cvtColor(lab, out, Imgproc.COLOR_Lab2BGR)
            return out
        } finally {
            lab.release()
        }
    }

    private fun applySuperHd(normClean: Mat, opts: EnhanceOptions): Mat {
        val w = normClean.cols()
        val h = normClean.rows()
        val n = w * h
        val colorMask = computeColorInkMask(normClean, redOnly = false)
        val gray = Mat()
        val stretchedMat = Mat(h, w, CvType.CV_8UC1)
        val softBw = Mat()
        val hdGrayBgr = Mat()
        val colorLayer = Mat()
        val colorLab = Mat()
        val colorClean = Mat()
        val out = Mat()

        try {
            Imgproc.cvtColor(normClean, gray, Imgproc.COLOR_BGR2GRAY)
            val grayBytes = ByteArray(n)
            gray.get(0, 0, grayBytes)
            val whitePt = max(180f, percentileFromGrayBytes(grayBytes, 84.0))
            val blackPt = min(75f, percentileFromGrayBytes(grayBytes, 1.2))
            val denom = max(32f, whitePt - blackPt)

            val stretchBytes = ByteArray(n)
            for (i in 0 until n) {
                val g = (grayBytes[i].toInt() and 0xFF).toFloat()
                stretchBytes[i] = ((g - blackPt) / denom * 255f).roundToInt().coerceIn(0, 255).toByte()
            }
            stretchedMat.put(0, 0, stretchBytes)
            softSauvolaBw(stretchedMat, softBw, contrast = 1.05f, brightness = 0)
            val softBytes = ByteArray(n)
            softBw.get(0, 0, softBytes)

            val hdBytes = ByteArray(n)
            for (i in 0 until n) {
                val gs = (stretchBytes[i].toInt() and 0xFF).toFloat()
                val sb = (softBytes[i].toInt() and 0xFF).toFloat()
                val whiteW = ((gs - 165f) / 55f).coerceIn(0f, 1f)
                var lHd = gs * (1f - 0.65f * whiteW) + sb * (0.65f * whiteW)
                if (lHd < 150f) {
                    lHd = (lHd / 150.0).pow(1.22).toFloat() * 145f
                }
                if (lHd > 236f) lHd = 255f
                hdBytes[i] = lHd.roundToInt().coerceIn(0, 255).toByte()
            }
            stretchedMat.put(0, 0, hdBytes)
            Imgproc.cvtColor(stretchedMat, hdGrayBgr, Imgproc.COLOR_GRAY2BGR)

            // 彩色公章/批注层
            boostColorSaturation(normClean, colorLayer, colorMask, opts.stampBoost)
            Imgproc.cvtColor(colorLayer, colorLab, Imgproc.COLOR_BGR2Lab)
            val cBytes = ByteArray(n * 3)
            colorLab.get(0, 0, cBytes)
            val cBlack = blackPt * 0.7f
            val cDenom = max(35f, whitePt - cBlack)
            var idx = 0
            for (i in 0 until n) {
                val l = (cBytes[idx].toInt() and 0xFF).toFloat()
                cBytes[idx] = ((l - cBlack) / cDenom * 255f).roundToInt().coerceIn(0, 255).toByte()
                idx += 3
            }
            colorLab.put(0, 0, cBytes)
            Imgproc.cvtColor(colorLab, colorClean, Imgproc.COLOR_Lab2BGR)

            alphaBlendBgr(hdGrayBgr, colorClean, colorMask, out)
            return out
        } finally {
            gray.release()
            stretchedMat.release()
            softBw.release()
            hdGrayBgr.release()
            colorLayer.release()
            colorLab.release()
            colorClean.release()
        }
    }

    private fun applyToneAdjust(bgr: Mat, brightness: Int, contrast: Float): Mat {
        if (brightness == 0 && abs(contrast - 1.0f) < 0.01f) return bgr.clone()
        val lab = Mat()
        val out = Mat()
        try {
            Imgproc.cvtColor(bgr, lab, Imgproc.COLOR_BGR2Lab)
            val n = bgr.cols() * bgr.rows()
            val bytes = ByteArray(n * 3)
            lab.get(0, 0, bytes)
            val lut = ByteArray(256) { v ->
                ((v - 128f) * contrast + 128f + brightness * 1.15f).roundToInt().coerceIn(0, 255).toByte()
            }
            var idx = 0
            for (i in 0 until n) {
                bytes[idx] = lut[bytes[idx].toInt() and 0xFF]
                idx += 3
            }
            lab.put(0, 0, bytes)
            Imgproc.cvtColor(lab, out, Imgproc.COLOR_Lab2BGR)
            return out
        } finally {
            lab.release()
        }
    }

    private fun unsharpTextSharpen(bgr: Mat, amount: Float): Mat {
        if (amount <= 0.01f) return bgr.clone()
        val lab = Mat()
        val channels = ArrayList<Mat>(3)
        val lFloat = Mat()
        val blurFine = Mat()
        val blurMid = Mat()
        val out = Mat()
        try {
            Imgproc.cvtColor(bgr, lab, Imgproc.COLOR_BGR2Lab)
            Core.split(lab, channels)
            channels[0].convertTo(lFloat, CvType.CV_32FC1)
            Imgproc.GaussianBlur(lFloat, blurFine, Size(0.0, 0.0), 1.0)
            Imgproc.GaussianBlur(lFloat, blurMid, Size(0.0, 0.0), 2.4)

            val n = bgr.cols() * bgr.rows()
            val lArr = FloatArray(n)
            val fArr = FloatArray(n)
            val mArr = FloatArray(n)
            lFloat.get(0, 0, lArr)
            blurFine.get(0, 0, fArr)
            blurMid.get(0, 0, mArr)

            val outL = ByteArray(n)
            for (i in 0 until n) {
                val lv = lArr[i]
                val df = lv - fArr[i]
                val dm = lv - mArr[i]
                val edgeW = ((abs(df) - 2f) / 6f).coerceIn(0f, 1f)
                val nonBg = ((250f - lv) / 22f).coerceIn(0f, 1f)
                val res = lv + (0.85f * amount * df + 0.35f * amount * dm) * edgeW * nonBg
                outL[i] = res.roundToInt().coerceIn(0, 255).toByte()
            }
            channels[0].put(0, 0, outL)
            Core.merge(channels, lab)
            Imgproc.cvtColor(lab, out, Imgproc.COLOR_Lab2BGR)
            return out
        } finally {
            lab.release()
            channels.forEach { it.release() }
            lFloat.release()
            blurFine.release()
            blurMid.release()
        }
    }
}
