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
    val dewarpEngine: String,
    val effectiveQuad: List<QuadPoint>? = null
)

/**
 * ClearScan v1.1 原生 PDF 级超清文档扫描引擎：
 * 1. 混合亚像素切边：DocAligner ONNX 粗定位 + OpenCV 高分辨率顶点融合 + 局部边缘吸附微内缩
 * 2. 智能防畸变曲面展平：在含背景原图上运行平滑正则化 UVDoc（平纸自动零畸变跳过）
 * 3. 高精度 Auto-Deskew：基于水平长线与文本行投影方差，自动拉平 0.1°~4.5° 残余歪斜
 * 4. 贴边黑角/暗影净化：自动清除接触四边的桌角黑三角、装订阴影与黑斑
 * 5. 原生 PDF 级光学重建：零双边模糊破坏、三通道光照场除法归一化、Lab 连续光滑纸底纯白化、
 *    无拼接全彩保鲜（红章/橙红Logo/蓝签自然鲜亮）与克制限幅微距清晰化
 */
class ScannerEngine(private val aiModels: OnnxAiModels) {

    fun decodeOrientedBitmapFromFile(file: File, maxLongSide: Int = 3200): Bitmap? {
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

    fun decodeOrientedBitmapFromUri(context: Context, uri: Uri, maxLongSide: Int = 3200): Bitmap? {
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

    fun makeThumbnail(src: Bitmap, maxSide: Int = 520): Bitmap {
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

    /**
     * AI + OpenCV 高分辨率亚像素融合切边：
     * - 当 DocAligner 与高分辨率 OpenCV 找到同一张纸（平均角点差 < 4.5%），直接采用高分辨率 OpenCV 精确顶点；
     * - 否则对 DocAligner 顶点做局部边缘吸附并轻微内缩 0.45% 杜绝深色桌角漏入。
     */
    fun detectDocumentQuadMat(bgr: Mat, useAi: Boolean = true): QuadDetectionResult {
        val w = bgr.cols()
        val h = bgr.rows()

        val (cvPts, cvScore) = detectQuadOpenCv(bgr, maxDim = 960)
        val cvOrdered = cvPts?.let { orderQuadPoints(it) }

        if (useAi) {
            val aiPts = aiModels.detectCorners(bgr)
            if (aiPts != null && aiPts.size == 4) {
                val aiPx = aiPts.map { Point((it.x * w).toDouble(), (it.y * h).toDouble()) }
                val (valid, sc) = validateConvexQuad(aiPx, w, h)
                if (valid) {
                    val aiOrdered = orderQuadPoints(aiPx)
                    // 若 OpenCV 高分辨率轮廓与 AI 高度吻合，采用 OpenCV 亚像素级轮廓顶点（精度提升 8~10 倍）
                    if (cvOrdered != null && cvScore > 0.35f) {
                        val meanNormDiff = (0 until 4).map { i ->
                            hypot((aiOrdered[i].x - cvOrdered[i].x) / w, (aiOrdered[i].y - cvOrdered[i].y) / h)
                        }.average()
                        if (meanNormDiff < 0.048) {
                            val shrunk = shrinkQuadInwardAdaptive(bgr, cvOrdered, 0.0035, w, h)
                            return QuadDetectionResult(toNormQuad(shrunk, w, h), "docaligner+cv", max(0.88f, cvScore))
                        }
                    }
                    // 单独使用 AI 时做逐边自适应内缩：有骑缝章的边零内缩完整保留，纯黑桌边微收
                    val refined = shrinkQuadInwardAdaptive(bgr, aiOrdered, 0.0055, w, h)
                    return QuadDetectionResult(toNormQuad(refined, w, h), "docaligner", max(0.75f, sc))
                }
            }
        }

        if (cvOrdered != null && cvScore > 0.25f) {
            val shrunk = shrinkQuadInwardAdaptive(bgr, cvOrdered, 0.0035, w, h)
            return QuadDetectionResult(toNormQuad(shrunk, w, h), "opencv", cvScore)
        }

        val fallback = listOf(
            QuadPoint(0.02f, 0.02f),
            QuadPoint(0.98f, 0.02f),
            QuadPoint(0.98f, 0.98f),
            QuadPoint(0.02f, 0.98f)
        )
        return QuadDetectionResult(fallback, "fallback", 0.1f)
    }

    /**
     * 骑缝章边缘自适应保护内缩：
     * 逐条边检测纸张边缘内侧 0.8%~3.2% 窄带是否存在红/蓝骑缝章；
     * 若某条边检测到骑缝章，则该条边不向内裁剪（完整保到最后 1 像素），仅对普通无章边缘微收去黑缝。
     */
    private fun shrinkQuadInwardAdaptive(
        bgr: Mat,
        pts: List<Point>,
        baseRatio: Double,
        w: Int,
        h: Int
    ): List<Point> {
        val cx = pts.map { it.x }.average()
        val cy = pts.map { it.y }.average()
        // 4 条边：0=Top(0-1), 1=Right(1-2), 2=Bottom(2-3), 3=Left(3-0)
        val edgeHasStamp = BooleanArray(4) { e ->
            val pA = pts[e]
            val pB = pts[(e + 1) % 4]
            detectStampAlongEdge(bgr, pA, pB, cx, cy, w, h)
        }
        return List(4) { i ->
            val p = pts[i]
            // 顶点 i 关联边 i 与边 (i + 3) % 4；若任一关联边含骑缝章则保护该角不内缩
            val protect = edgeHasStamp[i] || edgeHasStamp[(i + 3) % 4]
            val r = if (protect) 0.0 else baseRatio
            val nx = (p.x + (cx - p.x) * r).coerceIn(0.0, (w - 1).toDouble())
            val ny = (p.y + (cy - p.y) * r).coerceIn(0.0, (h - 1).toDouble())
            Point(nx, ny)
        }
    }

    private fun detectStampAlongEdge(
        bgr: Mat,
        pA: Point,
        pB: Point,
        cx: Double,
        cy: Double,
        w: Int,
        h: Int
    ): Boolean {
        val samples = 28
        var stampHits = 0
        for (s in 2 until samples - 2) {
            val t = s.toDouble() / samples
            val ex = pA.x + (pB.x - pA.x) * t
            val ey = pA.y + (pB.y - pA.y) * t
            // 沿指向中心方向探测 1.0% 与 2.4% 深度
            for (depth in doubleArrayOf(0.012, 0.026)) {
                val sx = (ex + (cx - ex) * depth).roundToInt().coerceIn(0, w - 1)
                val sy = (ey + (cy - ey) * depth).roundToInt().coerceIn(0, h - 1)
                val px = bgr.get(sy, sx) ?: continue
                val b = px[0]
                val g = px[1]
                val r = px[2]
                val isRedStamp = (r - g > 28.0 && r - b > 26.0 && r > 90.0)
                val isBlueStamp = (b - r > 32.0 && b - g > 18.0 && b > 90.0)
                if (isRedStamp || isBlueStamp) {
                    stampHits++
                    break
                }
            }
            if (stampHits >= 2) return true
        }
        return false
    }

    private fun toNormQuad(pts: List<Point>, w: Int, h: Int): List<QuadPoint> {
        return pts.map {
            QuadPoint(
                (it.x / w).toFloat().coerceIn(0f, 1f),
                (it.y / h).toFloat().coerceIn(0f, 1f)
            )
        }
    }

    fun detectQuadOpenCv(bgr: Mat, maxDim: Int = 960): Pair<List<Point>?, Float> {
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
                    for (cnt in contours.take(8)) {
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

    /**
     * 完整超清扫描管线（v1.1 彻底重构顺序）：
     * 1. 若开启曲面展平：优先在含背景原图上运行平滑正则化 UVDoc（平纸自动跳过零畸变！）
     * 2. 高精度透视拉直 + 用户旋转
     * 3. 0.1° 高精度 Auto-Deskew 自动拉平横线与文字行
     * 4. 原生 PDF 级光学增强 + 贴边黑角/黑斑自动净化 + 洁净呼吸白边
     */
    fun processFullPipeline(
        origBitmap: Bitmap,
        quadNorm: List<QuadPoint>,
        opts: EnhanceOptions,
        allowUvDoc: Boolean = true
    ): ScanPipelineResult {
        val t0 = SystemClock.elapsedRealtime()
        val origBgr = bitmapToBgrMat(origBitmap)
        var warped: Mat? = null
        var rotated: Mat? = null
        var deskewed: Mat? = null
        var enhanced: Mat? = null

        try {
            var dewarpEngine = "none"
            var chosenQuad = quadNorm
            if (allowUvDoc && aiModels.isUvDocReady) {
                // 运行 488x712 UVDoc 并做 1395 点 RANSAC 透视单应拟合：
                // - 真正弯曲厚书页（curvature >= 0.052 且网格健康）：执行 3D 展平；
                // - 平纸/微弯单页纸：用 UVDoc 全纸 RANSAC 单应四角与 DocAligner 四角仲裁，
                //   兼得 UVDoc 不裁半页空白的全纸边界能力 + 零畸变平面透视的绝对笔直！
                val uvRes = aiModels.analyzeAndDewarpBgr(origBgr, hasBackground = true, skipIfFlat = true)
                if (opts.dewarp && uvRes?.dewarpedBgr != null) {
                    warped = uvRes.dewarpedBgr
                    dewarpEngine = "uvdoc_onnx"
                    uvRes.fittedQuadNorm?.let { chosenQuad = it }
                } else {
                    uvRes?.dewarpedBgr?.release()
                    val uvQuad = uvRes?.fittedQuadNorm
                    if (uvQuad != null) {
                        chosenQuad = chooseBetterQuad(origBgr, quadNorm, uvQuad)
                    }
                    dewarpEngine = if (opts.dewarp) "flat_auto" else "none"
                }
            }

            if (warped == null) {
                warped = perspectiveWarp(origBgr, chosenQuad, opts.aspectMode)
            }
            // 透视/展平完成后立即释放全尺寸原图 Mat，降低后续增强阶段内存峰值
            origBgr.release()

            var work = warped
            if (opts.rotation % 360 != 0) {
                rotated = rotateMat(work, opts.rotation)
                work = rotated
            }

            // 自动 0.1° 精修拉平残余微歪 + 左页边距铅垂精矫正（消除细微梯形/错切，对齐 Word 级工整）
            if (opts.mode != ScanFilterMode.ORIGINAL) {
                val aligned = autoDeskewDocument(work)
                if (aligned != null) {
                    deskewed = aligned
                    work = aligned
                }
                val sheared = rectifyVerticalMarginShear(work)
                if (sheared != null) {
                    deskewed?.release()
                    deskewed = sheared
                    work = sheared
                }
            }

            // 第二阶段精展平：基于全页文本行基线与水平分隔线的 2D 光滑多项式拉直，彻底消除弧形与波浪文字！
            var textlineMat: Mat? = null
            if (opts.dewarp) {
                val straightened = textlineGuidedDewarp2D(work)
                if (straightened != null) {
                    textlineMat = straightened
                    work = straightened
                    dewarpEngine = if (dewarpEngine == "uvdoc_onnx") "uvdoc+textline" else "textline_2d"
                }
            }

            enhanced = enhanceDocumentMat(work, opts)
            val warpedBmp = bgrMatToBitmap(work)
            val processedBmp = bgrMatToBitmap(enhanced)
            textlineMat?.release()
            val elapsed = (SystemClock.elapsedRealtime() - t0).toInt()
            return ScanPipelineResult(
                warped = warpedBmp,
                processed = processedBmp,
                processMs = elapsed,
                dewarpEngine = dewarpEngine,
                effectiveQuad = chosenQuad
            )
        } finally {
            origBgr.release()
            warped?.release()
            rotated?.release()
            deskewed?.release()
            enhanced?.release()
        }
    }

    /**
     * 仲裁 DocAligner/OpenCV 四角与 UVDoc 1395点 RANSAC 透视单应四角：
     * - 当 DocAligner/OpenCV 在半页留白/浅桌面上把底边误裁在内部横线上（面积偏小）或与 UVDoc 显著分歧时，
     *   自动采用 UVDoc 全纸 RANSAC 单应四角（并叠加骑缝章保护微内缩），兼顾全纸完整性与绝对直线透视！
     */
    private fun chooseBetterQuad(
        origBgr: Mat,
        detQuad: List<QuadPoint>,
        uvQuad: List<QuadPoint>
    ): List<QuadPoint> {
        val w = origBgr.cols()
        val h = origBgr.rows()
        val uvPx = orderQuadPoints(uvQuad.map { Point((it.x * w).toDouble(), (it.y * h).toDouble()) })
        val (uvValid, uvScore) = validateConvexQuad(uvPx, w, h)
        if (!uvValid || uvScore < 0.42f) return detQuad

        val detPx = orderQuadPoints(detQuad.map { Point((it.x * w).toDouble(), (it.y * h).toDouble()) })
        val (detValid, _) = validateConvexQuad(detPx, w, h)
        if (!detValid) {
            val refined = shrinkQuadInwardAdaptive(origBgr, uvPx, 0.004, w, h)
            return toNormQuad(refined, w, h)
        }

        val detMop = MatOfPoint(*detPx.toTypedArray())
        val uvMop = MatOfPoint(*uvPx.toTypedArray())
        val detArea = Imgproc.contourArea(detMop)
        val uvArea = Imgproc.contourArea(uvMop)
        detMop.release()
        uvMop.release()

        val meanDiff = (0 until 4).map { i ->
            hypot((detPx[i].x - uvPx[i].x) / w, (detPx[i].y - uvPx[i].y) / h)
        }.average()

        // DocAligner 裁掉部分空白纸面（面积明显小于 UVDoc）或明显跑偏（>4.2%）-> 采用 UVDoc 全纸单应四角！
        return if (detArea < uvArea * 0.90 || meanDiff > 0.042) {
            val refined = shrinkQuadInwardAdaptive(origBgr, uvPx, 0.004, w, h)
            toNormQuad(refined, w, h)
        } else {
            detQuad
        }
    }

    private fun perspectiveWarp(
        bgr: Mat,
        quadNorm: List<QuadPoint>,
        aspectMode: AspectMode,
        maxOutputSide: Int = 2600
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
            AspectMode.A4_AUTO -> {
                // 根治斜拍仰角估算偏胖导致的“压扁变形”：落在常规办公纸比例区间内直接映射标准 A4 比例！
                val est = estimatePerspectiveAspect(quadPx, w, h)
                when {
                    est in 0.54..0.88 -> 210.0 / 297.0
                    est in 1.14..1.82 -> 297.0 / 210.0
                    else -> est
                }
            }
        }

        val baseLong = min(maxOutputSide, max(1500, (max(rawW, rawH) * 1.05).roundToInt()))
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

    /**
     * 高精度文本行 / 表格横线自动纠偏（0.1° ~ 4.5°）：
     * 优先检测长水平分隔线与文本行主方向，用白色边缘填充旋转拉至绝对 0.0° 水平。
     */
    private fun autoDeskewDocument(bgr: Mat): Mat? {
        val w = bgr.cols()
        val h = bgr.rows()
        val scale = min(1.0, 900.0 / max(w, h).toDouble())
        val sw = max(64, (w * scale).roundToInt())
        val sh = max(64, (h * scale).roundToInt())

        val small = Mat()
        val gray = Mat()
        val edges = Mat()
        val lines = Mat()
        try {
            Imgproc.resize(bgr, small, Size(sw.toDouble(), sh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            Imgproc.cvtColor(small, gray, Imgproc.COLOR_BGR2GRAY)
            // 裁掉最外 4% 避免边缘黑缝干扰角度检测
            val mx = (sw * 0.04).toInt()
            val my = (sh * 0.04).toInt()
            val inner = gray.submat(my, sh - my, mx, sw - mx)
            val blur = Mat()
            try {
                Imgproc.GaussianBlur(inner, blur, Size(3.0, 3.0), 0.0)
                Imgproc.Canny(blur, edges, 45.0, 135.0)
                val minLineLen = max(40.0, inner.cols() * 0.16)
                Imgproc.HoughLinesP(edges, lines, 1.0, Math.PI / 720.0, 45, minLineLen, 12.0)

                val angles = ArrayList<Pair<Double, Double>>() // (angleDeg, lengthWeight)
                for (i in 0 until lines.rows()) {
                    val v = lines.get(i, 0) ?: continue
                    val dx = v[2] - v[0]
                    val dy = v[3] - v[1]
                    val len = hypot(dx, dy)
                    if (len < minLineLen) continue
                    var deg = Math.toDegrees(atan2(dy, dx))
                    if (deg > 90.0) deg -= 180.0
                    if (deg < -90.0) deg += 180.0
                    if (abs(deg) <= 5.0) {
                        angles.add(deg to len)
                    }
                }

                val skewDeg: Double? = if (angles.size >= 2) {
                    // 加权中位数，极度抗异常线干扰
                    val sorted = angles.sortedBy { it.first }
                    val halfW = sorted.sumOf { it.second } * 0.5
                    var acc = 0.0
                    var med = sorted[sorted.size / 2].first
                    for ((deg, weight) in sorted) {
                        acc += weight
                        if (acc >= halfW) {
                            med = deg
                            break
                        }
                    }
                    med
                } else {
                    estimateSkewByRowProjection(inner)
                }

                if (skewDeg == null || abs(skewDeg) < 0.18 || abs(skewDeg) > 4.8) {
                    return null
                }

                val rotMat = Imgproc.getRotationMatrix2D(Point(w / 2.0, h / 2.0), skewDeg, 1.0)
                val out = Mat()
                try {
                    Imgproc.warpAffine(
                        bgr,
                        out,
                        rotMat,
                        Size(w.toDouble(), h.toDouble()),
                        Imgproc.INTER_CUBIC,
                        Core.BORDER_CONSTANT,
                        Scalar(255.0, 255.0, 255.0)
                    )
                    return out
                } finally {
                    rotMat.release()
                }
            } finally {
                inner.release()
                blur.release()
            }
        } finally {
            small.release()
            gray.release()
            edges.release()
            lines.release()
        }
    }

    /**
     * 当页面没有明显表格横线时，通过水平文字行投影方差最大化估算文档微倾斜角度。
     */
    private fun estimateSkewByRowProjection(grayInner: Mat): Double? {
        val bin = Mat()
        val rot = Mat()
        try {
            Imgproc.adaptiveThreshold(
                grayInner,
                bin,
                255.0,
                Imgproc.ADAPTIVE_THRESH_MEAN_C,
                Imgproc.THRESH_BINARY_INV,
                25,
                14.0
            )
            val center = Point(bin.cols() / 2.0, bin.rows() / 2.0)
            var bestAngle = 0.0
            var bestScore = -1.0

            fun evalAngle(deg: Double): Double {
                val m = Imgproc.getRotationMatrix2D(center, deg, 1.0)
                Imgproc.warpAffine(bin, rot, m, bin.size(), Imgproc.INTER_NEAREST, Core.BORDER_CONSTANT, Scalar(0.0))
                m.release()
                val rowSums = Mat()
                Core.reduce(rot, rowSums, 1, Core.REDUCE_SUM, CvType.CV_32F)
                val arr = FloatArray(rowSums.rows())
                rowSums.get(0, 0, arr)
                rowSums.release()
                var sumSqDiff = 0.0
                for (i in 1 until arr.size) {
                    val d = (arr[i] - arr[i - 1]).toDouble()
                    sumSqDiff += d * d
                }
                return sumSqDiff
            }

            // 粗搜 -4.0° ~ +4.0° 步长 0.4°
            var deg = -4.0
            while (deg <= 4.01) {
                val sc = evalAngle(deg)
                if (sc > bestScore) {
                    bestScore = sc
                    bestAngle = deg
                }
                deg += 0.4
            }
            // 精搜 bestAngle ± 0.4° 步长 0.1°
            val coarse = bestAngle
            var fine = coarse - 0.4
            while (fine <= coarse + 0.41) {
                val sc = evalAngle(fine)
                if (sc > bestScore) {
                    bestScore = sc
                    bestAngle = fine
                }
                fine += 0.1
            }
            return bestAngle
        } finally {
            bin.release()
            rot.release()
        }
    }

    /**
     * 贴边黑三角 / 桌角暗影 / 装订黑点自动清除：
     * 仅净化“直接接触图像四条外边界”且属于局部黑角/边斑的暗色连通域，绝不误伤内部正文和印章。
     */
    /**
     * 贴边黑三角 / 桌角暗影 / 装订黑点自动清除（含骑缝章色度豁免保护）：
     * - 只清除低饱和度黑/灰桌角阴影与装订黑斑；
     * - 任何含显著红/蓝/彩色墨迹的贴边连通域（如合同骑缝章、边缘批注）100% 免疫保护，绝不误擦！
     */
    private fun cleanBorderArtifacts(bgr: Mat) {
        val w = bgr.cols()
        val h = bgr.rows()
        val nearX = max(8, (w * 0.018).roundToInt())
        val nearY = max(8, (h * 0.018).roundToInt())
        val borderBandX = max(16, (w * 0.045).roundToInt())
        val borderBandY = max(16, (h * 0.045).roundToInt())

        val gray = Mat()
        val darkMask = Mat()
        val labels = Mat()
        val stats = Mat()
        val centroids = Mat()
        try {
            Imgproc.cvtColor(bgr, gray, Imgproc.COLOR_BGR2GRAY)
            // 阈值 215 连带吸收黑角周边的浅灰过渡圈
            Imgproc.threshold(gray, darkMask, 215.0, 255.0, Imgproc.THRESH_BINARY_INV)
            val numLabels = Imgproc.connectedComponentsWithStats(darkMask, labels, stats, centroids, 8, CvType.CV_32S)
            if (numLabels <= 1) return

            val candidate = BooleanArray(numLabels)
            var anyCandidate = false
            val totalArea = w * h

            for (lbl in 1 until numLabels) {
                val left = stats.get(lbl, Imgproc.CC_STAT_LEFT)[0].toInt()
                val top = stats.get(lbl, Imgproc.CC_STAT_TOP)[0].toInt()
                val cw = stats.get(lbl, Imgproc.CC_STAT_WIDTH)[0].toInt()
                val ch = stats.get(lbl, Imgproc.CC_STAT_HEIGHT)[0].toInt()
                val area = stats.get(lbl, Imgproc.CC_STAT_AREA)[0].toInt()
                val right = left + cw
                val bottom = top + ch

                val touchesEdge = left <= nearX || top <= nearY || right >= w - nearX || bottom >= h - nearY
                val insideThinBand = (right <= borderBandX) || (bottom <= borderBandY) ||
                    (left >= w - borderBandX) || (top >= h - borderBandY)

                if (touchesEdge && area < totalArea * 0.045 && cw < w * 0.45 && ch < h * 0.45) {
                    candidate[lbl] = true
                    anyCandidate = true
                } else if (insideThinBand && area < totalArea * 0.02 && max(cw, ch) < max(w, h) * 0.25) {
                    candidate[lbl] = true
                    anyCandidate = true
                }
            }

            if (!anyCandidate) return

            val n = w * h
            val lblArr = IntArray(n)
            labels.get(0, 0, lblArr)
            val bgrBytes = ByteArray(n * 3)
            bgr.get(0, 0, bgrBytes)

            // 骑缝章色度免疫检测：统计候选贴边连通域的彩色/红蓝印章像素数
            val colorPxCount = IntArray(numLabels)
            val stampPxCount = IntArray(numLabels)
            val totalPxCount = IntArray(numLabels)
            var pIdx = 0
            for (i in 0 until n) {
                val l = lblArr[i]
                if (l > 0 && candidate[l]) {
                    val b = bgrBytes[pIdx].toInt() and 0xFF
                    val g = bgrBytes[pIdx + 1].toInt() and 0xFF
                    val r = bgrBytes[pIdx + 2].toInt() and 0xFF
                    totalPxCount[l]++
                    val spread = max(r, max(g, b)) - min(r, min(g, b))
                    if (spread >= 26) colorPxCount[l]++
                    if ((r - g >= 28 && r - b >= 24) || (b - r >= 30 && b - g >= 18)) {
                        stampPxCount[l]++
                    }
                }
                pIdx += 3
            }

            val toClean = BooleanArray(numLabels)
            var anyClean = false
            for (lbl in 1 until numLabels) {
                if (!candidate[lbl]) continue
                val cnt = max(1, totalPxCount[lbl])
                val colorRatio = colorPxCount[lbl].toFloat() / cnt.toFloat()
                // 发现红色/蓝色骑缝章或明显彩色印记 -> 100% 豁免保留！
                if (stampPxCount[lbl] >= 18 || colorRatio >= 0.12f) continue
                toClean[lbl] = true
                anyClean = true
            }

            if (!anyClean) return

            val cleanMaskBytes = ByteArray(n)
            for (i in 0 until n) {
                val l = lblArr[i]
                if (l > 0 && toClean[l]) cleanMaskBytes[i] = 255.toByte()
            }
            val cleanMask = Mat(h, w, CvType.CV_8UC1)
            val dilateKernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(7.0, 7.0))
            try {
                cleanMask.put(0, 0, cleanMaskBytes)
                Imgproc.dilate(cleanMask, cleanMask, dilateKernel)
                bgr.setTo(Scalar(255.0, 255.0, 255.0), cleanMask)
            } finally {
                cleanMask.release()
                dilateKernel.release()
            }
        } finally {
            gray.release()
            darkMask.release()
            labels.release()
            stats.release()
            centroids.release()
        }
    }

    /**
     * 内容版心左页边距铅垂精矫正（RANSAC 拟合主左对齐列斜率）：
     * 在横线已 0.0° 水平的前提下，通过轻量纯水平错切（保持横线绝对水平不变）消除残余微梯形/斜切，
     * 让整页左边距如 Word 排版般笔直铅垂。
     */
    private fun rectifyVerticalMarginShear(bgr: Mat): Mat? {
        val w = bgr.cols()
        val h = bgr.rows()
        if (w < 300 || h < 300) return null

        val scale = min(1.0, 800.0 / w.toDouble())
        val sw = max(64, (w * scale).roundToInt())
        val sh = max(64, (h * scale).roundToInt())

        val small = Mat()
        val gray = Mat()
        val bin = Mat()
        val horiz = Mat()
        val hierarchy = Mat()
        val contours = ArrayList<MatOfPoint>()
        val kw = max(15, (sw * 0.036).roundToInt() or 1)
        val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(kw.toDouble(), 3.0))

        try {
            Imgproc.resize(bgr, small, Size(sw.toDouble(), sh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            Imgproc.cvtColor(small, gray, Imgproc.COLOR_BGR2GRAY)
            Imgproc.adaptiveThreshold(gray, bin, 255.0, Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C, Imgproc.THRESH_BINARY_INV, 25, 14.0)
            Imgproc.morphologyEx(bin, horiz, Imgproc.MORPH_CLOSE, kernel)
            Imgproc.findContours(horiz, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)

            val leftPts = ArrayList<Point>()
            for (cnt in contours) {
                val r = Imgproc.boundingRect(cnt)
                if (r.width >= sw * 0.16 && r.height <= sh * 0.06 && r.x > sw * 0.03 && r.x < sw * 0.30) {
                    leftPts.add(Point(r.x.toDouble(), r.y + r.height * 0.5))
                }
            }
            if (leftPts.size < 6) return null

            val maxSlope = Math.tan(Math.toRadians(3.0))
            val tol = sw * 0.0085
            var bestInliers = emptyList<Point>()
            for (i in leftPts.indices) {
                for (j in i + 1 until leftPts.size) {
                    val p1 = leftPts[i]
                    val p2 = leftPts[j]
                    val dy = p2.y - p1.y
                    if (abs(dy) < sh * 0.22) continue
                    val m = (p2.x - p1.x) / dy
                    if (abs(m) > maxSlope) continue
                    val c0 = p1.x - m * p1.y
                    val inliers = leftPts.filter { p -> abs(p.x - (m * p.y + c0)) <= tol }
                    if (inliers.size > bestInliers.size) {
                        bestInliers = inliers
                    }
                }
            }

            if (bestInliers.size < 6 || bestInliers.size < (leftPts.size * 0.42).roundToInt()) return null
            val ySpan = (bestInliers.maxOf { it.y } - bestInliers.minOf { it.y }) / sh
            if (ySpan < 0.32) return null

            // 最小二乘精确拟合 x = m * y + c
            val meanY = bestInliers.map { it.y }.average()
            val meanX = bestInliers.map { it.x }.average()
            var num = 0.0
            var den = 0.0
            for (p in bestInliers) {
                num += (p.y - meanY) * (p.x - meanX)
                den += (p.y - meanY) * (p.y - meanY)
            }
            if (den < 1e-3) return null
            val slope = num / den
            val deg = Math.toDegrees(atan2(slope, 1.0))
            if (abs(deg) < 0.25 || abs(deg) > 3.0) return null

            // 纯水平错切矩阵：x' = x - slope * (y - h/2), y' = y（保持横线绝对 0.0° 水平不变！）
            val shearMat = Mat(2, 3, CvType.CV_64FC1)
            shearMat.put(
                0, 0,
                1.0, -slope, slope * (h * 0.5),
                0.0, 1.0, 0.0
            )
            val out = Mat()
            try {
                Imgproc.warpAffine(
                    bgr,
                    out,
                    shearMat,
                    Size(w.toDouble(), h.toDouble()),
                    Imgproc.INTER_CUBIC,
                    Core.BORDER_CONSTANT,
                    Scalar(255.0, 255.0, 255.0)
                )
                return out
            } finally {
                shearMat.release()
            }
        } finally {
            small.release()
            gray.release()
            bin.release()
            horiz.release()
            hierarchy.release()
            kernel.release()
            contours.forEach { it.release() }
        }
    }

    /**
     * v1.7 零局部拉伸版 Textline-Guided 全局 2D 光滑曲面拉直：
     * 1. 纯水平 1px 闭运算（杜绝多栏紧密行上下粘连或跨栏误连）；
     * 2. 行内去均值（Within-Line Demeaned）联合拟合全局 6 项光滑 2D 多项式 + 4 轮 Huber IRLS 鲁棒正则，
     *    左右分栏短行天然共用同一张全局物理曲面，从数学根源杜绝邻行打架导致的局部文字拉长/压扁/歪斜；
     * 3. 对空白区域（如半页留白对账单）锁定 y 边界外推，绝不产生边缘飞逸；
     * 4. 严格雅可比硬护栏（最大纵向拉伸 <= 4.5%、最大水平斜率 <= 7.5%）与真实增益校验（RMS 至少下降 28%），
     *    平纸零重采样直接返回 null 保持 100% 原生锐度。
     */
    private fun textlineGuidedDewarp2D(bgr: Mat): Mat? {
        val w = bgr.cols()
        val h = bgr.rows()
        if (w < 240 || h < 240) return null

        val scale = min(1.0, 900.0 / w.toDouble())
        val sw = max(64, (w * scale).roundToInt())
        val sh = max(64, (h * scale).roundToInt())

        val small = Mat()
        val gray = Mat()
        val bin = Mat()
        val horiz = Mat()
        val hierarchy = Mat()
        val contours = ArrayList<MatOfPoint>()
        // 纯水平闭运算 (height = 1)：只连同行字距，绝不把上下紧密行或左右栏粘成歪斜大块！
        val kw = max(15, (sw * 0.028).roundToInt() or 1)
        val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(kw.toDouble(), 1.0))

        try {
            Imgproc.resize(bgr, small, Size(sw.toDouble(), sh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            Imgproc.cvtColor(small, gray, Imgproc.COLOR_BGR2GRAY)
            Imgproc.adaptiveThreshold(
                gray,
                bin,
                255.0,
                Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C,
                Imgproc.THRESH_BINARY_INV,
                25,
                14.0
            )
            // 清掉最外 2% 防止黑边干扰行提取
            val mx = max(2, (sw * 0.02).toInt())
            val my = max(2, (sh * 0.02).toInt())
            bin.submat(0, my, 0, sw).setTo(Scalar(0.0))
            bin.submat(sh - my, sh, 0, sw).setTo(Scalar(0.0))
            bin.submat(0, sh, 0, mx).setTo(Scalar(0.0))
            bin.submat(0, sh, sw - mx, sw).setTo(Scalar(0.0))

            Imgproc.morphologyEx(bin, horiz, Imgproc.MORPH_CLOSE, kernel)
            Imgproc.findContours(horiz, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)

            // 收集经过严格单行过滤的观测行 (xnArr, ynVal, yObsArr, lineWeight)
            class LineObs(
                val xn: DoubleArray,
                val yn: Double,
                val ys: DoubleArray,
                val weight: Double
            )

            val lineObsList = ArrayList<LineObs>()
            var minXNorm = 1e9
            var maxXNorm = -1e9
            var minYNorm = 1e9
            var maxYNorm = -1e9

            for (cnt in contours) {
                val rect = Imgproc.boundingRect(cnt)
                val x = rect.x
                val y = rect.y
                val cw = rect.width
                val ch = rect.height
                // 严苛单行约束：宽 >= 22% 页宽、高 <= 5.5% 页高、宽高比 >= 5.0（彻底拦住多行段落块）
                if (cw < sw * 0.22 || ch > sh * 0.055 || ch < 1 || cw < ch * 5.0) continue

                val lineMask = Mat.zeros(ch, cw, CvType.CV_8UC1)
                val shiftedPts = cnt.toArray().map { Point(it.x - x, it.y - y) }.toTypedArray()
                val shiftedCnt = MatOfPoint(*shiftedPts)
                val roiBin = bin.submat(y, y + ch, x, x + cw)
                val roiFg = Mat()
                try {
                    Imgproc.drawContours(lineMask, listOf(shiftedCnt), -1, Scalar(255.0), -1)
                    Core.bitwise_and(roiBin, lineMask, roiFg)

                    val fgBytes = ByteArray(cw * ch)
                    roiFg.get(0, 0, fgBytes)

                    val xsObs = ArrayList<Double>()
                    val ysObs = ArrayList<Double>()
                    val step = max(8, cw / 32)
                    var col = 0
                    while (col <= cw - step) {
                        val ysSlice = ArrayList<Int>()
                        for (ry in 0 until ch) {
                            val rowOff = ry * cw
                            for (rx in col until col + step) {
                                if ((fgBytes[rowOff + rx].toInt() and 0xFF) > 0) {
                                    ysSlice.add(ry)
                                }
                            }
                        }
                        if (ysSlice.size >= 2) {
                            ysSlice.sort()
                            xsObs.add(x + col + step * 0.5)
                            ysObs.add(y + ysSlice[ysSlice.size / 2].toDouble())
                        }
                        col += step
                    }

                    if (xsObs.size < 8) continue
                    val xnObs = DoubleArray(xsObs.size) { i -> (xsObs[i] / sw) * 2.0 - 1.0 }
                    val yObsArr = DoubleArray(ysObs.size) { i -> ysObs[i] }

                    // 单行二次曲线残差初筛，剔除非文本图形或异常噪块
                    val coeffs = fitPolynomialRidge(xnObs, yObsArr, 2) ?: continue
                    val resids = DoubleArray(xnObs.size) { i ->
                        abs(yObsArr[i] - evalPoly(coeffs, xnObs[i]))
                    }.apply { sort() }
                    val medResid = resids[resids.size / 2]
                    if (medResid > max(2.2, ch * 0.20)) continue

                    val sortedY = yObsArr.sortedArray()
                    val yMed = sortedY[sortedY.size / 2]
                    val ynVal = (yMed / sh) * 2.0 - 1.0
                    val isRule = (ch <= sh * 0.012) && (cw >= sw * 0.30)
                    val spanRatio = cw.toDouble() / sw.toDouble()
                    val lineW = (if (isRule) 2.5 else 1.0) * (0.5 + spanRatio)
                    lineObsList.add(LineObs(xnObs, ynVal, yObsArr, lineW))

                    minXNorm = min(minXNorm, xsObs.first() / sw)
                    maxXNorm = max(maxXNorm, xsObs.last() / sw)
                    minYNorm = min(minYNorm, ynVal)
                    maxYNorm = max(maxYNorm, ynVal)
                } finally {
                    lineMask.release()
                    shiftedCnt.release()
                    roiBin.release()
                    roiFg.release()
                }
            }

            // 覆盖度检查：至少 3 条有效行、横向跨度 >= 45% 页宽、纵向跨度 >= 15% 页高（yn 跨度 >= 0.30）
            if (lineObsList.size < 3) return null
            if ((maxXNorm - minXNorm) < 0.45 || (maxYNorm - minYNorm) < 0.30) return null

            // 6 项全局 2D 基函数 [x, x^2, xy, x^3, x^2 y, x y^2]（不含纯 y 项，绝不扭曲行距）
            fun evalBasis(xn: Double, yn: Double, out: DoubleArray) {
                val x2 = xn * xn
                out[0] = xn
                out[1] = x2
                out[2] = xn * yn
                out[3] = x2 * xn
                out[4] = x2 * yn
                out[5] = xn * yn * yn
            }

            val totalPts = lineObsList.sumOf { it.xn.size }
            val designX = Array(totalPts) { DoubleArray(6) }
            val targetY = DoubleArray(totalPts)
            val baseW = DoubleArray(totalPts)

            var rowPtr = 0
            val tmpPhi = DoubleArray(6)
            for (line in lineObsList) {
                val m = line.xn.size
                val phiBar = DoubleArray(6)
                var yBar = 0.0
                for (i in 0 until m) {
                    evalBasis(line.xn[i], line.yn, tmpPhi)
                    for (k in 0 until 6) phiBar[k] += tmpPhi[k]
                    yBar += line.ys[i]
                }
                for (k in 0 until 6) phiBar[k] /= m.toDouble()
                yBar /= m.toDouble()

                val ptW = line.weight / m.toDouble()
                for (i in 0 until m) {
                    evalBasis(line.xn[i], line.yn, tmpPhi)
                    val dst = designX[rowPtr]
                    for (k in 0 until 6) dst[k] = tmpPhi[k] - phiBar[k]
                    targetY[rowPtr] = line.ys[i] - yBar
                    baseW[rowPtr] = ptW
                    rowPtr++
                }
            }

            val ridgeDiag = doubleArrayOf(1e-3, 2e-3, 4e-3, 8e-3, 1.2e-2, 1.2e-2)
            var wVec = DoubleArray(6)
            val huberDelta = 1.8

            // 4 轮 Huber IRLS 鲁棒拟合，自动压制个别异常行
            for (iter in 0 until 4) {
                val aMat = Array(6) { DoubleArray(6) }
                val bVec = DoubleArray(6)
                for (i in 0 until totalPts) {
                    val xi = designX[i]
                    val wi = if (iter == 0) {
                        baseW[i]
                    } else {
                        var pred = 0.0
                        for (k in 0 until 6) pred += xi[k] * wVec[k]
                        val r = abs(targetY[i] - pred)
                        val huber = if (r <= huberDelta) 1.0 else huberDelta / max(r, 1e-6)
                        baseW[i] * huber
                    }
                    val yi = targetY[i]
                    for (r in 0 until 6) {
                        val wXr = wi * xi[r]
                        bVec[r] += wXr * yi
                        for (c in r until 6) {
                            aMat[r][c] += wXr * xi[c]
                        }
                    }
                }
                for (r in 0 until 6) {
                    for (c in 0 until r) aMat[r][c] = aMat[c][r]
                    aMat[r][r] += ridgeDiag[r]
                }
                val sol = solveLinearSystem(aMat, bVec) ?: return null
                wVec = sol
            }

            // 计算拟合前后加权 RMS 真实拉直收益
            var sumW = 0.0
            var sqBefore = 0.0
            var sqAfter = 0.0
            for (i in 0 until totalPts) {
                val xi = designX[i]
                var pred = 0.0
                for (k in 0 until 6) pred += xi[k] * wVec[k]
                val y0 = targetY[i]
                val y1 = y0 - pred
                val wi = baseW[i]
                sumW += wi
                sqBefore += wi * y0 * y0
                sqAfter += wi * y1 * y1
            }
            if (sumW <= 1e-9) return null
            val rmsBefore = sqrt(sqBefore / sumW)
            val rmsAfter = sqrt(sqAfter / sumW)
            if (rmsAfter > rmsBefore * 0.72 || (rmsBefore - rmsAfter) < 0.55) return null

            // 生成 32x32 光滑位移网格（对空白区锁定 yn in [minYNorm, maxYNorm] 防外推飞逸）
            val nRows = 32
            val nCols = 32
            val gridDy = FloatArray(nRows * nCols)
            var sumDy = 0.0
            for (r in 0 until nRows) {
                val ynRaw = (r.toDouble() / (nRows - 1)) * 2.0 - 1.0
                val ynClamped = ynRaw.coerceIn(minYNorm, maxYNorm)
                val rowOff = r * nCols
                for (c in 0 until nCols) {
                    val xn = (c.toDouble() / (nCols - 1)) * 2.0 - 1.0
                    evalBasis(xn, ynClamped, tmpPhi)
                    var dySmall = 0.0
                    for (k in 0 until 6) dySmall += tmpPhi[k] * wVec[k]
                    val dyFull = dySmall / scale
                    gridDy[rowOff + c] = dyFull.toFloat()
                    sumDy += dyFull
                }
            }
            val meanDy = (sumDy / (nRows * nCols)).toFloat()
            var globalMaxAbs = 0f
            for (i in gridDy.indices) {
                val v = gridDy[i] - meanDy
                gridDy[i] = v
                globalMaxAbs = max(globalMaxAbs, abs(v))
            }

            // 硬位移与雅可比安全护栏：杜绝平纸重采样与任何肉眼可见的局部拉伸/歪斜
            if (globalMaxAbs < 2.2f || globalMaxAbs > h * 0.045f) return null

            val cellDy = h.toFloat() / (nRows - 1)
            val cellDx = w.toFloat() / (nCols - 1)
            var maxVertStretch = 0f
            var maxHorizSlope = 0f
            for (r in 0 until nRows) {
                val rowOff = r * nCols
                for (c in 0 until nCols) {
                    if (r + 1 < nRows) {
                        val d = abs(gridDy[(r + 1) * nCols + c] - gridDy[rowOff + c]) / cellDy
                        maxVertStretch = max(maxVertStretch, d)
                    }
                    if (c + 1 < nCols) {
                        val d = abs(gridDy[rowOff + c + 1] - gridDy[rowOff + c]) / cellDx
                        maxHorizSlope = max(maxHorizSlope, d)
                    }
                }
            }
            if (maxVertStretch > 0.045f || maxHorizSlope > 0.075f) return null

            // 精确 align_corners 双线性插值生成全图 mapX / mapY（零三次过冲！）
            val mapX = Mat(h, w, CvType.CV_32FC1)
            val mapY = Mat(h, w, CvType.CV_32FC1)
            val mxArr = FloatArray(w * h)
            val myArr = FloatArray(w * h)
            val rowScale = (nRows - 1).toFloat() / max(1, h - 1).toFloat()
            val colScale = (nCols - 1).toFloat() / max(1, w - 1).toFloat()

            for (y in 0 until h) {
                val fy = y * rowScale
                val y0 = fy.toInt().coerceIn(0, nRows - 2)
                val y1 = y0 + 1
                val wy = fy - y0
                val gRow0 = y0 * nCols
                val gRow1 = y1 * nCols
                val outRow = y * w
                for (x in 0 until w) {
                    val fx = x * colScale
                    val x0 = fx.toInt().coerceIn(0, nCols - 2)
                    val x1 = x0 + 1
                    val wx = fx - x0
                    val dy = gridDy[gRow0 + x0] * (1f - wx) * (1f - wy) +
                        gridDy[gRow0 + x1] * wx * (1f - wy) +
                        gridDy[gRow1 + x0] * (1f - wx) * wy +
                        gridDy[gRow1 + x1] * wx * wy
                    mxArr[outRow + x] = x.toFloat()
                    myArr[outRow + x] = (y + dy).coerceIn(0f, (h - 1).toFloat())
                }
            }
            mapX.put(0, 0, mxArr)
            mapY.put(0, 0, myArr)
            val out = Mat()
            try {
                Imgproc.remap(bgr, out, mapX, mapY, Imgproc.INTER_CUBIC, Core.BORDER_REPLICATE)
                return out
            } catch (e: Exception) {
                out.release()
                throw e
            } finally {
                mapX.release()
                mapY.release()
            }
        } finally {
            small.release()
            gray.release()
            bin.release()
            horiz.release()
            hierarchy.release()
            kernel.release()
            contours.forEach { it.release() }
        }
    }

    /**
     * 列主元高斯消元求解小型稠密线性方程组 A * x = b。
     */
    private fun solveLinearSystem(a: Array<DoubleArray>, b: DoubleArray): DoubleArray? {
        val m = b.size
        for (col in 0 until m) {
            var pivot = col
            for (r in col + 1 until m) {
                if (abs(a[r][col]) > abs(a[pivot][col])) pivot = r
            }
            if (abs(a[pivot][col]) < 1e-9) return null
            if (pivot != col) {
                val tmpRow = a[col]; a[col] = a[pivot]; a[pivot] = tmpRow
                val tmpB = b[col]; b[col] = b[pivot]; b[pivot] = tmpB
            }
            val div = a[col][col]
            for (c in col until m) a[col][c] /= div
            b[col] /= div
            for (r in 0 until m) {
                if (r == col) continue
                val f = a[r][col]
                for (c in col until m) a[r][c] -= f * a[col][c]
                b[r] -= f * b[col]
            }
        }
        return b
    }

    /**
     * 带微量岭正则的最小二乘多项式拟合（解 (deg+1)x(deg+1) 正规方程，稳定且无外部依赖）。
     */
    private fun fitPolynomialRidge(xs: DoubleArray, ys: DoubleArray, deg: Int): DoubleArray? {
        val m = deg + 1
        val a = Array(m) { DoubleArray(m) }
        val b = DoubleArray(m)
        for (i in xs.indices) {
            val x = xs[i]
            val y = ys[i]
            val pows = DoubleArray(2 * deg + 1)
            pows[0] = 1.0
            for (p in 1 until pows.size) pows[p] = pows[p - 1] * x
            for (r in 0 until m) {
                b[r] += pows[r] * y
                for (c in 0 until m) {
                    a[r][c] += pows[r + c]
                }
            }
        }
        // 微量岭正则防病态矩阵
        for (d in 1 until m) a[d][d] += 1e-4

        // 列主元高斯消元
        for (col in 0 until m) {
            var pivot = col
            for (r in col + 1 until m) {
                if (abs(a[r][col]) > abs(a[pivot][col])) pivot = r
            }
            if (abs(a[pivot][col]) < 1e-9) return null
            if (pivot != col) {
                val tmpRow = a[col]; a[col] = a[pivot]; a[pivot] = tmpRow
                val tmpB = b[col]; b[col] = b[pivot]; b[pivot] = tmpB
            }
            val div = a[col][col]
            for (c in col until m) a[col][c] /= div
            b[col] /= div
            for (r in 0 until m) {
                if (r == col) continue
                val f = a[r][col]
                for (c in col until m) a[r][c] -= f * a[col][c]
                b[r] -= f * b[col]
            }
        }
        return b
    }

    private fun evalPoly(coeffs: DoubleArray, x: Double): Double {
        var res = 0.0
        var xp = 1.0
        for (c in coeffs) {
            res += c * xp
            xp *= x
        }
        return res
    }

    /**
     * 标准 A4 成品画布自动排版（v1.5 升级智能版心裁白，对齐全能扫描王饱满字号观感）：
     * - 检测真实印刷内容外接框，适度收窄多余大白边（最大放大倍率安全封顶 1.15x，绝不撑爆短纸条）；
     * - 居中排入标准 A4 210:297（或横版 297:210）纯白画布，四周留出统一优雅的 ~5.5% 打印呼吸边距。
     */
    private fun frameDocumentOutput(bgr: Mat, aspectMode: AspectMode): Mat {
        val w = bgr.cols()
        val h = bgr.rows()
        if (aspectMode == AspectMode.AUTO || aspectMode == AspectMode.FREE) {
            val pad = max(14, (min(w, h) * 0.014).roundToInt())
            val out = Mat()
            Core.copyMakeBorder(bgr, out, pad, pad, pad, pad, Core.BORDER_CONSTANT, Scalar(255.0, 255.0, 255.0))
            return out
        }

        // 智能探测内容外接边界，避免原纸多余大白边 + A4 二次留白导致文字整体偏小一圈
        val cropped = trimExcessWhiteMargin(bgr)
        val cw = cropped.cols()
        val ch = cropped.rows()

        val isLandscape = when (aspectMode) {
            AspectMode.A4_LANDSCAPE -> true
            AspectMode.A4_PORTRAIT -> false
            else -> w > h * 1.08
        }
        val canvasW = if (isLandscape) 2716 else 1920
        val canvasH = if (isLandscape) 1920 else 2716
        // 紧致优雅的打印级边距（左右 ~5.2%，上下 ~4.6%，内容饱满占据 ~89% 宽，对齐全能扫描王！）
        val marginX = (canvasW * 0.052).roundToInt()
        val marginY = (canvasH * 0.046).roundToInt()
        val availW = canvasW - marginX * 2
        val availH = canvasH - marginY * 2

        val fitScale = min(availW.toDouble() / cw.toDouble(), availH.toDouble() / ch.toDouble())
        val drawW = max(1, (cw * fitScale).roundToInt())
        val drawH = max(1, (ch * fitScale).roundToInt())

        val resized = Mat()
        val canvas = Mat(canvasH, canvasW, CvType.CV_8UC3, Scalar(255.0, 255.0, 255.0))
        try {
            val interp = if (fitScale < 1.0) Imgproc.INTER_AREA else Imgproc.INTER_CUBIC
            Imgproc.resize(cropped, resized, Size(drawW.toDouble(), drawH.toDouble()), 0.0, 0.0, interp)
            val x0 = (canvasW - drawW) / 2
            val y0 = (canvasH - drawH) / 2
            val roi = canvas.submat(y0, y0 + drawH, x0, x0 + drawW)
            resized.copyTo(roi)
            roi.release()
            return canvas
        } catch (e: Exception) {
            canvas.release()
            throw e
        } finally {
            resized.release()
            if (cropped !== bgr) cropped.release()
        }
    }

    /**
     * 温和收窄多余外围纯白边：保留骑缝章/印章完整像素，且单边最多裁掉 8%（防短通知条被过度放大）。
     */
    private fun trimExcessWhiteMargin(bgr: Mat): Mat {
        val w = bgr.cols()
        val h = bgr.rows()
        val gray = Mat()
        val nonWhite = Mat()
        val cleaned = Mat()
        val openK = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0))
        try {
            Imgproc.cvtColor(bgr, gray, Imgproc.COLOR_BGR2GRAY)
            Imgproc.threshold(gray, nonWhite, 238.0, 255.0, Imgproc.THRESH_BINARY_INV)
            // 过滤 1~2px 孤立点防误判边界
            Imgproc.morphologyEx(nonWhite, cleaned, Imgproc.MORPH_OPEN, openK)
            val pts = Mat()
            Core.findNonZero(cleaned, pts)
            if (pts.empty()) {
                pts.release()
                return bgr
            }
            val box = Imgproc.boundingRect(pts)
            pts.release()
            // 内容块太小（如短便签）时不做激进裁剪
            if (box.width < w * 0.45 || box.height < h * 0.35) return bgr

            val maxTrimX = (w * 0.085).roundToInt()
            val maxTrimY = (h * 0.085).roundToInt()
            val pad = max(8, (min(w, h) * 0.008).roundToInt())

            val x0 = min(maxTrimX, max(0, box.x - pad))
            val y0 = min(maxTrimY, max(0, box.y - pad))
            val x1 = max(w - maxTrimX, min(w, box.x + box.width + pad))
            val y1 = max(h - maxTrimY, min(h, box.y + box.height + pad))
            if (x1 - x0 < w * 0.75 || y1 - y0 < h * 0.75) return bgr
            return bgr.submat(y0, y1, x0, x1).clone()
        } finally {
            gray.release()
            nonWhite.release()
            cleaned.release()
            openK.release()
        }
    }

    /**
     * 6 大原生 PDF 级扫描光学增强模式（v1.1 全面重做）：
     * - 彻底去除破坏细小英文字母的 bilateralFilter 模糊与生硬二值化混合
     * - 保持 100% 原始文字笔画精细度与抗锯齿，同时纸底雪白如原生 PDF、彩章/Logo 鲜亮通透
     */
    private fun enhanceDocumentMat(warpedBgr: Mat, opts: EnhanceOptions): Mat {
        val mode = opts.mode
        if (mode == ScanFilterMode.ORIGINAL) {
            val toned = applyToneAdjust(warpedBgr, opts.brightness, opts.contrast)
            return try {
                gentleTextClarify(toned, opts.sharpness * 0.25f)
            } finally {
                toned.release()
            }
        }

        // 1. 三通道物理光照场除法归一化：无损剥离手机阴影、折痕灰暗与纸张泛黄（零模糊文字！）
        val norm = illuminationNormalize(warpedBgr, opts.shadowRemoval)
        try {
            var clarifyScale = 0.55f
            val coreOut: Mat = when (mode) {
                ScanFilterMode.BW_CRISP -> {
                    clarifyScale = 0.35f
                    val gray = Mat()
                    val bw = Mat()
                    val bwBgr = Mat()
                    try {
                        Imgproc.cvtColor(norm, gray, Imgproc.COLOR_BGR2GRAY)
                        softSauvolaBw(gray, bw, opts.contrast, opts.brightness)
                        Imgproc.cvtColor(bw, bwBgr, Imgproc.COLOR_GRAY2BGR)
                        bwBgr.clone()
                    } finally {
                        gray.release()
                        bw.release()
                        bwBgr.release()
                    }
                }

                ScanFilterMode.BW_STAMP -> {
                    clarifyScale = 0.45f
                    val gray = Mat()
                    val bw = Mat()
                    val bwBgr = Mat()
                    val stampBoosted = Mat()
                    val blended = Mat()
                    try {
                        Imgproc.cvtColor(norm, gray, Imgproc.COLOR_BGR2GRAY)
                        softSauvolaBw(gray, bw, opts.contrast, opts.brightness)
                        Imgproc.cvtColor(bw, bwBgr, Imgproc.COLOR_GRAY2BGR)

                        val redMask = computeColorInkMask(norm, redOnly = true)
                        boostColorSaturation(norm, stampBoosted, redMask, max(0.8f, opts.stampBoost * 1.2f))
                        alphaBlendBgr(bwBgr, stampBoosted, redMask, blended)
                        blended.clone()
                    } finally {
                        gray.release()
                        bw.release()
                        bwBgr.release()
                        stampBoosted.release()
                        blended.release()
                    }
                }

                ScanFilterMode.INK_SAVE -> {
                    clarifyScale = 0.40f
                    val gray = Mat()
                    val outGray = Mat()
                    val outBgr = Mat()
                    try {
                        Imgproc.cvtColor(norm, gray, Imgproc.COLOR_BGR2GRAY)
                        applyInkSaveGray(gray, outGray)
                        Imgproc.cvtColor(outGray, outBgr, Imgproc.COLOR_GRAY2BGR)
                        applyToneAdjust(outBgr, opts.brightness, opts.contrast)
                    } finally {
                        gray.release()
                        outGray.release()
                        outBgr.release()
                    }
                }

                ScanFilterMode.MAGIC_COLOR -> {
                    clarifyScale = 0.50f
                    val magic = applyNativePdfEnhance(norm, opts, preserveAllColor = true)
                    try {
                        applyToneAdjust(magic, opts.brightness, opts.contrast)
                    } finally {
                        magic.release()
                    }
                }

                ScanFilterMode.SUPER_HD, ScanFilterMode.ORIGINAL -> {
                    clarifyScale = 0.60f
                    val hd = applyNativePdfEnhance(norm, opts, preserveAllColor = false)
                    try {
                        applyToneAdjust(hd, opts.brightness, opts.contrast)
                    } finally {
                        hd.release()
                    }
                }
            }

            // 2. 贴边黑角净化 + 纸底孤立噪点净化 -> 先排版到目标 254 DPI A4 像素网格 -> 最后做原生分辨率微距提锐（杜绝缩放二次揉糊！）
            cleanBorderArtifacts(coreOut)
            cleanDocumentSpeckles(coreOut)
            val framed = frameDocumentOutput(coreOut, opts.aspectMode)
            coreOut.release()
            return try {
                gentleTextClarify(framed, opts.sharpness * clarifyScale)
            } finally {
                framed.release()
            }
        } finally {
            norm.release()
        }
    }

    /**
     * 纸底孤立噪点 / 纸纤维黑点 / 低梯度模糊灰斑自动清除（精准保护句号、i 点、底部细账号与彩色印章）：
     * - 用面积 >= 10px 且深暗的真实笔画作为文字锚点并轻度膨胀，紧邻文字的标点符号（.,i,j）100% 豁免；
     * - 远离文字的孤立小黑点、以及既浅又无锐利梯度的模糊纸面污斑直接漂白为纯白 255；
     * - 彩色 Logo / 公章 / 骑缝章按色度 100% 豁免保护。
     */
    private fun cleanDocumentSpeckles(bgr: Mat) {
        val w = bgr.cols()
        val h = bgr.rows()
        val n = w * h
        if (w < 200 || h < 200) return

        val gray = Mat()
        val darkMask = Mat()
        val labels = Mat()
        val stats = Mat()
        val centroids = Mat()
        val anchorMask = Mat.zeros(h, w, CvType.CV_8UC1)
        val nearTextMask = Mat()
        val gx = Mat()
        val gy = Mat()
        val gradMag = Mat()

        try {
            Imgproc.cvtColor(bgr, gray, Imgproc.COLOR_BGR2GRAY)
            Imgproc.threshold(gray, darkMask, 236.0, 255.0, Imgproc.THRESH_BINARY_INV)
            val numLabels = Imgproc.connectedComponentsWithStats(darkMask, labels, stats, centroids, 8, CvType.CV_32S)
            if (numLabels <= 1) return

            val lblArr = IntArray(n)
            labels.get(0, 0, lblArr)
            val grayBytes = ByteArray(n)
            gray.get(0, 0, grayBytes)
            val bgrBytes = ByteArray(n * 3)
            bgr.get(0, 0, bgrBytes)

            Imgproc.Sobel(gray, gx, CvType.CV_32F, 1, 0, 3)
            Imgproc.Sobel(gray, gy, CvType.CV_32F, 0, 1, 3)
            Core.magnitude(gx, gy, gradMag)
            val gradArr = FloatArray(n)
            gradMag.get(0, 0, gradArr)

            // 统计每个连通域的 minGray、sumGray、maxGrad、colorCount
            val minG = IntArray(numLabels) { 255 }
            val sumG = LongArray(numLabels)
            val maxGrad = FloatArray(numLabels)
            val colorCnt = IntArray(numLabels)
            val pxCnt = IntArray(numLabels)

            var pIdx = 0
            for (i in 0 until n) {
                val l = lblArr[i]
                if (l > 0) {
                    val gv = grayBytes[i].toInt() and 0xFF
                    if (gv < minG[l]) minG[l] = gv
                    sumG[l] += gv
                    val gr = gradArr[i]
                    if (gr > maxGrad[l]) maxGrad[l] = gr
                    pxCnt[l]++
                    val b = bgrBytes[pIdx].toInt() and 0xFF
                    val g = bgrBytes[pIdx + 1].toInt() and 0xFF
                    val r = bgrBytes[pIdx + 2].toInt() and 0xFF
                    if (max(r, max(g, b)) - min(r, min(g, b)) >= 28) colorCnt[l]++
                }
                pIdx += 3
            }

            // 建立真实有效文字笔画锚点（供判断标点符号/i点是否在文字紧邻处）
            val isAnchor = BooleanArray(numLabels)
            for (l in 1 until numLabels) {
                if (pxCnt[l] >= 10 && minG[l] < 175) isAnchor[l] = true
            }
            val anchorBytes = ByteArray(n)
            for (i in 0 until n) {
                val l = lblArr[i]
                if (l > 0 && isAnchor[l]) anchorBytes[i] = 255.toByte()
            }
            anchorMask.put(0, 0, anchorBytes)
            val rad = max(11, (w * 0.018).roundToInt() or 1)
            val kNear = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(rad.toDouble(), rad.toDouble()))
            try {
                Imgproc.dilate(anchorMask, nearTextMask, kNear)
            } finally {
                kNear.release()
            }
            val nearBytes = ByteArray(n)
            nearTextMask.get(0, 0, nearBytes)

            val touchesNear = BooleanArray(numLabels)
            for (i in 0 until n) {
                val l = lblArr[i]
                if (l > 0 && !touchesNear[l] && (nearBytes[i].toInt() and 0xFF) > 0) {
                    touchesNear[l] = true
                }
            }

            val toClean = BooleanArray(numLabels)
            var anyClean = false
            val maxSpeckleArea = max(65, (w * h * 0.00012).roundToInt())
            val maxSpeckleDim = max(26, (w * 0.032).roundToInt())

            for (l in 1 until numLabels) {
                val area = pxCnt[l]
                if (area <= 0 || area > w * h * 0.02) continue
                // 彩色印章/Logo 100% 豁免保护
                if (colorCnt[l].toFloat() / area.toFloat() >= 0.14f) continue

                val cw = stats.get(l, Imgproc.CC_STAT_WIDTH)[0].toInt()
                val ch = stats.get(l, Imgproc.CC_STAT_HEIGHT)[0].toInt()
                val meanG = sumG[l].toFloat() / area.toFloat()
                val near = touchesNear[l]

                val isIsolatedSpeckle = !near && area <= maxSpeckleArea && max(cw, ch) <= maxSpeckleDim
                val isBlurryGrayBlotch = minG[l] > 142 && meanG > 190f && maxGrad[l] < 92f
                val isFaintIsolated = !near && meanG > 178f && minG[l] > 110

                if (isIsolatedSpeckle || isBlurryGrayBlotch || isFaintIsolated) {
                    toClean[l] = true
                    anyClean = true
                }
            }

            if (!anyClean) return

            val cleanBytes = ByteArray(n)
            for (i in 0 until n) {
                val l = lblArr[i]
                if (l > 0 && toClean[l]) cleanBytes[i] = 255.toByte()
            }
            val cleanMat = Mat(h, w, CvType.CV_8UC1)
            val kDil = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(3.0, 3.0))
            try {
                cleanMat.put(0, 0, cleanBytes)
                Imgproc.dilate(cleanMat, cleanMat, kDil)
                bgr.setTo(Scalar(255.0, 255.0, 255.0), cleanMat)
            } finally {
                cleanMat.release()
                kDil.release()
            }
        } finally {
            gray.release()
            darkMask.release()
            labels.release()
            stats.release()
            centroids.release()
            anchorMask.release()
            nearTextMask.release()
            gx.release()
            gy.release()
            gradMag.release()
        }
    }

    /**
     * 核心「原生 PDF 级」滞后双门限文字保护 + 浅灰行自适应提浓 + 无缝全彩保鲜（v1.5 升级）：
     * 1. 空白纸底区保持严格死区 (11.0)，左上角强阴影 100% 漂白为 255 零灰雾；
     * 2. 文字/细横线连通域保护区（种子 dip>=9.0 经 3x3 膨胀覆盖 1px 抗锯齿边缘）死区降至 2.0，零断笔；
     * 3. 通过局部墨迹峰值场 localMaxDip 自动识别偏淡浅灰文字行（如底部账号/淡灰副标题），动态收紧 decay
     *    强力提浓而不加粗深黑正文；
     * 4. Lab 空间无缝保色，红章/橙红 Logo/蓝签饱满鲜亮。
     */
    private fun applyNativePdfEnhance(
        normBgr: Mat,
        opts: EnhanceOptions,
        preserveAllColor: Boolean
    ): Mat {
        val w = normBgr.cols()
        val h = normBgr.rows()
        val n = w * h
        val lab = Mat()
        val lChan = Mat(h, w, CvType.CV_8UC1)
        val lSmall = Mat()
        val lBgSmall = Mat()
        val lBgFull = Mat()
        val dipU8Mat = Mat(h, w, CvType.CV_8UC1)
        val seedMask = Mat(h, w, CvType.CV_8UC1)
        val inkZoneMask = Mat()
        val dipSmall = Mat()
        val lMaxSmall = Mat()
        val lMaxFull = Mat()
        val out = Mat()
        try {
            Imgproc.cvtColor(normBgr, lab, Imgproc.COLOR_BGR2Lab)
            val bytes = ByteArray(n * 3)
            lab.get(0, 0, bytes)

            val workBytes = ByteArray(n)
            var idx = 0
            for (i in 0 until n) {
                workBytes[i] = bytes[idx]
                idx += 3
            }
            lChan.put(0, 0, workBytes)

            // 1. 估算紧致局部纸底包络 L_local_bg
            val lw = min(w, 640)
            val lh = max(16, (h.toDouble() * lw / w).roundToInt())
            val kl = max(15, (lw * 0.026).roundToInt() or 1)
            val kBg = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(kl.toDouble(), kl.toDouble()))
            try {
                Imgproc.resize(lChan, lSmall, Size(lw.toDouble(), lh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
                Imgproc.morphologyEx(lSmall, lBgSmall, Imgproc.MORPH_CLOSE, kBg)
                Imgproc.GaussianBlur(lBgSmall, lBgSmall, Size(kl.toDouble(), kl.toDouble()), 0.0)
                Imgproc.resize(lBgSmall, lBgFull, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
            } finally {
                kBg.release()
            }

            // 2. 用 OpenCV 原生饱和减法直接生成 CV_8UC1 墨迹深度图 dip = max(0, L_bg - L)（零 FloatArray！）
            Core.subtract(lBgFull, lChan, dipU8Mat)
            Imgproc.threshold(dipU8Mat, seedMask, 12.0, 255.0, Imgproc.THRESH_BINARY)
            val kZone = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0))
            try {
                Imgproc.dilate(seedMask, inkZoneMask, kZone)
            } finally {
                kZone.release()
            }
            val inkZoneBytes = ByteArray(n)
            inkZoneMask.get(0, 0, inkZoneBytes)

            // 提前释放不再使用的背景/掩码 Mat
            lChan.release()
            lSmall.release()
            lBgSmall.release()
            lBgFull.release()
            seedMask.release()
            inkZoneMask.release()

            // 3. 估算局部行级墨迹峰值场 localMaxDip（CV_8UC1，仅 1 字节/像素）
            val kRowW = max(17, (lw * 0.04).roundToInt() or 1)
            val kRowH = max(7, (kRowW / 2) or 1)
            val kRow = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(kRowW.toDouble(), kRowH.toDouble()))
            try {
                Imgproc.resize(dipU8Mat, dipSmall, Size(lw.toDouble(), lh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
                Imgproc.dilate(dipSmall, lMaxSmall, kRow)
                Imgproc.GaussianBlur(lMaxSmall, lMaxSmall, Size(11.0, 11.0), 0.0)
                Imgproc.resize(lMaxSmall, lMaxFull, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
            } finally {
                kRow.release()
            }
            val localMaxBytes = ByteArray(n)
            lMaxFull.get(0, 0, localMaxBytes)
            dipSmall.release()
            lMaxSmall.release()
            lMaxFull.release()

            // 4. v1.8.1 低内存原生光学反模糊重建：
            //    (a) 在 720px 工作尺度计算平滑失焦权重场 blurW 并上采样为 CV_8UC1（内存降低 44x！）
            val blurWBytes = ByteArray(n)
            val bwW = min(w, 720)
            val bwH = max(16, (h.toDouble() * bwW / w).roundToInt())
            val bwN = bwW * bwH
            val dipBwU8 = Mat()
            val dipBwF = Mat()
            val gx = Mat()
            val gy = Mat()
            val gradBw = Mat()
            val peakBw = Mat()
            val gradCharBw = Mat()
            val blurSmallF = Mat(bwH, bwW, CvType.CV_32FC1)
            val blurSmallSmooth = Mat()
            val blurSmallU8 = Mat()
            val blurFullU8 = Mat()
            val kChar = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(9.0, 9.0))
            try {
                Imgproc.resize(dipU8Mat, dipBwU8, Size(bwW.toDouble(), bwH.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
                dipBwU8.convertTo(dipBwF, CvType.CV_32FC1)
                Imgproc.Sobel(dipBwF, gx, CvType.CV_32F, 1, 0, 3)
                Imgproc.Sobel(dipBwF, gy, CvType.CV_32F, 0, 1, 3)
                Core.magnitude(gx, gy, gradBw)
                Imgproc.dilate(dipBwF, peakBw, kChar)
                Imgproc.dilate(gradBw, gradCharBw, kChar)

                val peakBwArr = FloatArray(bwN)
                val gradBwArr = FloatArray(bwN)
                val blurBwArr = FloatArray(bwN)
                peakBw.get(0, 0, peakBwArr)
                gradCharBw.get(0, 0, gradBwArr)
                for (i in 0 until bwN) {
                    val sharpRatio = (gradBwArr[i] * 0.25f) / max(peakBwArr[i], 22f)
                    blurBwArr[i] = ((0.72f - sharpRatio) / 0.28f).coerceIn(0f, 1f)
                }
                blurSmallF.put(0, 0, blurBwArr)
                Imgproc.GaussianBlur(blurSmallF, blurSmallSmooth, Size(0.0, 0.0), 5.0, 5.0, Core.BORDER_REPLICATE)
                blurSmallSmooth.convertTo(blurSmallU8, CvType.CV_8UC1, 255.0)
                Imgproc.resize(blurSmallU8, blurFullU8, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
                blurFullU8.get(0, 0, blurWBytes)
            } finally {
                dipBwU8.release()
                dipBwF.release()
                gx.release()
                gy.release()
                gradBw.release()
                peakBw.release()
                gradCharBw.release()
                blurSmallF.release()
                blurSmallSmooth.release()
                blurSmallU8.release()
                blurFullU8.release()
            }

            //    (b) 纯 OpenCV 原生 C++ 非负阻尼 Richardson-Lucy 墨迹反卷积（Java 堆 0 个 FloatArray！）
            val dipSharpBytes = ByteArray(n)
            val charPeakBytes = ByteArray(n)
            val rlSigma = max(0.85, 1.15 * (min(w, h).toDouble() / 1754.0))
            val dipRlU8 = deconvolveInkDipMat(dipU8Mat, rlSigma, iters = 3)
            val dipSharpMat = Mat(h, w, CvType.CV_8UC1)
            val peakSharpMat = Mat()
            try {
                dipU8Mat.get(0, 0, workBytes) // 原 dipRaw
                dipRlU8.get(0, 0, dipSharpBytes) // 暂存 dipRl
                for (i in 0 until n) {
                    val rawV = (workBytes[i].toInt() and 0xFF).toFloat()
                    val rlV = (dipSharpBytes[i].toInt() and 0xFF).toFloat()
                    val bw = (blurWBytes[i].toInt() and 0xFF) / 255f
                    val rlMix = 0.20f + 0.75f * bw
                    dipSharpBytes[i] = (rawV * (1f - rlMix) + rlV * rlMix).roundToInt().coerceIn(0, 255).toByte()
                }
                dipSharpMat.put(0, 0, dipSharpBytes)
                Imgproc.dilate(dipSharpMat, peakSharpMat, kChar)
                peakSharpMat.get(0, 0, charPeakBytes)
            } finally {
                dipRlU8.release()
                dipSharpMat.release()
                peakSharpMat.release()
                kChar.release()
                dipU8Mat.release()
            }

            // 5. 纤细激光印刷体曲线：清晰区沿用纤细指数曲线；失焦发虚区切入高起跳点 S 曲线，剥除灰晕并压实笔划核心！
            val baseDecay = if (preserveAllColor) 72.0 else 68.0
            val faintBoostSpan = if (preserveAllColor) 22.0 else 26.0
            val boost = opts.stampBoost.coerceIn(0f, 1.5f)

            idx = 0
            for (i in 0 until n) {
                val lIn = (bytes[idx].toInt() and 0xFF).toFloat()
                val aOff = (bytes[idx + 1].toInt() and 0xFF) - 128f
                val bOff = (bytes[idx + 2].toInt() and 0xFF) - 128f

                val dip = (dipSharpBytes[i].toInt() and 0xFF).toFloat()
                val lMax = (localMaxBytes[i].toInt() and 0xFF).toFloat()
                val bw = (blurWBytes[i].toInt() and 0xFF) / 255f
                val inInk = (inkZoneBytes[i].toInt() and 0xFF) > 0
                val isTrueFaintRow = lMax in 24f..88f
                // 空白区严守 14.0 死区防灰斑；正常黑字 6.0 保纤细边缘；真实浅灰行 3.2 防细号断笔
                val dead = when {
                    !inInk -> 14.0f
                    isTrueFaintRow -> 3.2f
                    else -> 6.0f
                }
                val effDip = max(0f, dip - dead)

                val faintRatio = if (isTrueFaintRow) {
                    ((88f - lMax) / 60f).coerceIn(0f, 1f)
                } else {
                    0f
                }
                val decay = baseDecay - faintBoostSpan * faintRatio
                val expDark = (1.0 - exp(-effDip / decay)).toFloat()

                // 字符级相对峰值 S 曲线：失焦区抬高下切点至 0.44 剔除外圈模糊灰晕、重新撑开 e/o/0 中孔
                val peakRef = (charPeakBytes[i].toInt() and 0xFF).toFloat().coerceIn(68f, 210f)
                val lowCut = 0.30f + 0.14f * bw
                val highCut = 0.80f + 0.05f * bw
                val tNorm = effDip / max(peakRef - dead, 38f)
                val sRaw = ((tNorm - lowCut) / max(0.05f, highCut - lowCut)).coerceIn(0f, 1f)
                val sCurve = sRaw * sRaw * (3f - 2f * sRaw)
                val absGate = ((effDip - 4f) / 24f).coerceIn(0f, 1f)

                val scW = if (preserveAllColor) (0.12f + 0.48f * bw) else (0.18f + 0.62f * bw)
                val inkStrength = (sCurve * absGate * scW + expDark * (1f - scW)).coerceIn(0f, 1f)
                val inkDark = 255f * inkStrength
                val absDark = ((158f - lIn) * 1.45f).coerceIn(0f, 255f)
                var lOut = (255f - max(inkDark, absDark)).coerceIn(0f, 255f)
                if (!inInk && lOut > 238f) lOut = 255f

                val bgFade = ((lOut - 232f) / 18f).coerceIn(0f, 1f)
                val chroma = hypot(aOff.toDouble(), bOff.toDouble()).toFloat()

                val chromaGain: Float = if (bgFade >= 0.99f) {
                    0f
                } else if (preserveAllColor) {
                    (1f - bgFade) * (1.04f + 0.22f * boost)
                } else {
                    val colorWeight = ((chroma - 8f) / 14f).coerceIn(0f, 1f)
                    val fgScale = 0.14f * (1f - colorWeight) + (1.08f + 0.24f * boost) * colorWeight
                    (1f - bgFade) * fgScale
                }

                bytes[idx] = lOut.roundToInt().coerceIn(0, 255).toByte()
                bytes[idx + 1] = (128f + aOff * chromaGain).roundToInt().coerceIn(0, 255).toByte()
                bytes[idx + 2] = (128f + bOff * chromaGain).roundToInt().coerceIn(0, 255).toByte()
                idx += 3
            }

            lab.put(0, 0, bytes)
            Imgproc.cvtColor(lab, out, Imgproc.COLOR_Lab2BGR)
            return out
        } finally {
            lab.release()
            lChan.release()
            lSmall.release()
            lBgSmall.release()
            lBgFull.release()
            dipU8Mat.release()
            seedMask.release()
            inkZoneMask.release()
            dipSmall.release()
            lMaxSmall.release()
            lMaxFull.release()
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
        val bgMid = Mat()
        val bgBig = Mat()
        val bgMax = Mat()
        val bgMidF = Mat()
        val bgMaxF = Mat()
        val bgSmallF = Mat()
        val bgFloat = Mat()
        val srcFloat = Mat()
        val divFloat = Mat()
        val out = Mat()

        val kMid = max(13, (workW * 0.032).roundToInt() or 1)
        val kBig = max(21, (workW * 0.062).roundToInt() or 1)
        val kernelMid = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(kMid.toDouble(), kMid.toDouble()))
        val kernelBig = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(kBig.toDouble(), kBig.toDouble()))

        try {
            Imgproc.resize(bgr, small, Size(workW.toDouble(), workH.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)

            // 骑缝章 / 公章防漂白预填充：避免贴边大面积红章拉低 G/B 背景估计导致印章被漂淡发白
            val sn = workW * workH
            val sBytes = ByteArray(sn * 3)
            small.get(0, 0, sBytes)
            var sumB = 0L; var sumG = 0L; var sumR = 0L; var paperCnt = 0L
            var si = 0
            for (i in 0 until sn) {
                val b = sBytes[si].toInt() and 0xFF
                val g = sBytes[si + 1].toInt() and 0xFF
                val r = sBytes[si + 2].toInt() and 0xFF
                val spread = max(r, max(g, b)) - min(r, min(g, b))
                if (r > 130 && g > 130 && b > 130 && spread < 28) {
                    sumB += b; sumG += g; sumR += r; paperCnt++
                }
                si += 3
            }
            if (paperCnt > 30) {
                val pB = (sumB / paperCnt).toInt().coerceIn(160, 255).toByte()
                val pG = (sumG / paperCnt).toInt().coerceIn(160, 255).toByte()
                val pR = (sumR / paperCnt).toInt().coerceIn(160, 255).toByte()
                var modified = false
                si = 0
                for (i in 0 until sn) {
                    val b = sBytes[si].toInt() and 0xFF
                    val g = sBytes[si + 1].toInt() and 0xFF
                    val r = sBytes[si + 2].toInt() and 0xFF
                    if ((r - g >= 30 && r - b >= 26) || (b - r >= 34 && b - g >= 20)) {
                        sBytes[si] = pB
                        sBytes[si + 1] = pG
                        sBytes[si + 2] = pR
                        modified = true
                    }
                    si += 3
                }
                if (modified) small.put(0, 0, sBytes)
            }

            // 双尺度光照场融合：中尺度贴紧锐利手影边缘，大尺度托底粗体标题，彻底消灭左上角灰云雾
            Imgproc.morphologyEx(small, bgMid, Imgproc.MORPH_CLOSE, kernelMid)
            Imgproc.GaussianBlur(bgMid, bgMid, Size(kMid.toDouble(), kMid.toDouble()), 0.0)
            Imgproc.morphologyEx(small, bgBig, Imgproc.MORPH_CLOSE, kernelBig)
            Imgproc.GaussianBlur(bgBig, bgBig, Size(kBig.toDouble(), kBig.toDouble()), 0.0)
            Core.max(bgMid, bgBig, bgMax)

            bgMid.convertTo(bgMidF, CvType.CV_32FC3)
            bgMax.convertTo(bgMaxF, CvType.CV_32FC3)
            Core.addWeighted(bgMidF, 0.65, bgMaxF, 0.35, 0.0, bgSmallF)
            Imgproc.resize(bgSmallF, bgFloat, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)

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
            bgMid.release()
            bgBig.release()
            bgMax.release()
            bgMidF.release()
            bgMaxF.release()
            bgSmallF.release()
            bgFloat.release()
            srcFloat.release()
            divFloat.release()
            kernelMid.release()
            kernelBig.release()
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
                    if (hv <= 20 || hv >= 160) {
                        val satScore = ((sv - 35f) / 50f).coerceIn(0f, 1f)
                        val aScore = ((aOff - 12f) / 20f).coerceIn(0f, 1f)
                        val strongA = ((aOff - 18f) / 22f).coerceIn(0f, 1f)
                        val valScore = ((252f - vv) / 25f).coerceIn(0f, 1f)
                        max(satScore * aScore, strongA) * valScore
                    } else 0f
                } else {
                    val chroma = hypot(aOff.toDouble(), bOff.toDouble()).toFloat()
                    val satScore = ((sv - 28f) / 45f).coerceIn(0f, 1f)
                    val cScore = ((chroma - 10f) / 18f).coerceIn(0f, 1f)
                    val strongC = ((chroma - 16f) / 20f).coerceIn(0f, 1f)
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
                    val s = (bytes[idx + 1].toInt() and 0xFF) * (1f + 0.36f * boost * m)
                    val v = (bytes[idx + 2].toInt() and 0xFF) * (1f - 0.05f * boost * m)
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
            val slope = 0.14f * max(0.5f, contrast)
            val outBytes = ByteArray(n)

            for (i in 0 until n) {
                val g = gArr[i]
                val m = mArr[i]
                val std = sqrt(max(0f, sArr[i] - m * m))
                var thresh = m * (1f + 0.20f * (std / 128f - 1f))
                if (m > 226f && std < 9f) thresh = min(thresh, 202f)
                val center = (thresh - 10f + shift).coerceIn(45f, 238f)
                val z = ((g - center) * slope).coerceIn(-12f, 12f)
                var v = 255f / (1f + exp(-z))
                if (v > 244f) v = 255f else if (v < 10f) v = 0f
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
        val pWhite = percentileFromGrayBytes(bytes, 75.0)
        val pBlack = percentileFromGrayBytes(bytes, 1.5)
        val denom = max(40f, pWhite - pBlack)
        val out = ByteArray(bytes.size)
        for (i in bytes.indices) {
            val g = (bytes[i].toInt() and 0xFF).toFloat()
            val s = ((g - pBlack) / denom * 255f).coerceIn(0f, 255f)
            val v = if (s > 222f) 255f else 46f + s * (209f / 222f)
            out[i] = v.roundToInt().coerceIn(0, 255).toByte()
        }
        outU8.create(h, w, CvType.CV_8UC1)
        outU8.put(0, 0, out)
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

    /**
     * 纯 OpenCV 原生 C++ 非负阻尼 Richardson-Lucy 墨迹密度反卷积：
     * 全程在 native CV_32FC1 Mat 内执行，Java 堆零 FloatArray 分配（彻底杜绝 OOM），
     * 速度提升 3 倍以上，同时将景深微糊外圈灰晕能量收拢回笔划中心且白底零白边振铃。
     */
    private fun deconvolveInkDipMat(dipU8: Mat, sigma: Double, iters: Int = 3): Mat {
        val obs = Mat()
        val obsEps = Mat()
        val est = Mat()
        val conv = Mat()
        val ratio = Mat()
        val corr = Mat()
        val outU8 = Mat()
        val epsScalar = Scalar(5.0)
        val minRatio = Scalar(0.30)
        val maxRatio = Scalar(2.25)
        val zeroScalar = Scalar(0.0)
        val max255 = Scalar(255.0)
        try {
            dipU8.convertTo(obs, CvType.CV_32FC1)
            Core.add(obs, epsScalar, obsEps)
            obs.copyTo(est)
            for (iter in 0 until iters) {
                Imgproc.GaussianBlur(est, conv, Size(0.0, 0.0), sigma, sigma, Core.BORDER_REPLICATE)
                Core.add(conv, epsScalar, conv)
                Core.divide(obsEps, conv, ratio)
                Core.max(ratio, minRatio, ratio)
                Core.min(ratio, maxRatio, ratio)
                Imgproc.GaussianBlur(ratio, corr, Size(0.0, 0.0), sigma, sigma, Core.BORDER_REPLICATE)
                Core.multiply(est, corr, est)
                Core.max(est, zeroScalar, est)
                Core.min(est, max255, est)
            }
            est.convertTo(outU8, CvType.CV_8UC1)
            return outU8
        } catch (e: Exception) {
            outU8.release()
            throw e
        } finally {
            obs.release()
            obsEps.release()
            est.release()
            conv.release()
            ratio.release()
            corr.release()
        }
    }

    /**
     * 克制的亚像素微距清晰化：仅在小半径边缘处做限幅提锐，零白边光晕、零小字母加粗黏连。
     */
    private fun gentleTextClarify(bgr: Mat, amount: Float): Mat {
        if (amount <= 0.01f) return bgr.clone()
        val lab = Mat()
        val channels = ArrayList<Mat>(3)
        val lFloat = Mat()
        val blurFine = Mat()
        val out = Mat()
        try {
            Imgproc.cvtColor(bgr, lab, Imgproc.COLOR_BGR2Lab)
            Core.split(lab, channels)
            channels[0].convertTo(lFloat, CvType.CV_32FC1)
            Imgproc.GaussianBlur(lFloat, blurFine, Size(0.0, 0.0), 0.95)

            val n = bgr.cols() * bgr.rows()
            val lArr = FloatArray(n)
            val fArr = FloatArray(n)
            lFloat.get(0, 0, lArr)
            blurFine.get(0, 0, fArr)

            val outL = ByteArray(n)
            for (i in 0 until n) {
                val lv = lArr[i]
                val diff = lv - fArr[i]
                val edgeW = ((abs(diff) - 2.2f) / 5.5f).coerceIn(0f, 1f)
                val nonBg = ((252f - lv) / 18.0f).coerceIn(0f, 1f)
                val delta = (amount * diff * edgeW * nonBg).coerceIn(-30f, 30f)
                outL[i] = (lv + delta).roundToInt().coerceIn(0, 255).toByte()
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
        }
    }
}
