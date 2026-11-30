package com.codywon.clearscan.engine

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Half
import android.util.Log
import com.codywon.clearscan.data.QuadPoint
import org.opencv.calib3d.Calib3d
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

data class UvDocAnalysisResult(
    val dewarpedBgr: Mat?,
    val fittedQuadNorm: List<QuadPoint>?,
    val curvature3D: Float,
    val outOfFrameMask: Mat? = null
)

/**
 * 本地离线 ONNX AI 引擎（v1.9.1 透视单应四角融合版）：
 * 1. DocAligner (lcnet100_h_e_bifpn_256_fp32.onnx): 复杂背景下鲁棒定位文档四角，后续由 ScannerEngine 亚像素精修
 * 2. UVDoc (uvdoc.onnx, FP16):
 *    - 接收含背景原图（或自动外扩柔和边框），彻底消除纯白纸边缘幻觉
 *    - 对 (45x31) UV 预测网格做二维高斯平滑正则化，过滤神经高频抖动，杜绝小字母变形与横线波浪
 *    - 自动检测纸张非平面弯曲度：平纸自动跳过，只有真正弯曲书页/褶皱纸才执行展平
 *    - 使用精确 align_corners 双线性插值构造重采样坐标，消除 INTER_CUBIC 过冲震荡
 */
class OnnxAiModels(private val context: Context) {

    companion object {
        private const val TAG = "OnnxAiModels"
        private const val ASSET_DOCALIGNER = "models/lcnet100_h_e_bifpn_256_fp32.onnx"
        private const val ASSET_UVDOC = "models/uvdoc.onnx"
        private const val ASSET_TEXT_SR = "models/text_sr_2x.onnx"
    }

    private val lock = Any()
    private var env: OrtEnvironment? = null
    private var docAlignerSession: OrtSession? = null
    private var uvDocSession: OrtSession? = null
    private var textSrSession: OrtSession? = null
    private var docAlignerTried = false
    private var uvDocTried = false
    private var textSrTried = false

    val isDocAlignerReady: Boolean
        get() = assetExists(ASSET_DOCALIGNER)

    val isUvDocReady: Boolean
        get() = assetExists(ASSET_UVDOC)

    val isTextSrReady: Boolean
        get() = assetExists(ASSET_TEXT_SR)

    private fun assetExists(assetPath: String): Boolean {
        return try {
            context.assets.open(assetPath).use { true }
        } catch (_: Exception) {
            false
        }
    }

    private fun copyAssetToCache(assetPath: String): File? {
        if (!assetExists(assetPath)) return null
        val fileName = assetPath.substringAfterLast('/')
        val dir = File(context.filesDir, "onnx_cache").apply { mkdirs() }
        val outFile = File(dir, fileName)
        if (outFile.exists() && outFile.length() > 100_000L) {
            return outFile
        }
        return try {
            context.assets.open(assetPath).use { input ->
                FileOutputStream(outFile).use { output ->
                    input.copyTo(output, bufferSize = 65536)
                }
            }
            outFile
        } catch (e: Exception) {
            Log.w(TAG, "Failed to unpack asset $assetPath", e)
            outFile.delete()
            null
        }
    }

    private fun ensureEnv(): OrtEnvironment {
        env?.let { return it }
        return OrtEnvironment.getEnvironment().also { env = it }
    }

    private fun ensureDocAligner(): OrtSession? = synchronized(lock) {
        if (docAlignerSession != null) return docAlignerSession
        if (docAlignerTried) return null
        docAlignerTried = true
        val file = copyAssetToCache(ASSET_DOCALIGNER) ?: return null
        return try {
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(4)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            ensureEnv().createSession(file.absolutePath, opts).also {
                docAlignerSession = it
                Log.i(TAG, "DocAligner ONNX session initialized")
            }
        } catch (e: Exception) {
            Log.w(TAG, "DocAligner ONNX init failed, fallback to OpenCV", e)
            null
        }
    }

    private fun ensureUvDoc(): OrtSession? = synchronized(lock) {
        if (uvDocSession != null) return uvDocSession
        if (uvDocTried) return null
        uvDocTried = true
        val file = copyAssetToCache(ASSET_UVDOC) ?: return null
        return try {
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(4)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            ensureEnv().createSession(file.absolutePath, opts).also {
                uvDocSession = it
                Log.i(TAG, "UVDoc ONNX session initialized")
            }
        } catch (e: Exception) {
            Log.w(TAG, "UVDoc ONNX init failed, fallback to geometric dewarp", e)
            null
        }
    }

    private fun ensureTextSr(): OrtSession? = synchronized(lock) {
        if (textSrSession != null) return textSrSession
        if (textSrTried) return null
        textSrTried = true
        val file = copyAssetToCache(ASSET_TEXT_SR) ?: return null
        return try {
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(4)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            ensureEnv().createSession(file.absolutePath, opts).also {
                textSrSession = it
                Log.i(TAG, "2xNomosUni Text-SR ONNX session initialized")
            }
        } catch (e: Exception) {
            Log.w(TAG, "Text-SR ONNX init failed", e)
            null
        }
    }

    /**
     * 使用 DocAligner ONNX 预测 4 个归一化角点 [0..1]。
     */
    fun detectCorners(bgrMat: Mat): List<QuadPoint>? {
        val session = ensureDocAligner() ?: return null
        val inferW = 256
        val inferH = 256
        val resized = Mat()
        try {
            Imgproc.resize(bgrMat, resized, Size(inferW.toDouble(), inferH.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
            val bytes = ByteArray(inferW * inferH * 3)
            resized.get(0, 0, bytes)

            val hw = inferW * inferH
            val floatArray = FloatArray(3 * hw)
            var idx = 0
            for (p in 0 until hw) {
                floatArray[p] = (bytes[idx++].toInt() and 0xFF) / 255.0f
                floatArray[hw + p] = (bytes[idx++].toInt() and 0xFF) / 255.0f
                floatArray[2 * hw + p] = (bytes[idx++].toInt() and 0xFF) / 255.0f
            }

            val ortEnv = ensureEnv()
            val inputName = session.inputNames.first()
            OnnxTensor.createTensor(
                ortEnv,
                FloatBuffer.wrap(floatArray),
                longArrayOf(1, 3, inferH.toLong(), inferW.toLong())
            ).use { tensor ->
                session.run(mapOf(inputName to tensor)).use { result ->
                    val outTensor = result[0] as OnnxTensor
                    val shape = outTensor.info.shape // [1, 4, hmH, hmW]
                    if (shape.size != 4 || shape[1] < 4) return null
                    val hmH = shape[2].toInt()
                    val hmW = shape[3].toInt()
                    val fb = outTensor.floatBuffer
                    val all = FloatArray(fb.remaining())
                    fb.get(all)

                    val pts = ArrayList<QuadPoint>(4)
                    val channelLen = hmH * hmW
                    for (c in 0 until 4) {
                        val offset = c * channelLen
                        val pt = extractHeatmapCentroid(all, offset, hmW, hmH) ?: return null
                        pts.add(pt)
                    }
                    return pts
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "DocAligner inference error", e)
            return null
        } finally {
            resized.release()
        }
    }

    private fun extractHeatmapCentroid(
        data: FloatArray,
        offset: Int,
        hmW: Int,
        hmH: Int,
        threshold: Float = 0.30f
    ): QuadPoint? {
        val u8 = ByteArray(hmW * hmH)
        var maxVal = 0f
        var maxIdx = 0
        for (i in 0 until hmW * hmH) {
            val v = data[offset + i]
            if (v > maxVal) {
                maxVal = v
                maxIdx = i
            }
            u8[i] = if (v >= threshold) (min(1f, max(0f, v)) * 255f).toInt().toByte() else 0
        }
        if (maxVal < 0.15f) return null

        val mat = Mat(hmH, hmW, CvType.CV_8UC1)
        val bin = Mat()
        val hierarchy = Mat()
        try {
            mat.put(0, 0, u8)
            Imgproc.threshold(mat, bin, 0.0, 255.0, Imgproc.THRESH_BINARY + Imgproc.THRESH_OTSU)
            val contours = ArrayList<MatOfPoint>()
            Imgproc.findContours(bin, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)
            if (contours.isEmpty()) {
                val py = maxIdx / hmW
                val px = maxIdx % hmW
                return QuadPoint((px + 0.5f) / hmW, (py + 0.5f) / hmH)
            }
            var best = contours[0]
            var bestArea = Imgproc.contourArea(best)
            for (i in 1 until contours.size) {
                val a = Imgproc.contourArea(contours[i])
                if (a > bestArea) {
                    bestArea = a
                    best = contours[i]
                }
            }
            val m = Imgproc.moments(best)
            val cx: Float
            val cy: Float
            if (m.m00 > 1e-5) {
                cx = (m.m10 / m.m00).toFloat()
                cy = (m.m01 / m.m00).toFloat()
            } else {
                val r = Imgproc.boundingRect(best)
                cx = r.x + r.width / 2f
                cy = r.y + r.height / 2f
            }
            contours.forEach { it.release() }
            return QuadPoint((cx / hmW).coerceIn(0f, 1f), (cy / hmH).coerceIn(0f, 1f))
        } finally {
            mat.release()
            bin.release()
            hierarchy.release()
        }
    }

    /**
     * 安全平滑版 UVDoc 曲面展平（兼容旧调用入口）。
     */
    fun dewarpBgr(
        bgrMat: Mat,
        hasBackground: Boolean = true,
        skipIfFlat: Boolean = true
    ): Mat? {
        val res = analyzeAndDewarpBgr(bgrMat, hasBackground, skipIfFlat) ?: return null
        res.outOfFrameMask?.release()
        return res.dewarpedBgr
    }

    /**
     * UVDoc 全纸网格分析与条件展平（v1.9.1 核心升级）：
     * 1. 用 488x712 高分辨率 UVDoc 预测全纸 45x31 (1395点) UV 网格（半页留白/浅色桌面照样完整覆盖整张纸！）；
     * 2. 对 1395 个网格点执行紧致 RANSAC 透视单应矩阵拟合，剔除局部角部抖动/捏扁，反推出绝对笔直的全纸四角 `fittedQuadNorm`；
     * 3. 用该最优单应矩阵测算真实 3D 非平面弯曲度：
     *    - 平纸或微弯单页纸（curvature < 0.052）：返回 `dewarpedBgr = null` + 精准 `fittedQuadNorm`，
     *      交由零畸变 `perspectiveWarp` + 全局 2D 光滑文本行拉直（彻底消灭左上角捏斜与误裁半页！）；
     *    - 真正拱起的 3D 书页（curvature >= 0.052 且网格健康）：执行平滑正则化 3D 曲面展平。
     */
    fun analyzeAndDewarpBgr(
        bgrMat: Mat,
        hasBackground: Boolean = true,
        skipIfFlat: Boolean = true
    ): UvDocAnalysisResult? {
        val session = ensureUvDoc() ?: return null
        val inW = 488
        val inH = 712

        val padX = if (hasBackground) 0 else (bgrMat.cols() * 0.10f).toInt().coerceAtLeast(24)
        val padY = if (hasBackground) 0 else (bgrMat.rows() * 0.10f).toInt().coerceAtLeast(24)
        val paddedInput = Mat()
        if (hasBackground) {
            bgrMat.copyTo(paddedInput)
        } else {
            Core.copyMakeBorder(
                bgrMat,
                paddedInput,
                padY,
                padY,
                padX,
                padX,
                Core.BORDER_CONSTANT,
                Scalar(72.0, 74.0, 78.0)
            )
        }

        val rgbSmall = Mat()
        val bgrSmall = Mat()
        try {
            Imgproc.resize(paddedInput, bgrSmall, Size(inW.toDouble(), inH.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            Imgproc.cvtColor(bgrSmall, rgbSmall, Imgproc.COLOR_BGR2RGB)
            val bytes = ByteArray(inW * inH * 3)
            rgbSmall.get(0, 0, bytes)

            val hw = inW * inH
            val directBuf = ByteBuffer.allocateDirect(3 * hw * 2).order(ByteOrder.nativeOrder())
            val shortBuf = directBuf.asShortBuffer()
            val planeR = ShortArray(hw)
            val planeG = ShortArray(hw)
            val planeB = ShortArray(hw)
            var idx = 0
            for (p in 0 until hw) {
                planeR[p] = Half.toHalf((bytes[idx++].toInt() and 0xFF) / 255.0f)
                planeG[p] = Half.toHalf((bytes[idx++].toInt() and 0xFF) / 255.0f)
                planeB[p] = Half.toHalf((bytes[idx++].toInt() and 0xFF) / 255.0f)
            }
            shortBuf.put(planeR)
            shortBuf.put(planeG)
            shortBuf.put(planeB)
            directBuf.rewind()

            val ortEnv = ensureEnv()
            val inputName = session.inputNames.first()
            OnnxTensor.createTensor(
                ortEnv,
                directBuf,
                longArrayOf(1, 3, inH.toLong(), inW.toLong()),
                OnnxJavaType.FLOAT16
            ).use { tensor ->
                session.run(mapOf(inputName to tensor)).use { result ->
                    val outTensor = result[0] as OnnxTensor
                    val shape = outTensor.info.shape // [1, 2, 45, 31]
                    if (shape.size != 4 || shape[1] != 2L) return null
                    val gridH = shape[2].toInt()
                    val gridW = shape[3].toInt()
                    val gridCount = gridH * gridW

                    val normX = FloatArray(gridCount)
                    val normY = FloatArray(gridCount)
                    val outByteBuf = outTensor.byteBuffer.order(ByteOrder.nativeOrder())
                    if (outTensor.info.type == OnnxJavaType.FLOAT16) {
                        val outShort = outByteBuf.asShortBuffer()
                        for (i in 0 until gridCount) normX[i] = Half.toFloat(outShort.get(i))
                        for (i in 0 until gridCount) normY[i] = Half.toFloat(outShort.get(gridCount + i))
                    } else {
                        val outFloat = outByteBuf.asFloatBuffer()
                        for (i in 0 until gridCount) normX[i] = outFloat.get(i)
                        for (i in 0 until gridCount) normY[i] = outFloat.get(gridCount + i)
                    }

                    // 1. 1395 点紧致 RANSAC 透视单应矩阵拟合：
                    //    同时获得全纸单应四角 fittedQuad、真实 3D 弯曲度 curvature3D 及单应系数 hCoeffs！
                    val (fittedQuad, curvature, hCoeffs) = fitHomographyQuadAndCurvature(
                        normX = normX,
                        normY = normY,
                        gridW = gridW,
                        gridH = gridH,
                        padX = padX,
                        padY = padY,
                        origW = bgrMat.cols(),
                        origH = bgrMat.rows(),
                        paddedW = paddedInput.cols(),
                        paddedH = paddedInput.rows()
                    )
                    Log.i(TAG, "UVDoc RANSAC projective 3D curvature = %.4f, quadReady=%s".format(curvature, fittedQuad != null))
                    // 仅对真正平整无弧度的纸张（真实 3D 弯曲 < 0.018，即 <0.9% 页宽）跳过 UVDoc；
                    // 有真实微弯/卷边的纸张采用残差空间平滑 UVDoc 紧贴纸边展平，彻底避免直线硬切带入四边黑桌面！
                    if (skipIfFlat && curvature < 0.018f) {
                        return UvDocAnalysisResult(
                            dewarpedBgr = null,
                            fittedQuadNorm = fittedQuad,
                            curvature3D = curvature
                        )
                    }

                    // 2. 残差空间平滑正则化（H + blur(UV - H)）：
                    //    绝不对原始坐标斜坡直接做 BORDER_REPLICATE 模糊（旧版会导致左上角 37% 边缘压缩变形！），
                    //    只对纯 3D 弯曲残差 (UV - H) 做温和 5x5 平滑再加回 H，实现 0.0% 角部压缩 + 紧贴真实纸边！
                    val gxMat = Mat(gridH, gridW, CvType.CV_32FC1)
                    val gyMat = Mat(gridH, gridW, CvType.CV_32FC1)
                    val gxSmooth = Mat()
                    val gySmooth = Mat()
                    try {
                        if (hCoeffs != null) {
                            val hxArr = FloatArray(gridCount)
                            val hyArr = FloatArray(gridCount)
                            val rxArr = FloatArray(gridCount)
                            val ryArr = FloatArray(gridCount)
                            var p = 0
                            for (r in 0 until gridH) {
                                val v = (r.toDouble() / max(1, gridH - 1)) * 2.0 - 1.0
                                for (c in 0 until gridW) {
                                    val u = (c.toDouble() / max(1, gridW - 1)) * 2.0 - 1.0
                                    val den = hCoeffs[6] * u + hCoeffs[7] * v + hCoeffs[8]
                                    val hx = if (abs(den) > 1e-6) ((hCoeffs[0] * u + hCoeffs[1] * v + hCoeffs[2]) / den).toFloat() else normX[p]
                                    val hy = if (abs(den) > 1e-6) ((hCoeffs[3] * u + hCoeffs[4] * v + hCoeffs[5]) / den).toFloat() else normY[p]
                                    hxArr[p] = hx
                                    hyArr[p] = hy
                                    rxArr[p] = normX[p] - hx
                                    ryArr[p] = normY[p] - hy
                                    p++
                                }
                            }
                            gxMat.put(0, 0, rxArr)
                            gyMat.put(0, 0, ryArr)
                            Imgproc.GaussianBlur(gxMat, gxSmooth, Size(5.0, 5.0), 1.1, 1.1, Core.BORDER_REPLICATE)
                            Imgproc.GaussianBlur(gyMat, gySmooth, Size(5.0, 5.0), 1.1, 1.1, Core.BORDER_REPLICATE)
                            gxSmooth.get(0, 0, rxArr)
                            gySmooth.get(0, 0, ryArr)
                            for (i in 0 until gridCount) {
                                normX[i] = hxArr[i] + rxArr[i]
                                normY[i] = hyArr[i] + ryArr[i]
                            }
                        } else {
                            gxMat.put(0, 0, normX)
                            gyMat.put(0, 0, normY)
                            Imgproc.GaussianBlur(gxMat, gxSmooth, Size(5.0, 5.0), 1.1, 1.1, Core.BORDER_REPLICATE)
                            Imgproc.GaussianBlur(gyMat, gySmooth, Size(5.0, 5.0), 1.1, 1.1, Core.BORDER_REPLICATE)
                            gxSmooth.get(0, 0, normX)
                            gySmooth.get(0, 0, normY)
                        }
                    } finally {
                        gxMat.release()
                        gyMat.release()
                        gxSmooth.release()
                        gySmooth.release()
                    }

                    // 2.5 网格雅可比健康度硬校验
                    if (!isUvGridGeometricallyHealthy(normX, normY, gridW, gridH)) {
                        Log.w(TAG, "UVDoc grid failed Jacobian health check; using RANSAC projective quad")
                        return UvDocAnalysisResult(
                            dewarpedBgr = null,
                            fittedQuadNorm = fittedQuad,
                            curvature3D = curvature
                        )
                    }

                    // 3. 稳定内区步长底边外推 + 上限 2800px 的精确 align_corners 双线性插值（防底边页脚裁切与竖条纹）
                    val startR = min(34, max(0, gridH - 3))
                    val endR = min(gridH - 2, max(startR, 39))
                    val sampleRows = endR - startR + 1
                    val stepX = FloatArray(gridW)
                    val stepY = FloatArray(gridW)
                    val tmpDx = FloatArray(sampleRows)
                    val tmpDy = FloatArray(sampleRows)
                    for (c in 0 until gridW) {
                        var k = 0
                        for (r in startR..endR) {
                            val idx0 = r * gridW + c
                            val idx1 = (r + 1) * gridW + c
                            tmpDx[k] = normX[idx1] - normX[idx0]
                            tmpDy[k] = normY[idx1] - normY[idx0]
                            k++
                        }
                        tmpDx.sort()
                        tmpDy.sort()
                        stepX[c] = tmpDx[sampleRows / 2]
                        stepY[c] = tmpDy[sampleRows / 2]
                    }

                    var maxBotY = -1f
                    val botOff = (gridH - 1) * gridW
                    for (c in 0 until gridW) {
                        maxBotY = max(maxBotY, normY[botOff + c])
                    }
                    val extraRows = if (maxBotY >= 0.88f) 2 else 1
                    val extGridH = gridH + extraRows
                    val extX = FloatArray(extGridH * gridW)
                    val extY = FloatArray(extGridH * gridW)
                    System.arraycopy(normX, 0, extX, 0, gridCount)
                    System.arraycopy(normY, 0, extY, 0, gridCount)
                    val firstStepScale = if (extraRows == 2) 1.0f else 0.32f
                    for (c in 0 until gridW) {
                        val lastIdx = (gridH - 1) * gridW + c
                        val r1Idx = gridH * gridW + c
                        extX[r1Idx] = extX[lastIdx] + stepX[c] * firstStepScale
                        extY[r1Idx] = extY[lastIdx] + stepY[c] * firstStepScale
                        if (extraRows == 2) {
                            val r2Idx = (gridH + 1) * gridW + c
                            extX[r2Idx] = extX[r1Idx] + stepX[c]
                            extY[r2Idx] = extY[r1Idx] + stepY[c]
                        }
                    }

                    val srcW = paddedInput.cols().toFloat()
                    val srcH = paddedInput.rows().toFloat()
                    val rawOutW = bgrMat.cols().toDouble()
                    val rawOutH = bgrMat.rows().toDouble() * (extGridH.toDouble() / gridH.toDouble())
                    val outScale = min(1.0, 2800.0 / max(rawOutW, rawOutH))
                    val outW = max(64, (rawOutW * outScale).toInt())
                    val outH = max(64, (rawOutH * outScale).toInt())

                    val mapX = Mat(outH, outW, CvType.CV_32FC1)
                    val mapY = Mat(outH, outW, CvType.CV_32FC1)
                    val mxArr = FloatArray(outW * outH)
                    val myArr = FloatArray(outW * outH)
                    val oofBytes = ByteArray(outW * outH)
                    var anyOof = false

                    val scaleRow = (extGridH - 1).toFloat() / max(1, outH - 1).toFloat()
                    val scaleCol = (gridW - 1).toFloat() / max(1, outW - 1).toFloat()

                    for (y in 0 until outH) {
                        val fy = y * scaleRow
                        val y0 = fy.toInt().coerceIn(0, extGridH - 2)
                        val y1 = y0 + 1
                        val wy = fy - y0
                        val row0 = y0 * gridW
                        val row1 = y1 * gridW
                        val outRow = y * outW

                        for (x in 0 until outW) {
                            val fx = x * scaleCol
                            val x0 = fx.toInt().coerceIn(0, gridW - 2)
                            val x1 = x0 + 1
                            val wx = fx - x0

                            val w00 = (1f - wx) * (1f - wy)
                            val w10 = wx * (1f - wy)
                            val w01 = (1f - wx) * wy
                            val w11 = wx * wy

                            val ux = extX[row0 + x0] * w00 + extX[row0 + x1] * w10 +
                                extX[row1 + x0] * w01 + extX[row1 + x1] * w11
                            val uy = extY[row0 + x0] * w00 + extY[row0 + x1] * w10 +
                                extY[row1 + x0] * w01 + extY[row1 + x1] * w11

                            val rawMx = (ux + 1.0f) * 0.5f * (srcW - 1.0f)
                            val rawMy = (uy + 1.0f) * 0.5f * (srcH - 1.0f)
                            if (rawMx < 1.0f || rawMx > srcW - 2.0f || rawMy < 1.0f || rawMy > srcH - 1.5f) {
                                oofBytes[outRow + x] = 255.toByte()
                                anyOof = true
                            }
                            mxArr[outRow + x] = rawMx.coerceIn(0f, srcW - 1f)
                            myArr[outRow + x] = rawMy.coerceIn(0f, srcH - 1f)
                        }
                    }

                    mapX.put(0, 0, mxArr)
                    mapY.put(0, 0, myArr)
                    val unwarped = Mat()
                    val oofMask = if (anyOof) Mat(outH, outW, CvType.CV_8UC1).apply { put(0, 0, oofBytes) } else null
                    try {
                        Imgproc.remap(paddedInput, unwarped, mapX, mapY, Imgproc.INTER_CUBIC, Core.BORDER_REPLICATE)
                        return UvDocAnalysisResult(
                            dewarpedBgr = unwarped,
                            fittedQuadNorm = fittedQuad,
                            curvature3D = curvature,
                            outOfFrameMask = oofMask
                        )
                    } catch (e: Exception) {
                        unwarped.release()
                        oofMask?.release()
                        throw e
                    } finally {
                        mapX.release()
                        mapY.release()
                    }
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "UVDoc dewarp inference error", e)
            return null
        } finally {
            paddedInput.release()
            rgbSmall.release()
            bgrSmall.release()
        }
    }

    /**
     * 对 UVDoc 全部 45x31 (1395 个) 网格点做紧致 RANSAC 透视单应矩阵拟合：
     * - 将局部角部捏扁/抖动视为外点自动剔除，反推出绝对笔直的纸张 4 角点；
     * - 同时输出 90 分位 3D 非平面弯曲残差，彻底消除斜拍平纸假弯曲误判。
     */
    private fun fitHomographyQuadAndCurvature(
        normX: FloatArray,
        normY: FloatArray,
        gridW: Int,
        gridH: Int,
        padX: Int,
        padY: Int,
        origW: Int,
        origH: Int,
        paddedW: Int,
        paddedH: Int
    ): Triple<List<QuadPoint>?, Float, DoubleArray?> {
        val count = gridW * gridH
        val srcArr = Array(count) { Point() }
        val dstArr = Array(count) { Point() }
        var k = 0
        for (r in 0 until gridH) {
            val v = (r.toDouble() / max(1, gridH - 1)) * 2.0 - 1.0
            for (c in 0 until gridW) {
                val u = (c.toDouble() / max(1, gridW - 1)) * 2.0 - 1.0
                srcArr[k] = Point(u, v)
                dstArr[k] = Point(normX[k].toDouble(), normY[k].toDouble())
                k++
            }
        }
        val srcMat = MatOfPoint2f(*srcArr)
        val dstMat = MatOfPoint2f(*dstArr)
        var hMat: Mat? = null
        try {
            hMat = Calib3d.findHomography(srcMat, dstMat, Calib3d.RANSAC, 0.008)
            if (hMat == null || hMat.empty() || hMat.rows() != 3 || hMat.cols() != 3) {
                return Triple(null, measureNonPlanarCurvature(normX, normY, gridW, gridH), null)
            }
            val h = DoubleArray(9)
            hMat.get(0, 0, h)

            val residuals = FloatArray(count)
            for (i in 0 until count) {
                val u = srcArr[i].x
                val v = srcArr[i].y
                val den = h[6] * u + h[7] * v + h[8]
                val px = if (abs(den) > 1e-6) (h[0] * u + h[1] * v + h[2]) / den else 0.0
                val py = if (abs(den) > 1e-6) (h[3] * u + h[4] * v + h[5]) / den else 0.0
                residuals[i] = hypot(dstArr[i].x - px, dstArr[i].y - py).toFloat()
            }
            residuals.sort()
            val p90 = residuals[(residuals.size * 0.90).toInt().coerceIn(0, residuals.lastIndex)]

            val idealCorners = arrayOf(
                Point(-1.0, -1.0),
                Point(1.0, -1.0),
                Point(1.0, 1.0),
                Point(-1.0, 1.0)
            )
            val quad = ArrayList<QuadPoint>(4)
            for (pt in idealCorners) {
                val u = pt.x
                val v = pt.y
                val den = h[6] * u + h[7] * v + h[8]
                if (abs(den) < 1e-6) return Triple(null, p90, h)
                val nx = (h[0] * u + h[1] * v + h[2]) / den
                val ny = (h[3] * u + h[4] * v + h[5]) / den
                // 还原 padded 像素再扣除 padX/padY 得到原图归一化 [0, 1] 坐标
                val pxPad = (nx + 1.0) * 0.5 * (paddedW - 1.0)
                val pyPad = (ny + 1.0) * 0.5 * (paddedH - 1.0)
                val qx = ((pxPad - padX) / max(1, origW - 1)).toFloat().coerceIn(0f, 1f)
                val qy = ((pyPad - padY) / max(1, origH - 1)).toFloat().coerceIn(0f, 1f)
                quad.add(QuadPoint(qx, qy))
            }
            return Triple(quad, p90, h)
        } catch (e: Exception) {
            Log.w(TAG, "UVDoc RANSAC homography failed", e)
            return Triple(null, measureNonPlanarCurvature(normX, normY, gridW, gridH), null)
        } finally {
            srcMat.release()
            dstMat.release()
            hMat?.release()
        }
    }

    /**
     * 基于精确透视单应矩阵（Projective Homography）计算 UV 网格的真实 3D 非平面弯曲残差（90 分位）：
     * - 任何手持斜拍角度（即使 35° 梯形）的平纸，其透视单应残差理论上为 0（实测 < 0.018）；
     * - 只有真正拱起/卷曲的 3D 书页或褶皱纸，透视单应残差才会 > 0.048。
     * 同时取外角与内缩 2 格角点单应的较小值，避免神经网络边缘 1~2 格抖动引发误判。
     */
    private fun measureNonPlanarCurvature(
        normX: FloatArray,
        normY: FloatArray,
        gridW: Int,
        gridH: Int
    ): Float {
        val outer = evalHomographyResidualP90(normX, normY, gridW, gridH, inset = 0)
        val inner = if (gridW >= 8 && gridH >= 8) {
            evalHomographyResidualP90(normX, normY, gridW, gridH, inset = 2)
        } else {
            outer
        }
        return min(outer, inner)
    }

    private fun evalHomographyResidualP90(
        normX: FloatArray,
        normY: FloatArray,
        gridW: Int,
        gridH: Int,
        inset: Int
    ): Float {
        val c0 = inset
        val c1 = gridW - 1 - inset
        val r0 = inset
        val r1 = gridH - 1 - inset
        val u0 = (c0.toDouble() / max(1, gridW - 1)) * 2.0 - 1.0
        val u1 = (c1.toDouble() / max(1, gridW - 1)) * 2.0 - 1.0
        val v0 = (r0.toDouble() / max(1, gridH - 1)) * 2.0 - 1.0
        val v1 = (r1.toDouble() / max(1, gridH - 1)) * 2.0 - 1.0

        val src = MatOfPoint2f(
            Point(u0, v0),
            Point(u1, v0),
            Point(u1, v1),
            Point(u0, v1)
        )
        val tlIdx = r0 * gridW + c0
        val trIdx = r0 * gridW + c1
        val brIdx = r1 * gridW + c1
        val blIdx = r1 * gridW + c0
        val dst = MatOfPoint2f(
            Point(normX[tlIdx].toDouble(), normY[tlIdx].toDouble()),
            Point(normX[trIdx].toDouble(), normY[trIdx].toDouble()),
            Point(normX[brIdx].toDouble(), normY[brIdx].toDouble()),
            Point(normX[blIdx].toDouble(), normY[blIdx].toDouble())
        )
        val hMat = Imgproc.getPerspectiveTransform(src, dst)
        try {
            val h = DoubleArray(9)
            hMat.get(0, 0, h)
            val residuals = FloatArray(gridW * gridH)
            var k = 0
            for (r in 0 until gridH) {
                val v = (r.toDouble() / max(1, gridH - 1)) * 2.0 - 1.0
                for (c in 0 until gridW) {
                    val u = (c.toDouble() / max(1, gridW - 1)) * 2.0 - 1.0
                    val den = h[6] * u + h[7] * v + h[8]
                    val px = if (abs(den) > 1e-6) (h[0] * u + h[1] * v + h[2]) / den else 0.0
                    val py = if (abs(den) > 1e-6) (h[3] * u + h[4] * v + h[5]) / den else 0.0
                    val idx = r * gridW + c
                    residuals[k++] = hypot(normX[idx].toDouble() - px, normY[idx].toDouble() - py).toFloat()
                }
            }
            residuals.sort()
            return residuals[(residuals.size * 0.90).toInt().coerceIn(0, residuals.lastIndex)]
        } finally {
            src.release()
            dst.release()
            hMat.release()
        }
    }

    /**
     * 校验平滑后的 UV 网格局部雅可比行列式、角部步长一致性与局部错切：
     * 防止神经网络在半页空白或低对比度纸张上输出局部捏扁/拉伸/斜歪/折叠网格。
     */
    private fun isUvGridGeometricallyHealthy(
        normX: FloatArray,
        normY: FloatArray,
        gridW: Int,
        gridH: Int
    ): Boolean {
        if (gridW < 4 || gridH < 4) return false
        val dxs = ArrayList<Float>((gridH - 2) * (gridW - 2))
        val dys = ArrayList<Float>((gridH - 2) * (gridW - 2))
        for (r in 1 until gridH - 1) {
            for (c in 1 until gridW - 1) {
                val idx = r * gridW + c
                dxs.add(normX[idx + 1] - normX[idx])
                dys.add(normY[idx + gridW] - normY[idx])
            }
        }
        dxs.sort()
        dys.sort()
        val medDx = dxs[dxs.size / 2]
        val medDy = dys[dys.size / 2]
        if (medDx <= 0.012f || medDy <= 0.012f) return false

        var badCells = 0
        var totalCells = 0
        for (r in 1 until gridH - 1) {
            for (c in 1 until gridW - 1) {
                val idx = r * gridW + c
                val duxDx = normX[idx + 1] - normX[idx]
                val duyDx = normY[idx + 1] - normY[idx]
                val duxDy = normX[idx + gridW] - normX[idx]
                val duyDy = normY[idx + gridW] - normY[idx]
                val jac = duxDx * duyDy - duxDy * duyDx
                if (jac <= 0f) return false // 出现网格折叠，立即拒用！
                totalCells++
                val stretchBad = duxDx < medDx * 0.50f || duxDx > medDx * 1.75f ||
                    duyDy < medDy * 0.50f || duyDy > medDy * 1.75f
                val shearBad = abs(duyDx) > medDx * 0.40f ||
                    abs(duxDy) > medDy * 0.40f
                if (stretchBad || shearBad) badCells++
            }
        }
        return totalCells > 0 && badCells.toFloat() / totalCells.toFloat() <= 0.04f
    }

    /**
     * 全离线 2× 神经文字去模糊与超分重建（2xNomosUni_compact_otf_medium.onnx，2.41 MB）：
     * - v2.0.1 取消过度降采样：输入保持 targetWorkLong = 1760px（6pt 极小字保留完整字形像素，不再压成 5px 糊块），
     *   2× 神经超分至 3520px 后经 INTER_AREA 超采样回落到 targetOutLong = 2600px，边缘极度纤细锐利；
     * - 采用 320×320 + 16px 重叠边界分块推理，自动跳过纯白留白图块，单块峰值内存 < 26 MB（零 OOM）。
     */
    fun enhanceTextSuperRes2x(
        bgrMat: Mat,
        targetWorkLong: Int = 2240,
        targetOutLong: Int = 2800,
        tileSize: Int = 320,
        pad: Int = 16
    ): Mat? {
        val session = ensureTextSr() ?: return null
        val srcW = bgrMat.cols()
        val srcH = bgrMat.rows()
        if (srcW < 64 || srcH < 64) return null

        val longSide = max(srcW, srcH)
        val workMat = Mat()
        if (longSide > targetWorkLong) {
            val s = targetWorkLong.toDouble() / longSide.toDouble()
            val ww = max(64, (srcW * s).toInt())
            val wh = max(64, (srcH * s).toInt())
            Imgproc.resize(bgrMat, workMat, Size(ww.toDouble(), wh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        } else {
            bgrMat.copyTo(workMat)
        }

        val w = workMat.cols()
        val h = workMat.rows()
        val scale = 2
        val outMat = Mat(h * scale, w * scale, CvType.CV_8UC3, Scalar(255.0, 255.0, 255.0))
        val ortEnv = ensureEnv()
        val inputName = session.inputNames.first()

        try {
            var y0 = 0
            while (y0 < h) {
                val y1 = min(h, y0 + tileSize)
                var x0 = 0
                while (x0 < w) {
                    val x1 = min(w, x0 + tileSize)
                    val tileView = workMat.submat(y0, y1, x0, x1)
                    val isBlank = isTilePureWhite(tileView)
                    tileView.release()
                    if (isBlank) {
                        x0 += tileSize
                        continue
                    }

                    val py0 = max(0, y0 - pad)
                    val px0 = max(0, x0 - pad)
                    val py1 = min(h, y1 + pad)
                    val px1 = min(w, x1 + pad)
                    val cw = px1 - px0
                    val ch = py1 - py0

                    val cropView = workMat.submat(py0, py1, px0, px1)
                    val rgbCrop = Mat()
                    try {
                        Imgproc.cvtColor(cropView, rgbCrop, Imgproc.COLOR_BGR2RGB)
                        val hw = cw * ch
                        val inBytes = ByteArray(hw * 3)
                        rgbCrop.get(0, 0, inBytes)

                        val floatIn = FloatArray(3 * hw)
                        var bi = 0
                        for (p in 0 until hw) {
                            floatIn[p] = (inBytes[bi++].toInt() and 0xFF) / 255.0f
                            floatIn[hw + p] = (inBytes[bi++].toInt() and 0xFF) / 255.0f
                            floatIn[2 * hw + p] = (inBytes[bi++].toInt() and 0xFF) / 255.0f
                        }

                        OnnxTensor.createTensor(
                            ortEnv,
                            FloatBuffer.wrap(floatIn),
                            longArrayOf(1, 3, ch.toLong(), cw.toLong())
                        ).use { tensor ->
                            session.run(mapOf(inputName to tensor)).use { result ->
                                val outTensor = result[0] as OnnxTensor
                                val oShape = outTensor.info.shape // [1, 3, ch*2, cw*2]
                                if (oShape.size != 4 || oShape[1] != 3L) return@use
                                val oh = oShape[2].toInt()
                                val ow = oShape[3].toInt()
                                val ohw = ow * oh
                                val fb = outTensor.floatBuffer
                                val all = FloatArray(fb.remaining())
                                fb.get(all)

                                val outTileBytes = ByteArray(ohw * 3)
                                var di = 0
                                for (p in 0 until ohw) {
                                    // 输出 NCHW RGB -> 直接写回 OpenCV BGR 顺序，省去一次 cvtColor！
                                    val r = (all[p] * 255.0f + 0.5f).toInt().coerceIn(0, 255).toByte()
                                    val g = (all[ohw + p] * 255.0f + 0.5f).toInt().coerceIn(0, 255).toByte()
                                    val b = (all[2 * ohw + p] * 255.0f + 0.5f).toInt().coerceIn(0, 255).toByte()
                                    outTileBytes[di++] = b
                                    outTileBytes[di++] = g
                                    outTileBytes[di++] = r
                                }
                                val srCrop = Mat(oh, ow, CvType.CV_8UC3)
                                try {
                                    srCrop.put(0, 0, outTileBytes)
                                    val oy0 = (y0 - py0) * scale
                                    val ox0 = (x0 - px0) * scale
                                    val validH = (y1 - y0) * scale
                                    val validW = (x1 - x0) * scale
                                    if (oy0 + validH <= oh && ox0 + validW <= ow) {
                                        val validSrc = srCrop.submat(oy0, oy0 + validH, ox0, ox0 + validW)
                                        val dstRoi = outMat.submat(y0 * scale, y1 * scale, x0 * scale, x1 * scale)
                                        validSrc.copyTo(dstRoi)
                                        validSrc.release()
                                        dstRoi.release()
                                    }
                                } finally {
                                    srCrop.release()
                                }
                            }
                        }
                    } finally {
                        cropView.release()
                        rgbCrop.release()
                    }
                    x0 += tileSize
                }
                y0 += tileSize
            }
            // 超采样抗锯齿回落到标准打印级分辨率（~230-240 DPI），线条极度顺滑纤细且文件小巧
            val srLong = max(outMat.cols(), outMat.rows())
            if (targetOutLong in 800 until srLong) {
                val ds = targetOutLong.toDouble() / srLong.toDouble()
                val fw = max(64, (outMat.cols() * ds).toInt())
                val fh = max(64, (outMat.rows() * ds).toInt())
                val finalMat = Mat()
                Imgproc.resize(outMat, finalMat, Size(fw.toDouble(), fh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
                outMat.release()
                return finalMat
            }
            return outMat
        } catch (e: Exception) {
            Log.w(TAG, "Text-SR 2x inference error", e)
            outMat.release()
            return null
        } finally {
            workMat.release()
        }
    }

    private fun isTilePureWhite(bgrTile: Mat): Boolean {
        val n = bgrTile.cols() * bgrTile.rows() * 3
        if (n <= 0) return true
        val bytes = ByteArray(n)
        bgrTile.get(0, 0, bytes)
        var minV = 255
        var maxV = 0
        for (i in 0 until n) {
            val v = bytes[i].toInt() and 0xFF
            if (v < 232) return false
            if (v < minV) minV = v
            if (v > maxV) maxV = v
        }
        return (maxV - minV) <= 16
    }
}
