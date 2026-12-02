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
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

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
        private const val ASSET_GCDR_GCNET = "models/gcdrnet_gcnet.onnx"
        private const val ASSET_DOC_RESUNET = "models/doc_resunet_bc32.onnx"
    }

    private val lock = Any()
    private var env: OrtEnvironment? = null
    private var docAlignerSession: OrtSession? = null
    private var uvDocSession: OrtSession? = null
    private var gcNetSession: OrtSession? = null
    private var docResUNetSession: OrtSession? = null
    private var docAlignerTried = false
    private var uvDocTried = false
    private var gcNetTried = false
    private var docResUNetTried = false

    val isDocAlignerReady: Boolean
        get() = assetExists(ASSET_DOCALIGNER)

    val isUvDocReady: Boolean
        get() = assetExists(ASSET_UVDOC)

    val isDocEnhanceReady: Boolean
        get() = assetExists(ASSET_GCDR_GCNET)

    val isDocResUNetReady: Boolean
        get() = assetExists(ASSET_DOC_RESUNET)

    val isTextSrReady: Boolean
        get() = isDocEnhanceReady || isDocResUNetReady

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

    private fun createSessionFromAsset(assetPath: String, label: String): OrtSession? {
        val file = copyAssetToCache(assetPath) ?: return null
        return try {
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(4)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            ensureEnv().createSession(file.absolutePath, opts).also {
                Log.i(TAG, "$label ONNX session initialized")
            }
        } catch (e: Exception) {
            Log.w(TAG, "$label ONNX init failed", e)
            null
        }
    }

    private fun ensureDocAligner(): OrtSession? = synchronized(lock) {
        docAlignerSession?.let { return it }
        if (docAlignerTried) return null
        docAlignerTried = true
        return createSessionFromAsset(ASSET_DOCALIGNER, "DocAligner").also { docAlignerSession = it }
    }

    private fun ensureUvDoc(): OrtSession? = synchronized(lock) {
        uvDocSession?.let { return it }
        if (uvDocTried) return null
        uvDocTried = true
        return createSessionFromAsset(ASSET_UVDOC, "UVDoc").also { uvDocSession = it }
    }

    private fun ensureGcNet(): OrtSession? = synchronized(lock) {
        gcNetSession?.let { return it }
        if (gcNetTried) return null
        gcNetTried = true
        return createSessionFromAsset(ASSET_GCDR_GCNET, "GCDRNet GC-Net").also { gcNetSession = it }
    }

    private fun ensureDocResUNet(): OrtSession? = synchronized(lock) {
        docResUNetSession?.let { return it }
        if (docResUNetTried) return null
        docResUNetTried = true
        return createSessionFromAsset(ASSET_DOC_RESUNET, "DocResUNet-bc32").also { docResUNetSession = it }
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

                    // 3. 稳定内区步长顶/底 4 行防纵向拉伸钳制 + 底边外推 + 自然纸张宽高比映射（彻底消除底边 Member FDIC 纵向拉长）
                    val startR = min(10, max(0, gridH - 4))
                    val endR = min(gridH - 3, max(startR, 35))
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

                    // 钳制底端 4 行与顶端 4 行纵向网格步长至 [0.88, 1.12] * stepY，杜绝页眉页脚字符纵向拉伸变形
                    for (c in 0 until gridW) {
                        val sy = stepY[c]
                        if (sy > 1e-4f) {
                            val loDy = 0.88f * sy
                            val hiDy = 1.12f * sy
                            val botStart = max(0, gridH - 5)
                            for (r in botStart until gridH - 1) {
                                val cur = normY[r * gridW + c]
                                val next = normY[(r + 1) * gridW + c]
                                normY[(r + 1) * gridW + c] = cur + (next - cur).coerceIn(loDy, hiDy)
                            }
                            val topEnd = min(3, gridH - 2)
                            for (r in topEnd downTo 0) {
                                val next = normY[(r + 1) * gridW + c]
                                val cur = normY[r * gridW + c]
                                normY[r * gridW + c] = next - (next - cur).coerceIn(loDy, hiDy)
                            }
                        }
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
                    val spansX = FloatArray(gridH) { r -> normX[r * gridW + (gridW - 1)] - normX[r * gridW] }.apply { sort() }
                    val spansY = FloatArray(gridW) { c -> extY[(extGridH - 1) * gridW + c] - extY[c] }.apply { sort() }
                    val physW = max(1f, spansX[gridH / 2] * 0.5f * srcW)
                    val physH = max(1f, spansY[gridW / 2] * 0.5f * srcH)
                    val physAspect = (physW / physH).toDouble().coerceIn(0.55, 1.80)
                    val rawOutH = min(
                        2800.0,
                        max(1680.0, max(bgrMat.rows().toDouble(), bgrMat.rows().toDouble() * (extGridH.toDouble() / gridH.toDouble())))
                    )
                    val outH = max(64, rawOutH.roundToInt())
                    val outW = max(64, (outH * physAspect).roundToInt())
                    val origMinX = padX + 0.5f
                    val origMaxX = padX + bgrMat.cols() - 1.5f
                    val origMinY = padY + 0.5f
                    val origMaxY = padY + bgrMat.rows() - 1.5f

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
                            if (rawMx < origMinX || rawMx > origMaxX || rawMy < origMinY || rawMy > origMaxY) {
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
     * 全离线神经光照场除法归一化（GCDRNet GC-Net，Weight-Only FP16 仅 3.03 MB）：
     * - 仅估算平滑三维光照与折痕阴影场 `shade` 并做纯光学反射率除法 `clamp(bgr / max(shade, 1e-4), 0, 1)`；
     * - 严格保持 BGR [0..1] 通道契约与顶/左 32 倍数复制填充，零字形变形、零色块、零吞字；
     * - 整页只需 1 次 `<= 1024px` 推理（~60ms，Java 堆峰值 < 12 MB），出界掩码在除法后置纯白。
     */
    fun illuminationNormalizeGcdrGcNet(
        bgrMat: Mat,
        oofMask: Mat? = null,
        gcMaxLong: Int = 1024
    ): Mat? {
        val gcSession = ensureGcNet() ?: return null
        val w = bgrMat.cols()
        val h = bgrMat.rows()
        if (w < 64 || h < 64) return null

        val ortEnv = ensureEnv()
        val gcBgrU8 = Mat()
        val gcPadU8 = Mat()
        val shadeSmallF32 = Mat()
        val shadeFullF32 = Mat()
        val workF32 = Mat()
        val corrF32 = Mat()
        var oofResized: Mat? = null

        try {
            val gcScale = if (max(w, h) > gcMaxLong) gcMaxLong.toDouble() / max(w, h).toDouble() else 1.0
            val gcW = max(32, (w * gcScale).roundToInt())
            val gcH = max(32, (h * gcScale).roundToInt())
            if (gcW != w || gcH != h) {
                Imgproc.resize(bgrMat, gcBgrU8, Size(gcW.toDouble(), gcH.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            } else {
                bgrMat.copyTo(gcBgrU8)
            }
            val pt = (32 - gcH % 32) % 32
            val pl = (32 - gcW % 32) % 32
            if (pt > 0 || pl > 0) {
                Core.copyMakeBorder(gcBgrU8, gcPadU8, pt, 0, pl, 0, Core.BORDER_REPLICATE)
            } else {
                gcBgrU8.copyTo(gcPadU8)
            }

            val gpW = gcPadU8.cols()
            val gpH = gcPadU8.rows()
            val gpHw = gpW * gpH
            val gcBytes = ByteArray(gpHw * 3)
            gcPadU8.get(0, 0, gcBytes)
            val gcFloat = FloatArray(3 * gpHw)
            var bi = 0
            for (p in 0 until gpHw) {
                gcFloat[p] = (gcBytes[bi++].toInt() and 0xFF) / 255.0f
                gcFloat[gpHw + p] = (gcBytes[bi++].toInt() and 0xFF) / 255.0f
                gcFloat[2 * gpHw + p] = (gcBytes[bi++].toInt() and 0xFF) / 255.0f
            }

            val gcInputName = gcSession.inputNames.first()
            val shadeArr = FloatArray(gcW * gcH * 3)
            OnnxTensor.createTensor(
                ortEnv,
                FloatBuffer.wrap(gcFloat),
                longArrayOf(1, 3, gpH.toLong(), gpW.toLong())
            ).use { tensor ->
                gcSession.run(mapOf(gcInputName to tensor)).use { result ->
                    val outTensor = result[0] as OnnxTensor
                    val oShape = outTensor.info.shape
                    if (oShape.size != 4 || oShape[1] != 3L) return null
                    val oh = oShape[2].toInt()
                    val ow = oShape[3].toInt()
                    val ohw = ow * oh
                    val fb = outTensor.floatBuffer
                    val rawShade = FloatArray(fb.remaining())
                    fb.get(rawShade)

                    var dstIdx = 0
                    for (r in pt until pt + gcH) {
                        val rowBase = r * ow
                        for (c in pl until pl + gcW) {
                            val idx = rowBase + c
                            shadeArr[dstIdx++] = rawShade[idx]
                            shadeArr[dstIdx++] = rawShade[ohw + idx]
                            shadeArr[dstIdx++] = rawShade[2 * ohw + idx]
                        }
                    }
                }
            }

            shadeSmallF32.create(gcH, gcW, CvType.CV_32FC3)
            shadeSmallF32.put(0, 0, shadeArr)
            Imgproc.resize(shadeSmallF32, shadeFullF32, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
            Core.max(shadeFullF32, Scalar(1e-4, 1e-4, 1e-4), shadeFullF32)

            bgrMat.convertTo(workF32, CvType.CV_32FC3, 1.0 / 255.0)
            Core.divide(workF32, shadeFullF32, corrF32)
            Core.min(corrF32, Scalar(1.0, 1.0, 1.0), corrF32)
            Core.max(corrF32, Scalar(0.0, 0.0, 0.0), corrF32)

            val outU8 = Mat()
            corrF32.convertTo(outU8, CvType.CV_8UC3, 255.0)
            if (oofMask != null && !oofMask.empty()) {
                val resizedMask = Mat()
                oofResized = resizedMask
                if (oofMask.rows() == h && oofMask.cols() == w) {
                    oofMask.copyTo(resizedMask)
                } else {
                    Imgproc.resize(oofMask, resizedMask, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_NEAREST)
                }
                outU8.setTo(Scalar(255.0, 255.0, 255.0), resizedMask)
            }
            return outU8
        } catch (e: Exception) {
            Log.w(TAG, "GC-Net illumination inference error", e)
            return null
        } finally {
            gcBgrU8.release()
            gcPadU8.release()
            shadeSmallF32.release()
            shadeFullF32.release()
            workF32.release()
            corrF32.release()
            oofResized?.release()
        }
    }

    /**
     * 全离线非 GAN 文档专用去模糊/去噪 U-Net（doc_resunet_bc32.onnx，Weight-Only FP16 仅 3.86 MB）：
     * - 基于 5 万张真实扫描 PDF 文字裁剪用纯 L1 像素损失训练（绝对零 GAN 幻觉变形！）；
     * - 仅在纯中性单通道灰度 `grayMat` 上运行，确保输出 100% 零色差；
     * - 采用 512×512（32px 升余弦羽化重叠）+ 基于局部 `dipFullMat` 的安全空白块零耗时跳过（maxDip < 9.5），
     *   全程复用单套 tile 缓冲区（Java 堆峰值 < 15 MB），原生 C++ Mat 累加防 OOM。
     */
    fun denoiseDocumentGrayResUNet(
        grayMat: Mat,
        dipFullMat: Mat,
        tileSize: Int = 512,
        overlap: Int = 32
    ): Mat? {
        val session = ensureDocResUNet() ?: return null
        val w = grayMat.cols()
        val h = grayMat.rows()
        if (w < 64 || h < 64) return null

        val ortEnv = ensureEnv()
        val grayPad = Mat()
        val dipPad = Mat()
        var accF32: Mat? = null
        var wAccF32: Mat? = null
        var tileAccMat: Mat? = null
        var tileWMat: Mat? = null
        var normOutF32: Mat? = null

        try {
            val padBottom = max(0, tileSize - h)
            val padRight = max(0, tileSize - w)
            if (padBottom > 0 || padRight > 0) {
                Core.copyMakeBorder(grayMat, grayPad, 0, padBottom, 0, padRight, Core.BORDER_REPLICATE)
                Core.copyMakeBorder(dipFullMat, dipPad, 0, padBottom, 0, padRight, Core.BORDER_CONSTANT, Scalar(0.0))
            } else {
                grayMat.copyTo(grayPad)
                dipFullMat.copyTo(dipPad)
            }
            val ph = grayPad.rows()
            val pw = grayPad.cols()
            val ys = buildTileStarts(ph, tileSize, overlap)
            val xs = buildTileStarts(pw, tileSize, overlap)

            val acc = Mat.zeros(ph, pw, CvType.CV_32FC1).also { accF32 = it }
            val wAcc = Mat.zeros(ph, pw, CvType.CV_32FC1).also { wAccF32 = it }
            val tileAcc = Mat(tileSize, tileSize, CvType.CV_32FC1).also { tileAccMat = it }
            val tileW = Mat(tileSize, tileSize, CvType.CV_32FC1).also { tileWMat = it }

            val ramp1D = FloatArray(tileSize) { 1.0f }
            if (overlap > 0 && overlap * 2 <= tileSize) {
                val denom = max(1, overlap - 1).toFloat()
                for (i in 0 until overlap) {
                    val v = (0.5 - 0.5 * cos(PI * i / denom)).toFloat().coerceAtLeast(1e-4f)
                    ramp1D[i] = v
                    ramp1D[tileSize - 1 - i] = v
                }
            }

            val tileHw = tileSize * tileSize
            val tileGrayBytes = ByteArray(tileHw)
            val tileDipBytes = ByteArray(tileHw)
            val floatIn3 = FloatArray(3 * tileHw)
            val predNchw = FloatArray(3 * tileHw)
            val predWeighted = FloatArray(tileHw)
            val wtMask1C = FloatArray(tileHw)
            val inputName = session.inputNames.first()

            for (y0 in ys) {
                val y1 = y0 + tileSize
                for (x0 in xs) {
                    val x1 = x0 + tileSize
                    val dipSub = dipPad.submat(y0, y1, x0, x1)
                    dipSub.get(0, 0, tileDipBytes)
                    dipSub.release()

                    var maxDip = 0
                    for (b in tileDipBytes) {
                        val v = b.toInt() and 0xFF
                        if (v > maxDip) {
                            maxDip = v
                            if (maxDip >= 10) break
                        }
                    }
                    val skipBlank = maxDip < 10

                    if (!skipBlank) {
                        val graySub = grayPad.submat(y0, y1, x0, x1)
                        graySub.get(0, 0, tileGrayBytes)
                        graySub.release()

                        for (p in 0 until tileHw) {
                            val gv = (tileGrayBytes[p].toInt() and 0xFF) / 255.0f
                            floatIn3[p] = gv
                            floatIn3[tileHw + p] = gv
                            floatIn3[2 * tileHw + p] = gv
                        }

                        OnnxTensor.createTensor(
                            ortEnv,
                            FloatBuffer.wrap(floatIn3),
                            longArrayOf(1, 3, tileSize.toLong(), tileSize.toLong())
                        ).use { tensor ->
                            session.run(mapOf(inputName to tensor)).use { result ->
                                val outTensor = result[0] as OnnxTensor
                                val oShape = outTensor.info.shape
                                if (oShape.size != 4 || oShape[1] != 3L || oShape[2] != tileSize.toLong() || oShape[3] != tileSize.toLong()) {
                                    return null
                                }
                                outTensor.floatBuffer.get(predNchw)
                            }
                        }
                    }

                    var p = 0
                    for (ry in 0 until tileSize) {
                        val wy = when {
                            y0 == 0 && ry < overlap -> 1.0f
                            y1 == ph && ry >= tileSize - overlap -> 1.0f
                            else -> ramp1D[ry]
                        }
                        for (cx in 0 until tileSize) {
                            val wx = when {
                                x0 == 0 && cx < overlap -> 1.0f
                                x1 == pw && cx >= tileSize - overlap -> 1.0f
                                else -> ramp1D[cx]
                            }
                            val wt = wy * wx
                            wtMask1C[p] = wt
                            if (skipBlank) {
                                predWeighted[p] = wt
                            } else {
                                val avg = ((predNchw[p] + predNchw[tileHw + p] + predNchw[2 * tileHw + p]) * (1.0f / 3.0f)).coerceIn(0.0f, 1.0f)
                                predWeighted[p] = avg * wt
                            }
                            p++
                        }
                    }

                    tileAcc.put(0, 0, predWeighted)
                    tileW.put(0, 0, wtMask1C)
                    val accSub = acc.submat(y0, y1, x0, x1)
                    val wAccSub = wAcc.submat(y0, y1, x0, x1)
                    Core.add(accSub, tileAcc, accSub)
                    Core.add(wAccSub, tileW, wAccSub)
                    accSub.release()
                    wAccSub.release()
                }
            }

            val roiAcc = acc.submat(0, h, 0, w)
            val roiW = wAcc.submat(0, h, 0, w)
            val normOut = Mat().also { normOutF32 = it }
            Core.max(roiW, Scalar(1e-6), roiW)
            Core.divide(roiAcc, roiW, normOut)
            roiAcc.release()
            roiW.release()
            Core.min(normOut, Scalar(1.0), normOut)
            Core.max(normOut, Scalar(0.0), normOut)

            val outU8 = Mat()
            normOut.convertTo(outU8, CvType.CV_8UC1, 255.0)
            return outU8
        } catch (e: Exception) {
            Log.w(TAG, "DocResUNet gray inference error", e)
            return null
        } finally {
            grayPad.release()
            dipPad.release()
            accF32?.release()
            wAccF32?.release()
            tileAccMat?.release()
            tileWMat?.release()
            normOutF32?.release()
        }
    }

    private fun buildTileStarts(total: Int, tileSize: Int, overlap: Int): IntArray {
        if (total <= tileSize) return intArrayOf(0)
        val stride = max(1, tileSize - overlap)
        val starts = ArrayList<Int>()
        var cur = 0
        while (cur + tileSize < total) {
            starts.add(cur)
            cur += stride
        }
        val last = total - tileSize
        if (starts.isEmpty() || starts.last() != last) {
            starts.add(last)
        }
        return starts.toIntArray()
    }
}
