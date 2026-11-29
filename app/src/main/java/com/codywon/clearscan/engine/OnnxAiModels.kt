package com.codywon.clearscan.engine

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Half
import android.util.Log
import com.codywon.clearscan.data.QuadPoint
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min

/**
 * 本地离线 ONNX AI 引擎：
 * 1. DocAligner (lcnet100_h_e_bifpn_256_fp32.onnx): 复杂背景下精准预测文档四角
 * 2. UVDoc (uvdoc.onnx, FP16): 预测弯曲书页/褶皱纸张的 45x31 UV 展平网格，配合 OpenCV remap 极速拉直
 * 若模型资产未打包或设备异常，自动优雅降级，保证 App 100% 稳定运行。
 */
class OnnxAiModels(private val context: Context) {

    companion object {
        private const val TAG = "OnnxAiModels"
        private const val ASSET_DOCALIGNER = "models/lcnet100_h_e_bifpn_256_fp32.onnx"
        private const val ASSET_UVDOC = "models/uvdoc.onnx"
    }

    private val lock = Any()
    private var env: OrtEnvironment? = null
    private var docAlignerSession: OrtSession? = null
    private var uvDocSession: OrtSession? = null
    private var docAlignerTried = false
    private var uvDocTried = false

    val isDocAlignerReady: Boolean
        get() = assetExists(ASSET_DOCALIGNER)

    val isUvDocReady: Boolean
        get() = assetExists(ASSET_UVDOC)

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
     * 使用 UVDoc FP16 ONNX 模型预测弯曲文档的 (2, 45, 31) UV 坐标网格并双三次重采样展平。
     * 返回新分配的 Mat，调用方负责 release()。
     */
    fun dewarpBgr(bgrMat: Mat): Mat? {
        val session = ensureUvDoc() ?: return null
        val inW = 488
        val inH = 712
        val rgbSmall = Mat()
        val bgrSmall = Mat()
        try {
            Imgproc.resize(bgrMat, bgrSmall, Size(inW.toDouble(), inH.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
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

                    val gridXArr = FloatArray(gridCount)
                    val gridYArr = FloatArray(gridCount)
                    val srcW = bgrMat.cols().toFloat()
                    val srcH = bgrMat.rows().toFloat()

                    val outByteBuf = outTensor.byteBuffer.order(ByteOrder.nativeOrder())
                    if (outTensor.info.type == OnnxJavaType.FLOAT16) {
                        val outShort = outByteBuf.asShortBuffer()
                        for (i in 0 until gridCount) {
                            val nx = Half.toFloat(outShort.get(i))
                            gridXArr[i] = (nx + 1.0f) * 0.5f * (srcW - 1.0f)
                        }
                        for (i in 0 until gridCount) {
                            val ny = Half.toFloat(outShort.get(gridCount + i))
                            gridYArr[i] = (ny + 1.0f) * 0.5f * (srcH - 1.0f)
                        }
                    } else {
                        val outFloat = outByteBuf.asFloatBuffer()
                        for (i in 0 until gridCount) {
                            val nx = outFloat.get(i)
                            gridXArr[i] = (nx + 1.0f) * 0.5f * (srcW - 1.0f)
                        }
                        for (i in 0 until gridCount) {
                            val ny = outFloat.get(gridCount + i)
                            gridYArr[i] = (ny + 1.0f) * 0.5f * (srcH - 1.0f)
                        }
                    }

                    val gridXMat = Mat(gridH, gridW, CvType.CV_32FC1)
                    val gridYMat = Mat(gridH, gridW, CvType.CV_32FC1)
                    val mapX = Mat()
                    val mapY = Mat()
                    val unwarped = Mat()
                    try {
                        gridXMat.put(0, 0, gridXArr)
                        gridYMat.put(0, 0, gridYArr)
                        val fullSize = Size(bgrMat.cols().toDouble(), bgrMat.rows().toDouble())
                        Imgproc.resize(gridXMat, mapX, fullSize, 0.0, 0.0, Imgproc.INTER_CUBIC)
                        Imgproc.resize(gridYMat, mapY, fullSize, 0.0, 0.0, Imgproc.INTER_CUBIC)
                        Imgproc.remap(bgrMat, unwarped, mapX, mapY, Imgproc.INTER_CUBIC, Core.BORDER_REPLICATE)
                        return unwarped
                    } catch (e: Exception) {
                        unwarped.release()
                        throw e
                    } finally {
                        gridXMat.release()
                        gridYMat.release()
                        mapX.release()
                        mapY.release()
                    }
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "UVDoc dewarp inference error", e)
            return null
        } finally {
            rgbSmall.release()
            bgrSmall.release()
        }
    }
}
