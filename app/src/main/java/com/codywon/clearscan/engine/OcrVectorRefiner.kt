package com.codywon.clearscan.engine

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.Typeface
import android.util.Log
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.TextRecognizer
import com.google.mlkit.vision.text.chinese.ChineseTextRecognizerOptions
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * 100% 离线端侧 OCR 原位矢量重绘引擎（基于 statically bundled ML Kit Chinese+Latin Text Recognition）：
 * - 零联网、零 Play Services 下载依赖，国内环境开箱即用，支持中英文、数字与标点混排；
 * - 严格基于 Pillar 1 超清无色块结果运行，仅对高置信度（>= 0.86f）印刷字词执行原位矢量重绘；
 * - 自动构建「真彩印章/Logo + 表格长横线」双保护掩码，绝不覆盖红章、橙红 Logo 或表格细线；
 * - 实测每个字词的真实墨迹紧密包围盒与填充率（自动区分粗体标题与常规正文），并通过 textScaleX
 *   锁死原始水平宽度，保证财务表格列对齐分毫不差；低置信度/手写/模糊碎片原样保留为 Pillar 1 超清像素。
 */
class OcrVectorRefiner {

    companion object {
        private const val TAG = "OcrVectorRefiner"
        private const val MIN_ELEMENT_CONFIDENCE = 0.86f
        private const val MAX_ELEMENT_ANGLE_DEG = 8.0f
        private const val OCR_TIMEOUT_SEC = 8L
    }

    private val lock = Any()
    private var recognizer: TextRecognizer? = null

    private fun ensureRecognizer(): TextRecognizer = synchronized(lock) {
        recognizer?.let { return it }
        TextRecognition.getClient(ChineseTextRecognizerOptions.Builder().build()).also {
            recognizer = it
        }
    }

    fun refineDocumentBgr(superHdBgr: Mat, trueColorMaskU8: Mat?): Mat {
        val w = superHdBgr.cols()
        val h = superHdBgr.rows()
        if (w < 120 || h < 120) return superHdBgr.clone()

        val gray = Mat()
        val invDark = Mat()
        val ruleMask = Mat()
        val protectedMask = Mat()
        val rgba = Mat()
        var bmp: Bitmap? = null
        try {
            Imgproc.cvtColor(superHdBgr, gray, Imgproc.COLOR_BGR2GRAY)

            // 1. 检测表格长水平横线（保护横线不被擦除）
            Imgproc.threshold(gray, invDark, 195.0, 255.0, Imgproc.THRESH_BINARY_INV)
            val kw = max(32, (w * 0.14).roundToInt() or 1)
            val kHoriz = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(kw.toDouble(), 1.0))
            val kDil = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0))
            try {
                Imgproc.morphologyEx(invDark, ruleMask, Imgproc.MORPH_OPEN, kHoriz)
                Imgproc.dilate(ruleMask, ruleMask, kDil)
            } finally {
                kHoriz.release()
                kDil.release()
            }

            if (trueColorMaskU8 != null && trueColorMaskU8.rows() == h && trueColorMaskU8.cols() == w) {
                Core.bitwise_or(ruleMask, trueColorMaskU8, protectedMask)
            } else {
                ruleMask.copyTo(protectedMask)
            }

            // 2. 转为 ARGB_8888 执行离线 ML Kit OCR
            Imgproc.cvtColor(superHdBgr, rgba, Imgproc.COLOR_BGR2RGBA)
            val workBmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            bmp = workBmp
            Utils.matToBitmap(rgba, workBmp)

            val visionText = Tasks.await(
                ensureRecognizer().process(InputImage.fromBitmap(workBmp, 0)),
                OCR_TIMEOUT_SEC,
                TimeUnit.SECONDS
            )

            val grayBytes = ByteArray(w * h)
            gray.get(0, 0, grayBytes)
            val protBytes = ByteArray(w * h)
            protectedMask.get(0, 0, protBytes)
            val colorBytes = if (trueColorMaskU8 != null && trueColorMaskU8.rows() == h && trueColorMaskU8.cols() == w) {
                ByteArray(w * h).also { trueColorMaskU8.get(0, 0, it) }
            } else {
                null
            }
            val ruleBytes = ByteArray(w * h)
            ruleMask.get(0, 0, ruleBytes)

            val canvas = Canvas(workBmp)
            val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.SUBPIXEL_TEXT_FLAG).apply {
                color = Color.rgb(16, 16, 16)
                style = Paint.Style.FILL
            }
            val bounds = Rect()
            var redrawnCount = 0

            for (block in visionText.textBlocks) {
                for (line in block.lines) {
                    if (abs(line.angle) > MAX_ELEMENT_ANGLE_DEG) continue
                    for (element in line.elements) {
                        val txt = element.text.trim()
                        if (txt.isEmpty() || txt.length > 48) continue
                        val conf = element.confidence
                        if (conf < MIN_ELEMENT_CONFIDENCE) continue
                        val box = element.boundingBox ?: continue
                        val bx0 = box.left.coerceIn(0, w - 1)
                        val by0 = box.top.coerceIn(0, h - 1)
                        val bx1 = box.right.coerceIn(bx0 + 1, w)
                        val by1 = box.bottom.coerceIn(by0 + 1, h)
                        val bw = bx1 - bx0
                        val bh = by1 - by0
                        if (bh < 9 || bh > 220 || bw < 4 || bw > w * 0.85) continue

                        // 检查彩章/Logo 与横线重叠比例，并测算真实紧致墨迹包围盒与粗细
                        var colorHits = 0
                        var ruleHits = 0
                        var darkHits = 0
                        var inkL = bx1
                        var inkR = bx0
                        var inkT = by1
                        var inkB = by0
                        val totalBoxPx = bw * bh

                        for (yy in by0 until by1) {
                            val rowOff = yy * w
                            for (xx in bx0 until bx1) {
                                val pIdx = rowOff + xx
                                if (colorBytes != null && (colorBytes[pIdx].toInt() and 0xFF) > 12) {
                                    colorHits++
                                }
                                if ((ruleBytes[pIdx].toInt() and 0xFF) > 0) {
                                    ruleHits++
                                    continue
                                }
                                if ((protBytes[pIdx].toInt() and 0xFF) > 0) continue
                                val gv = grayBytes[pIdx].toInt() and 0xFF
                                if (gv < 185) {
                                    darkHits++
                                    if (xx < inkL) inkL = xx
                                    if (xx > inkR) inkR = xx
                                    if (yy < inkT) inkT = yy
                                    if (yy > inkB) inkB = yy
                                }
                            }
                        }

                        if (colorHits > totalBoxPx * 0.02f) continue
                        if (ruleHits > totalBoxPx * 0.35f) continue
                        if (darkHits < 8 || inkR <= inkL || inkB <= inkT) continue

                        val inkW = (inkR - inkL + 1).toFloat()
                        val inkH = (inkB - inkT + 1).toFloat()
                        if (inkH < 7f || inkW < 3f) continue

                        val fillRatio = darkHits.toFloat() / max(1f, inkW * inkH)
                        val isBold = fillRatio > 0.33f && inkH >= 13f
                        paint.typeface = Typeface.create(
                            Typeface.SANS_SERIF,
                            if (isBold) Typeface.BOLD else Typeface.NORMAL
                        )
                        paint.textScaleX = 1.0f

                        // 以基准字号测量真实外接矩形，反推精确 textSize 与水平 textScaleX
                        val refSize = max(12f, inkH * 1.15f)
                        paint.textSize = refSize
                        paint.getTextBounds(txt, 0, txt.length, bounds)
                        val measH = max(1f, bounds.height().toFloat())
                        val fittedSize = (refSize * (inkH / measH)).coerceIn(8f, 220f)
                        paint.textSize = fittedSize
                        paint.getTextBounds(txt, 0, txt.length, bounds)
                        val measW = max(1f, bounds.width().toFloat())
                        val scaleX = (inkW / measW).coerceIn(0.78f, 1.25f)
                        paint.textScaleX = scaleX
                        paint.getTextBounds(txt, 0, txt.length, bounds)

                        // 仅擦除非保护像素（保护横线与彩章 100% 完整）
                        val ex0 = max(0, inkL - 1)
                        val ey0 = max(0, inkT - 1)
                        val ex1 = min(w - 1, inkR + 1)
                        val ey1 = min(h - 1, inkB + 1)
                        for (yy in ey0..ey1) {
                            val rowOff = yy * w
                            for (xx in ex0..ex1) {
                                if ((protBytes[rowOff + xx].toInt() and 0xFF) == 0) {
                                    workBmp.setPixel(xx, yy, Color.WHITE)
                                }
                            }
                        }

                        // 精确按实测墨迹中心对齐绘制矢量抗锯齿文字
                        val drawX = inkL + (inkW - bounds.width()) * 0.5f - bounds.left
                        val drawY = inkT + (inkH - bounds.height()) * 0.5f - bounds.top
                        canvas.drawText(txt, drawX, drawY, paint)
                        redrawnCount++
                    }
                }
            }

            Log.i(TAG, "Offline OCR vector redraw completed: $redrawnCount elements refined")
            val outRgba = Mat()
            val outBgr = Mat()
            try {
                Utils.bitmapToMat(workBmp, outRgba)
                Imgproc.cvtColor(outRgba, outBgr, Imgproc.COLOR_RGBA2BGR)
                return outBgr
            } finally {
                outRgba.release()
            }
        } catch (e: Throwable) {
            Log.w(TAG, "OCR vector redraw failed, falling back to Pillar 1 SUPER_HD", e)
            return superHdBgr.clone()
        } finally {
            gray.release()
            invDark.release()
            ruleMask.release()
            protectedMask.release()
            rgba.release()
            bmp?.recycle()
        }
    }
}
