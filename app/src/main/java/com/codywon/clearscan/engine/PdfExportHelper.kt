package com.codywon.clearscan.engine

import android.content.ClipData
import android.content.ClipboardManager
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.pdf.PdfDocument
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import androidx.core.content.FileProvider
import com.codywon.clearscan.data.PdfLayout
import com.codywon.clearscan.data.PdfQuality
import java.io.File
import java.io.FileOutputStream
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * 原生高清 PDF 与无损 PNG 导出 / 复制 / 分享助手：
 * - PDF：支持 A4 标准留白、A4 满幅、原图比例，支持系统分享 / 保存至 Download/ClearScan / 外部预览
 * - PNG：支持无损高清 PNG 保存到系统相册（Pictures/ClearScan）、一键复制图片到剪贴板（微信/飞书直粘）、直接分享 PNG
 */
object PdfExportHelper {

    private const val A4_PT_W = 595
    private const val A4_PT_H = 842

    fun exportToCachePdf(
        context: Context,
        title: String,
        imageFiles: List<File>,
        layout: PdfLayout,
        quality: PdfQuality
    ): File {
        require(imageFiles.isNotEmpty()) { "没有可导出的页面" }
        val safeName = sanitizeName(title)
        val outDir = File(context.cacheDir, "shared_pdfs").apply { mkdirs() }
        val outFile = File(outDir, "$safeName.pdf")

        val pdf = PdfDocument()
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)

        try {
            imageFiles.forEachIndexed { index, imgFile ->
                val bmp = decodeScaledBitmap(imgFile, quality.maxSide) ?: return@forEachIndexed
                try {
                    val iw = bmp.width
                    val ih = bmp.height
                    val pageW: Int
                    val pageH: Int
                    val drawRect: RectF

                    when (layout) {
                        PdfLayout.ORIGINAL -> {
                            pageW = iw
                            pageH = ih
                            drawRect = RectF(0f, 0f, iw.toFloat(), ih.toFloat())
                        }
                        PdfLayout.A4_FIT, PdfLayout.A4_FULL -> {
                            val landscape = iw > ih * 1.08f
                            val scaleDpi = when (quality) {
                                PdfQuality.STANDARD -> 2.0f
                                PdfQuality.HIGH -> 2.8f
                                PdfQuality.LOSSLESS -> 3.5f
                            }
                            pageW = ((if (landscape) A4_PT_H else A4_PT_W) * scaleDpi).roundToInt()
                            pageH = ((if (landscape) A4_PT_W else A4_PT_H) * scaleDpi).roundToInt()
                            val margin = if (layout == PdfLayout.A4_FULL) 0f else (18f * scaleDpi)
                            val availW = pageW - 2f * margin
                            val availH = pageH - 2f * margin
                            val fitScale = min(availW / iw.toFloat(), availH / ih.toFloat())
                            val dw = iw * fitScale
                            val dh = ih * fitScale
                            val left = (pageW - dw) / 2f
                            val top = (pageH - dh) / 2f
                            drawRect = RectF(left, top, left + dw, top + dh)
                        }
                    }

                    val pageInfo = PdfDocument.PageInfo.Builder(pageW, pageH, index + 1).create()
                    val page = pdf.startPage(pageInfo)
                    val canvas: Canvas = page.canvas
                    canvas.drawColor(Color.WHITE)
                    canvas.drawBitmap(bmp, null, drawRect, paint)
                    pdf.finishPage(page)
                } finally {
                    bmp.recycle()
                }
            }

            FileOutputStream(outFile).use { fos ->
                pdf.writeTo(fos)
            }
        } finally {
            pdf.close()
        }
        return outFile
    }

    /**
     * 将扫描成品准备为无损高清 PNG 文件（若源文件已是 PNG 直接零损拷贝，否则解码转无损 PNG）。
     */
    fun exportPageToCachePng(context: Context, srcImageFile: File, displayName: String): File {
        require(srcImageFile.exists()) { "成品图像文件不存在" }
        val safeName = sanitizeName(displayName)
        val outDir = File(context.cacheDir, "shared_pngs").apply { mkdirs() }
        val outFile = File(outDir, "$safeName.png")
        if (srcImageFile.extension.equals("png", ignoreCase = true)) {
            srcImageFile.copyTo(outFile, overwrite = true)
            return outFile
        }
        val bmp = BitmapFactory.decodeFile(srcImageFile.absolutePath)
            ?: error("无法解码扫描成品图")
        try {
            FileOutputStream(outFile).use { out ->
                bmp.compress(Bitmap.CompressFormat.PNG, 100, out)
            }
        } finally {
            bmp.recycle()
        }
        return outFile
    }

    /**
     * 保存高清无损 PNG 到系统相册 Pictures/ClearScan（无需额外存储权限，相册立即可见）。
     */
    fun savePngToGallery(context: Context, srcImageFile: File, displayName: String): String {
        val pngFile = exportPageToCachePng(context, srcImageFile, displayName)
        val fileName = pngFile.name
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
                put(MediaStore.Images.Media.MIME_TYPE, "image/png")
                put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/ClearScan")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val resolver = context.contentResolver
            val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                ?: error("无法写入系统相册")
            resolver.openOutputStream(uri)?.use { out ->
                pngFile.inputStream().use { it.copyTo(out) }
            }
            values.clear()
            values.put(MediaStore.Images.Media.IS_PENDING, 0)
            resolver.update(uri, values, null, null)
            return "相册/ClearScan/$fileName"
        } else {
            val dir = File(
                Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES),
                "ClearScan"
            ).apply { mkdirs() }
            val dest = File(dir, fileName)
            pngFile.copyTo(dest, overwrite = true)
            return dest.absolutePath
        }
    }

    /**
     * 复制高清无损 PNG 到系统剪贴板（微信、QQ、飞书、备忘录等输入框可直接粘贴发送高清图）。
     */
    fun copyPngToClipboard(context: Context, srcImageFile: File, displayName: String) {
        val pngFile = exportPageToCachePng(context, srcImageFile, displayName)
        val uri = getContentUri(context, pngFile)
        val clipboard = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        val clip = ClipData.newUri(context.contentResolver, "ClearScan 高清 PNG", uri)
        clipboard.setPrimaryClip(clip)
    }

    /**
     * 通过系统分享直接发送高清无损 PNG 图片。
     */
    fun sharePng(context: Context, srcImageFile: File, displayName: String) {
        val pngFile = exportPageToCachePng(context, srcImageFile, displayName)
        val uri = getContentUri(context, pngFile)
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = "image/png"
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_TITLE, pngFile.name)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        context.startActivity(Intent.createChooser(intent, "分享高清 PNG 图片到…"))
    }

    fun getContentUri(context: Context, file: File): Uri {
        return FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
    }

    fun sharePdf(context: Context, pdfFile: File, title: String) {
        val uri = getContentUri(context, pdfFile)
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = "application/pdf"
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, title)
            putExtra(Intent.EXTRA_TITLE, pdfFile.name)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        context.startActivity(Intent.createChooser(intent, "分享 PDF 到…"))
    }

    fun openPdfExternal(context: Context, pdfFile: File) {
        val uri = getContentUri(context, pdfFile)
        val intent = Intent(Intent.ACTION_VIEW).apply {
            setDataAndType(uri, "application/pdf")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        context.startActivity(Intent.createChooser(intent, "选择 PDF 阅读器打开"))
    }

    fun savePdfToDownloads(context: Context, pdfFile: File): String {
        val fileName = pdfFile.name
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Downloads.DISPLAY_NAME, fileName)
                put(MediaStore.Downloads.MIME_TYPE, "application/pdf")
                put(MediaStore.Downloads.RELATIVE_PATH, "${Environment.DIRECTORY_DOWNLOADS}/ClearScan")
                put(MediaStore.Downloads.IS_PENDING, 1)
            }
            val resolver = context.contentResolver
            val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                ?: error("无法创建下载文件")
            resolver.openOutputStream(uri)?.use { out ->
                pdfFile.inputStream().use { it.copyTo(out) }
            }
            values.clear()
            values.put(MediaStore.Downloads.IS_PENDING, 0)
            resolver.update(uri, values, null, null)
            return "Download/ClearScan/$fileName"
        } else {
            val dir = File(
                Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS),
                "ClearScan"
            ).apply { mkdirs() }
            val dest = File(dir, fileName)
            pdfFile.copyTo(dest, overwrite = true)
            return dest.absolutePath
        }
    }

    private fun sanitizeName(title: String): String =
        title.replace(Regex("[\\\\/:*?\"<>|]"), "_").trim().ifEmpty { "扫描文档" }

    private fun decodeScaledBitmap(file: File, maxSide: Int): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.absolutePath, bounds)
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null
        var sample = 1
        var longest = max(bounds.outWidth, bounds.outHeight)
        while (longest / 2 >= maxSide) {
            sample *= 2
            longest /= 2
        }
        val raw = BitmapFactory.decodeFile(
            file.absolutePath,
            BitmapFactory.Options().apply {
                inSampleSize = sample
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
        ) ?: return null
        val longNow = max(raw.width, raw.height)
        if (longNow <= maxSide) return raw
        val ratio = maxSide.toFloat() / longNow.toFloat()
        val scaled = Bitmap.createScaledBitmap(
            raw,
            max(1, (raw.width * ratio).roundToInt()),
            max(1, (raw.height * ratio).roundToInt()),
            true
        )
        if (scaled !== raw) raw.recycle()
        return scaled
    }
}
