package com.codywon.clearscan.data

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.util.Log
import com.codywon.clearscan.engine.ScannerEngine
import com.google.gson.Gson
import com.google.gson.GsonBuilder
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID

class DocumentRepository(
    private val context: Context,
    private val engine: ScannerEngine
) {
    private val gson: Gson = GsonBuilder().setPrettyPrinting().create()
    private val rootDir: File = File(context.filesDir, "clearscan_docs").apply { mkdirs() }
    private val metaFile: File = File(rootDir, "workspace.json")
    private val lock = Any()

    private var documents: MutableList<DocumentGroup> = mutableListOf()

    init {
        load()
    }

    private fun load() = synchronized(lock) {
        if (!metaFile.exists()) return@synchronized
        try {
            val parsed = gson.fromJson(metaFile.readText(Charsets.UTF_8), WorkspaceMeta::class.java)
            if (parsed != null) {
                documents = parsed.documents.mapNotNull { doc ->
                    val validPages = doc.pages.filter { originalFile(it.id).exists() }
                    if (validPages.isEmpty()) null else doc.copy(pages = validPages)
                }.toMutableList()
            }
        } catch (e: Exception) {
            Log.e("DocumentRepo", "Failed to load workspace metadata", e)
            documents = mutableListOf()
        }
    }

    private fun saveLocked() {
        val tmp = File(rootDir, "workspace.json.tmp")
        tmp.writeText(gson.toJson(WorkspaceMeta(documents.toList())), Charsets.UTF_8)
        tmp.renameTo(metaFile)
    }

    fun listDocuments(): List<DocumentGroup> = synchronized(lock) {
        documents.sortedByDescending { it.updatedAt }
    }

    fun getDocument(docId: String): DocumentGroup? = synchronized(lock) {
        documents.firstOrNull { it.id == docId }
    }

    fun pageDir(pageId: String): File = File(rootDir, "pages/$pageId").apply { mkdirs() }
    fun originalFile(pageId: String): File = File(pageDir(pageId), "original.jpg")
    fun warpedFile(pageId: String): File = File(pageDir(pageId), "warped.jpg")
    fun processedFile(pageId: String): File {
        val png = File(pageDir(pageId), "processed.png")
        if (png.exists()) return png
        val legacyJpg = File(pageDir(pageId), "processed.jpg")
        return if (legacyJpg.exists()) legacyJpg else png
    }
    fun thumbFile(pageId: String): File = File(pageDir(pageId), "thumb.jpg")

    fun createDefaultTitle(): String {
        val fmt = SimpleDateFormat("MM月dd日 HH:mm", Locale.CHINA)
        return "扫描文档 ${fmt.format(Date())}"
    }

    fun createOrAppendPagesFromFiles(
        imageFiles: List<File>,
        targetDocId: String?,
        initialOptions: EnhanceOptions = EnhanceOptions(),
        onProgress: ((current: Int, total: Int) -> Unit)? = null
    ): DocumentGroup {
        val createdPages = mutableListOf<ScanPage>()
        imageFiles.forEachIndexed { idx, srcFile ->
            onProgress?.invoke(idx + 1, imageFiles.size)
            val bmp = engine.decodeOrientedBitmapFromFile(srcFile, maxLongSide = 3200) ?: return@forEachIndexed
            try {
                createdPages += ingestBitmap(bmp, initialOptions)
            } finally {
                bmp.recycle()
            }
        }
        return commitNewPages(createdPages, targetDocId)
    }

    fun createOrAppendPagesFromUris(
        uris: List<Uri>,
        targetDocId: String?,
        initialOptions: EnhanceOptions = EnhanceOptions(),
        onProgress: ((current: Int, total: Int) -> Unit)? = null
    ): DocumentGroup {
        val createdPages = mutableListOf<ScanPage>()
        uris.forEachIndexed { idx, uri ->
            onProgress?.invoke(idx + 1, uris.size)
            val bmp = engine.decodeOrientedBitmapFromUri(context, uri, maxLongSide = 3200) ?: return@forEachIndexed
            try {
                createdPages += ingestBitmap(bmp, initialOptions)
            } finally {
                bmp.recycle()
            }
        }
        return commitNewPages(createdPages, targetDocId)
    }

    private fun ingestBitmap(origBmp: Bitmap, options: EnhanceOptions): ScanPage {
        val pageId = UUID.randomUUID().toString().replace("-", "").take(12)
        saveBitmapJpeg(origBmp, originalFile(pageId), 94)

        val det = engine.detectDocumentQuad(origBmp, useAi = true)
        val result = engine.processFullPipeline(origBmp, det.quad, options)
        try {
            saveBitmapJpeg(result.warped, warpedFile(pageId), 92)
            saveBitmapPng(result.processed, File(pageDir(pageId), "processed.png"))
            val thumb = engine.makeThumbnail(result.processed, 480)
            try {
                saveBitmapJpeg(thumb, thumbFile(pageId), 86)
            } finally {
                if (thumb !== result.processed) thumb.recycle()
            }
            val now = System.currentTimeMillis()
            val savedQuad = result.effectiveQuad ?: det.quad
            val savedSource = if (result.effectiveQuad != null && result.effectiveQuad != det.quad) {
                "uvdoc_homography"
            } else {
                det.source
            }
            return ScanPage(
                id = pageId,
                createdAt = now,
                updatedAt = now,
                quad = savedQuad,
                detectSource = savedSource,
                options = options,
                width = result.processed.width,
                height = result.processed.height,
                processMs = result.processMs,
                dewarpEngine = result.dewarpEngine
            )
        } finally {
            result.warped.recycle()
            result.processed.recycle()
        }
    }

    private fun commitNewPages(createdPages: List<ScanPage>, targetDocId: String?): DocumentGroup = synchronized(lock) {
        require(createdPages.isNotEmpty()) { "未能解码任何有效图像" }
        val now = System.currentTimeMillis()
        if (targetDocId != null) {
            val idx = documents.indexOfFirst { it.id == targetDocId }
            if (idx >= 0) {
                val updated = documents[idx].copy(
                    updatedAt = now,
                    pages = documents[idx].pages + createdPages
                )
                documents[idx] = updated
                saveLocked()
                return@synchronized updated
            }
        }
        val newDoc = DocumentGroup(
            id = UUID.randomUUID().toString().replace("-", "").take(10),
            title = createDefaultTitle(),
            createdAt = now,
            updatedAt = now,
            pages = createdPages
        )
        documents.add(0, newDoc)
        saveLocked()
        newDoc
    }

    fun reprocessPage(
        docId: String,
        pageId: String,
        newQuad: List<QuadPoint>? = null,
        newDetectSource: String? = null,
        newOptions: EnhanceOptions? = null
    ): DocumentGroup? {
        val currentDoc = getDocument(docId) ?: return null
        val page = currentDoc.pages.firstOrNull { it.id == pageId } ?: return null
        val origFile = originalFile(pageId)
        val origBmp = engine.decodeOrientedBitmapFromFile(origFile, maxLongSide = 3200) ?: return null

        val targetQuad = newQuad ?: page.quad
        val targetOpts = newOptions ?: page.options
        val targetSource = newDetectSource ?: if (newQuad != null) "manual" else page.detectSource

        val result = engine.processFullPipeline(
            origBitmap = origBmp,
            quadNorm = targetQuad,
            opts = targetOpts,
            allowUvDoc = (targetSource != "manual")
        )
        origBmp.recycle()

        try {
            saveBitmapJpeg(result.warped, warpedFile(pageId), 92)
            saveBitmapPng(result.processed, File(pageDir(pageId), "processed.png"))
            val thumb = engine.makeThumbnail(result.processed, 480)
            try {
                saveBitmapJpeg(thumb, thumbFile(pageId), 86)
            } finally {
                if (thumb !== result.processed) thumb.recycle()
            }
            val now = System.currentTimeMillis()
            val finalQuad = if (targetSource == "manual") targetQuad else (result.effectiveQuad ?: targetQuad)
            val updatedPage = page.copy(
                updatedAt = now,
                quad = finalQuad,
                detectSource = targetSource,
                options = targetOpts,
                width = result.processed.width,
                height = result.processed.height,
                processMs = result.processMs,
                dewarpEngine = result.dewarpEngine
            )
            return synchronized(lock) {
                val dIdx = documents.indexOfFirst { it.id == docId }
                if (dIdx < 0) return@synchronized null
                val d = documents[dIdx]
                val newPages = d.pages.map { if (it.id == pageId) updatedPage else it }
                val updatedDoc = d.copy(updatedAt = now, pages = newPages)
                documents[dIdx] = updatedDoc
                saveLocked()
                updatedDoc
            }
        } finally {
            result.warped.recycle()
            result.processed.recycle()
        }
    }

    fun redetectPageQuad(docId: String, pageId: String, useAi: Boolean): List<QuadPoint>? {
        val origBmp = engine.decodeOrientedBitmapFromFile(originalFile(pageId), maxLongSide = 2200) ?: return null
        return try {
            engine.detectDocumentQuad(origBmp, useAi = useAi).quad
        } finally {
            origBmp.recycle()
        }
    }

    fun applyOptionsToAllPages(
        docId: String,
        sourceOptions: EnhanceOptions,
        onProgress: ((current: Int, total: Int) -> Unit)? = null
    ): DocumentGroup? {
        val doc = getDocument(docId) ?: return null
        var latest: DocumentGroup = doc
        doc.pages.forEachIndexed { idx, p ->
            onProgress?.invoke(idx + 1, doc.pages.size)
            val merged = sourceOptions.copy(rotation = p.options.rotation)
            reprocessPage(docId, p.id, newOptions = merged)?.let { latest = it }
        }
        return latest
    }

    fun renameDocument(docId: String, newTitle: String): DocumentGroup? = synchronized(lock) {
        val idx = documents.indexOfFirst { it.id == docId }
        if (idx < 0) return@synchronized null
        val clean = newTitle.trim().ifEmpty { documents[idx].title }
        val updated = documents[idx].copy(title = clean, updatedAt = System.currentTimeMillis())
        documents[idx] = updated
        saveLocked()
        updated
    }

    fun movePage(docId: String, fromIndex: Int, toIndex: Int): DocumentGroup? = synchronized(lock) {
        val idx = documents.indexOfFirst { it.id == docId }
        if (idx < 0) return@synchronized null
        val list = documents[idx].pages.toMutableList()
        if (fromIndex !in list.indices || toIndex !in list.indices) return@synchronized documents[idx]
        val item = list.removeAt(fromIndex)
        list.add(toIndex, item)
        val updated = documents[idx].copy(pages = list, updatedAt = System.currentTimeMillis())
        documents[idx] = updated
        saveLocked()
        updated
    }

    fun deletePage(docId: String, pageId: String): DocumentGroup? = synchronized(lock) {
        val idx = documents.indexOfFirst { it.id == docId }
        if (idx < 0) return@synchronized null
        pageDir(pageId).deleteRecursively()
        val remaining = documents[idx].pages.filterNot { it.id == pageId }
        if (remaining.isEmpty()) {
            documents.removeAt(idx)
            saveLocked()
            return@synchronized null
        }
        val updated = documents[idx].copy(pages = remaining, updatedAt = System.currentTimeMillis())
        documents[idx] = updated
        saveLocked()
        updated
    }

    fun deleteDocument(docId: String) = synchronized(lock) {
        val idx = documents.indexOfFirst { it.id == docId }
        if (idx < 0) return@synchronized
        documents[idx].pages.forEach { pageDir(it.id).deleteRecursively() }
        documents.removeAt(idx)
        saveLocked()
    }

    fun deleteDocuments(docIds: Set<String>): Int = synchronized(lock) {
        if (docIds.isEmpty()) return@synchronized 0
        val toRemove = documents.filter { it.id in docIds }
        if (toRemove.isEmpty()) return@synchronized 0
        toRemove.forEach { doc ->
            doc.pages.forEach { pageDir(it.id).deleteRecursively() }
        }
        documents.removeAll { it.id in docIds }
        saveLocked()
        toRemove.size
    }

    private fun saveBitmapJpeg(bitmap: Bitmap, dest: File, quality: Int) {
        dest.parentFile?.mkdirs()
        FileOutputStream(dest).use { out ->
            bitmap.compress(Bitmap.CompressFormat.JPEG, quality, out)
        }
    }

    private fun saveBitmapPng(bitmap: Bitmap, dest: File) {
        dest.parentFile?.mkdirs()
        FileOutputStream(dest).use { out ->
            bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
        }
    }
}
