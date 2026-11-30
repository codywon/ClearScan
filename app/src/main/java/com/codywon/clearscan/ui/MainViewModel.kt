package com.codywon.clearscan.ui

import android.app.Application
import android.content.Context
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.codywon.clearscan.ClearScanApp
import com.codywon.clearscan.data.DocumentGroup
import com.codywon.clearscan.data.EnhanceOptions
import com.codywon.clearscan.data.PdfLayout
import com.codywon.clearscan.data.PdfQuality
import com.codywon.clearscan.data.QuadPoint
import com.codywon.clearscan.engine.PdfExportHelper
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

sealed interface AppRoute {
    data object Library : AppRoute
    data class Camera(val appendToDocId: String? = null) : AppRoute
    data class DocumentDetail(val docId: String, val initialPageIndex: Int = 0) : AppRoute
    data class Crop(val docId: String, val pageId: String) : AppRoute
}

data class MainUiState(
    val route: AppRoute = AppRoute.Library,
    val documents: List<DocumentGroup> = emptyList(),
    val searchQuery: String = "",
    val busyMessage: String? = null,
    val toastMessage: String? = null,
    val docAlignerReady: Boolean = false,
    val uvDocReady: Boolean = false,
    val textSrReady: Boolean = false
)

class MainViewModel(application: Application) : AndroidViewModel(application) {

    private val app = application as ClearScanApp
    val repository = app.repository
    val aiModels = app.aiModels

    private val _uiState = MutableStateFlow(
        MainUiState(
            documents = repository.listDocuments(),
            docAlignerReady = aiModels.isDocAlignerReady,
            uvDocReady = aiModels.isUvDocReady,
            textSrReady = aiModels.isTextSrReady
        )
    )
    val uiState: StateFlow<MainUiState> = _uiState.asStateFlow()

    fun refreshDocuments() {
        _uiState.update { it.copy(documents = repository.listDocuments()) }
    }

    fun setSearchQuery(q: String) {
        _uiState.update { it.copy(searchQuery = q) }
    }

    fun clearToast() {
        _uiState.update { it.copy(toastMessage = null) }
    }

    fun showToast(msg: String) {
        _uiState.update { it.copy(toastMessage = msg) }
    }

    fun openLibrary() {
        _uiState.update { it.copy(route = AppRoute.Library, documents = repository.listDocuments()) }
    }

    fun openCamera(appendToDocId: String? = null) {
        _uiState.update { it.copy(route = AppRoute.Camera(appendToDocId)) }
    }

    fun openDocument(docId: String, pageIndex: Int = 0) {
        _uiState.update {
            it.copy(
                route = AppRoute.DocumentDetail(docId, pageIndex),
                documents = repository.listDocuments()
            )
        }
    }

    fun openCrop(docId: String, pageId: String) {
        _uiState.update { it.copy(route = AppRoute.Crop(docId, pageId)) }
    }

    fun navigateBack(): Boolean {
        return when (val r = _uiState.value.route) {
            is AppRoute.Library -> false
            is AppRoute.Camera -> {
                if (r.appendToDocId != null) openDocument(r.appendToDocId)
                else openLibrary()
                true
            }
            is AppRoute.DocumentDetail -> {
                openLibrary()
                true
            }
            is AppRoute.Crop -> {
                val doc = repository.getDocument(r.docId)
                val idx = doc?.pages?.indexOfFirst { it.id == r.pageId }?.coerceAtLeast(0) ?: 0
                openDocument(r.docId, idx)
                true
            }
        }
    }

    fun importCapturedFiles(files: List<File>, appendToDocId: String?) {
        if (files.isEmpty()) return
        viewModelScope.launch {
            _uiState.update { it.copy(busyMessage = "正在 AI 切边并超清增强 (1/${files.size})…") }
            try {
                val doc = withContext(Dispatchers.Default) {
                    repository.createOrAppendPagesFromFiles(files, appendToDocId) { cur, total ->
                        _uiState.update { it.copy(busyMessage = "正在 AI 切边并超清增强 ($cur/$total)…") }
                    }
                }
                files.forEach { it.delete() }
                val targetIndex = (doc.pages.size - files.size).coerceAtLeast(0)
                _uiState.update {
                    it.copy(
                        busyMessage = null,
                        documents = repository.listDocuments(),
                        route = AppRoute.DocumentDetail(doc.id, targetIndex),
                        toastMessage = "已完成 ${files.size} 页超清扫描"
                    )
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                _uiState.update { it.copy(busyMessage = null, toastMessage = "扫描失败：${e.message ?: e.javaClass.simpleName}") }
            }
        }
    }

    fun importGalleryUris(uris: List<Uri>, appendToDocId: String?) {
        if (uris.isEmpty()) return
        viewModelScope.launch {
            _uiState.update { it.copy(busyMessage = "正在导入并超清扫描 (1/${uris.size})…") }
            try {
                val doc = withContext(Dispatchers.Default) {
                    repository.createOrAppendPagesFromUris(uris, appendToDocId) { cur, total ->
                        _uiState.update { it.copy(busyMessage = "正在导入并超清扫描 ($cur/$total)…") }
                    }
                }
                val targetIndex = (doc.pages.size - uris.size).coerceAtLeast(0)
                _uiState.update {
                    it.copy(
                        busyMessage = null,
                        documents = repository.listDocuments(),
                        route = AppRoute.DocumentDetail(doc.id, targetIndex),
                        toastMessage = "已扫描 ${uris.size} 张图片"
                    )
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                _uiState.update { it.copy(busyMessage = null, toastMessage = "导入失败：${e.message ?: e.javaClass.simpleName}") }
            }
        }
    }

    fun updatePageOptions(
        docId: String,
        pageId: String,
        newOptions: EnhanceOptions,
        loadingHint: String = "正在超清渲染…"
    ) {
        viewModelScope.launch {
            _uiState.update { it.copy(busyMessage = loadingHint) }
            try {
                withContext(Dispatchers.Default) {
                    repository.reprocessPage(docId, pageId, newOptions = newOptions)
                }
                _uiState.update {
                    it.copy(busyMessage = null, documents = repository.listDocuments())
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                _uiState.update { it.copy(busyMessage = null, toastMessage = "渲染失败：${e.message ?: e.javaClass.simpleName}") }
            }
        }
    }

    fun applyCropAndReturn(docId: String, pageId: String, quad: List<QuadPoint>, rotationDelta: Int = 0) {
        viewModelScope.launch {
            _uiState.update { it.copy(busyMessage = "正在精准拉直并超清增强…") }
            try {
                val doc = repository.getDocument(docId)
                val page = doc?.pages?.firstOrNull { it.id == pageId }
                val opts = if (page != null && rotationDelta != 0) {
                    page.options.copy(rotation = ((page.options.rotation + rotationDelta) % 360 + 360) % 360)
                } else {
                    page?.options
                }
                withContext(Dispatchers.Default) {
                    repository.reprocessPage(
                        docId = docId,
                        pageId = pageId,
                        newQuad = quad,
                        newDetectSource = "manual",
                        newOptions = opts
                    )
                }
                val updatedDoc = repository.getDocument(docId)
                val pageIdx = updatedDoc?.pages?.indexOfFirst { it.id == pageId }?.coerceAtLeast(0) ?: 0
                _uiState.update {
                    it.copy(
                        busyMessage = null,
                        documents = repository.listDocuments(),
                        route = AppRoute.DocumentDetail(docId, pageIdx),
                        toastMessage = "已应用精准切边"
                    )
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                _uiState.update { it.copy(busyMessage = null, toastMessage = "切边失败：${e.message ?: e.javaClass.simpleName}") }
            }
        }
    }

    fun redetectQuad(docId: String, pageId: String, useAi: Boolean, onResult: (List<QuadPoint>) -> Unit) {
        viewModelScope.launch {
            _uiState.update { it.copy(busyMessage = if (useAi) "AI 重新定位四角…" else "OpenCV 极速定位…") }
            val quad = withContext(Dispatchers.Default) {
                repository.redetectPageQuad(docId, pageId, useAi)
            }
            _uiState.update { it.copy(busyMessage = null) }
            if (quad != null) {
                onResult(quad)
            } else {
                showToast("未检测到明显边界，请手动拖拽角点")
            }
        }
    }

    fun applyOptionsToAllPages(docId: String, options: EnhanceOptions) {
        viewModelScope.launch {
            val total = repository.getDocument(docId)?.pages?.size ?: 0
            if (total < 2) return@launch
            _uiState.update { it.copy(busyMessage = "正在同步到全部页 (1/$total)…") }
            try {
                withContext(Dispatchers.Default) {
                    repository.applyOptionsToAllPages(docId, options) { cur, cnt ->
                        _uiState.update { it.copy(busyMessage = "正在同步到全部页 ($cur/$cnt)…") }
                    }
                }
                _uiState.update {
                    it.copy(
                        busyMessage = null,
                        documents = repository.listDocuments(),
                        toastMessage = "已同步滤镜至全部 $total 页"
                    )
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                _uiState.update { it.copy(busyMessage = null, toastMessage = "同步失败：${e.message ?: e.javaClass.simpleName}") }
            }
        }
    }

    fun renameDocument(docId: String, newTitle: String) {
        repository.renameDocument(docId, newTitle)
        _uiState.update { it.copy(documents = repository.listDocuments(), toastMessage = "已重命名") }
    }

    fun movePage(docId: String, fromIndex: Int, toIndex: Int) {
        repository.movePage(docId, fromIndex, toIndex)
        _uiState.update { it.copy(documents = repository.listDocuments()) }
    }

    fun deletePage(docId: String, pageId: String) {
        val updated = repository.deletePage(docId, pageId)
        if (updated == null) {
            _uiState.update {
                it.copy(
                    documents = repository.listDocuments(),
                    route = AppRoute.Library,
                    toastMessage = "文档已删除"
                )
            }
        } else {
            _uiState.update {
                it.copy(
                    documents = repository.listDocuments(),
                    toastMessage = "已删除该页"
                )
            }
        }
    }

    fun deleteDocument(docId: String) {
        repository.deleteDocument(docId)
        _uiState.update {
            it.copy(
                documents = repository.listDocuments(),
                route = AppRoute.Library,
                toastMessage = "文档已删除"
            )
        }
    }

    fun deleteDocuments(docIds: Set<String>) {
        val deleted = repository.deleteDocuments(docIds)
        if (deleted > 0) {
            _uiState.update {
                it.copy(
                    documents = repository.listDocuments(),
                    route = AppRoute.Library,
                    toastMessage = "已批量删除 $deleted 份文档"
                )
            }
        }
    }

    fun exportAndActionPng(
        context: Context,
        doc: DocumentGroup,
        pageIndex: Int,
        action: PngAction
    ) {
        if (doc.pages.isEmpty()) return
        val safeIdx = pageIndex.coerceIn(0, doc.pages.lastIndex)
        val curPage = doc.pages[safeIdx]
        val baseTitle = doc.title.ifBlank { "扫描文档" }
        val singleName = if (doc.pages.size > 1) "${baseTitle}_P${safeIdx + 1}" else baseTitle

        viewModelScope.launch {
            _uiState.update {
                it.copy(
                    busyMessage = when (action) {
                        PngAction.SAVE_ALL -> "正在保存全部 ${doc.pages.size} 页高清 PNG…"
                        PngAction.COPY_CURRENT -> "正在复制高清 PNG…"
                        else -> "正在导出高清无损 PNG…"
                    }
                )
            }
            try {
                when (action) {
                    PngAction.SAVE_CURRENT -> {
                        val path = withContext(Dispatchers.IO) {
                            PdfExportHelper.savePngToGallery(context, repository.processedFile(curPage.id), singleName)
                        }
                        _uiState.update { it.copy(busyMessage = null, toastMessage = "高清 PNG 已存至 $path") }
                    }
                    PngAction.SAVE_ALL -> {
                        withContext(Dispatchers.IO) {
                            doc.pages.forEachIndexed { i, p ->
                                val name = if (doc.pages.size > 1) "${baseTitle}_P${i + 1}" else baseTitle
                                PdfExportHelper.savePngToGallery(context, repository.processedFile(p.id), name)
                            }
                        }
                        _uiState.update {
                            it.copy(busyMessage = null, toastMessage = "已保存全部 ${doc.pages.size} 页高清 PNG 到相册/ClearScan")
                        }
                    }
                    PngAction.COPY_CURRENT -> {
                        withContext(Dispatchers.IO) {
                            PdfExportHelper.copyPngToClipboard(context, repository.processedFile(curPage.id), singleName)
                        }
                        _uiState.update {
                            it.copy(busyMessage = null, toastMessage = "已复制高清 PNG，可直接粘贴到微信/飞书发送")
                        }
                    }
                    PngAction.SHARE_CURRENT -> {
                        val srcFile = repository.processedFile(curPage.id)
                        _uiState.update { it.copy(busyMessage = null) }
                        PdfExportHelper.sharePng(context, srcFile, singleName)
                    }
                }
            } catch (e: Exception) {
                _uiState.update { it.copy(busyMessage = null, toastMessage = "PNG 导出失败：${e.message}") }
            }
        }
    }

    fun exportAndActionPdf(
        context: Context,
        doc: DocumentGroup,
        title: String,
        layout: PdfLayout,
        quality: PdfQuality,
        action: PdfAction
    ) {
        viewModelScope.launch {
            _uiState.update { it.copy(busyMessage = "正在合成高清 PDF (${doc.pages.size} 页)…") }
            try {
                val files = doc.pages.map { repository.processedFile(it.id) }.filter { it.exists() }
                val pdfFile = withContext(Dispatchers.IO) {
                    PdfExportHelper.exportToCachePdf(context, title, files, layout, quality)
                }
                when (action) {
                    PdfAction.SHARE -> {
                        _uiState.update { it.copy(busyMessage = null) }
                        PdfExportHelper.sharePdf(context, pdfFile, title)
                    }
                    PdfAction.SAVE_DOWNLOADS -> {
                        val savedPath = withContext(Dispatchers.IO) {
                            PdfExportHelper.savePdfToDownloads(context, pdfFile)
                        }
                        _uiState.update {
                            it.copy(
                                busyMessage = null,
                                toastMessage = "已保存至 $savedPath"
                            )
                        }
                    }
                    PdfAction.OPEN_READER -> {
                        _uiState.update { it.copy(busyMessage = null) }
                        PdfExportHelper.openPdfExternal(context, pdfFile)
                    }
                }
            } catch (e: Exception) {
                _uiState.update { it.copy(busyMessage = null, toastMessage = "PDF 处理失败：${e.message}") }
            }
        }
    }
}

enum class PdfAction {
    SHARE,
    SAVE_DOWNLOADS,
    OPEN_READER
}

enum class PngAction {
    SAVE_CURRENT,
    SAVE_ALL,
    COPY_CURRENT,
    SHARE_CURRENT
}
