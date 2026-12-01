package com.codywon.clearscan.ui.screens

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.automirrored.rounded.CompareArrows
import androidx.compose.material.icons.rounded.AddAPhoto
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.AutoFixHigh
import androidx.compose.material.icons.rounded.ChevronLeft
import androidx.compose.material.icons.rounded.ChevronRight
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.Crop
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.DoneAll
import androidx.compose.material.icons.rounded.Download
import androidx.compose.material.icons.rounded.Fullscreen
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material.icons.rounded.RotateRight
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import com.codywon.clearscan.data.AspectMode
import com.codywon.clearscan.data.DocumentGroup
import com.codywon.clearscan.data.DocumentRepository
import com.codywon.clearscan.data.EnhanceOptions
import com.codywon.clearscan.data.PdfLayout
import com.codywon.clearscan.data.PdfQuality
import com.codywon.clearscan.data.ScanFilterMode
import com.codywon.clearscan.data.ScanPage
import com.codywon.clearscan.ui.PdfAction
import com.codywon.clearscan.ui.PngAction
import com.codywon.clearscan.ui.components.FileBitmapImage
import com.codywon.clearscan.ui.theme.EmeraldPrimary
import kotlinx.coroutines.launch
import kotlin.math.roundToInt

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun DocumentDetailScreen(
    document: DocumentGroup,
    initialPageIndex: Int,
    repository: DocumentRepository,
    uvDocReady: Boolean,
    textSrReady: Boolean = false,
    onBack: () -> Unit,
    onRename: (String) -> Unit,
    onOpenCrop: (pageId: String) -> Unit,
    onUpdateOptions: (pageId: String, options: EnhanceOptions, hint: String) -> Unit,
    onApplyToAll: (options: EnhanceOptions) -> Unit,
    onAddPageCamera: () -> Unit,
    onAddPageGallery: () -> Unit,
    onMovePage: (from: Int, to: Int) -> Unit,
    onDeletePage: (pageId: String) -> Unit,
    onExportPdf: (title: String, layout: PdfLayout, quality: PdfQuality, action: PdfAction) -> Unit,
    onExportPng: (pageIndex: Int, action: PngAction) -> Unit = { _, _ -> }
) {
    val pages = document.pages
    if (pages.isEmpty()) return

    val safeInit = initialPageIndex.coerceIn(0, pages.lastIndex)
    val pagerState = rememberPagerState(initialPage = safeInit, pageCount = { pages.size })
    val scope = rememberCoroutineScope()
    val haptic = LocalHapticFeedback.current

    val currentPage: ScanPage = pages[pagerState.currentPage.coerceIn(0, pages.lastIndex)]
    var holdingOriginal by remember { mutableStateOf(false) }
    var showFullscreen by remember { mutableStateOf(false) }
    var stageZoomed by remember { mutableStateOf(false) }
    var showTuneSheet by remember { mutableStateOf(false) }
    var showShareSheet by remember { mutableStateOf(false) }
    var showRenameDialog by remember { mutableStateOf(false) }
    var showDeleteConfirm by remember { mutableStateOf(false) }

    LaunchedEffect(pages.size) {
        if (pagerState.currentPage >= pages.size) {
            pagerState.scrollToPage((pages.size - 1).coerceAtLeast(0))
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(Icons.AutoMirrored.Rounded.ArrowBack, contentDescription = "返回文档库")
                    }
                },
                title = {
                    Column(
                        modifier = Modifier
                            .clip(RoundedCornerShape(8.dp))
                            .clickable { showRenameDialog = true }
                            .padding(horizontal = 4.dp, vertical = 2.dp)
                    ) {
                        Text(
                            text = document.title,
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Text(
                            text = "第 ${pagerState.currentPage + 1} / ${pages.size} 页 · ${currentPage.options.mode.label}",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                },
                actions = {
                    Button(
                        onClick = { showShareSheet = true },
                        contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp),
                        shape = RoundedCornerShape(999.dp),
                        colors = ButtonDefaults.buttonColors(containerColor = EmeraldPrimary),
                        modifier = Modifier.padding(end = 10.dp)
                    ) {
                        Icon(Icons.Rounded.Share, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(5.dp))
                        Text("导出 / 分享", fontWeight = FontWeight.SemiBold)
                    }
                }
            )
        }
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .background(MaterialTheme.colorScheme.background)
        ) {
            // 中央高清纸张展示舞台（支持左右翻页 + 双指捏合缩放 + 长按瞬间对比原图）
            Box(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
            ) {
                HorizontalPager(
                    state = pagerState,
                    userScrollEnabled = !stageZoomed,
                    modifier = Modifier.fillMaxSize()
                ) { idx ->
                    val page = pages[idx]
                    ZoomableComparePageView(
                        warpedFile = repository.warpedFile(page.id),
                        processedFile = repository.processedFile(page.id),
                        cacheKey = page.updatedAt,
                        showOriginal = holdingOriginal && idx == pagerState.currentPage,
                        onHoldOriginalChange = { holding ->
                            if (holding && !holdingOriginal) {
                                haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                            }
                            holdingOriginal = holding
                        },
                        onZoomStateChange = { zoomed ->
                            if (idx == pagerState.currentPage) stageZoomed = zoomed
                        },
                        onSingleTap = { showFullscreen = true }
                    )
                }

                // 顶部悬浮状态提示（长按对比原图 / 曲面展平标记）
                Row(
                    modifier = Modifier
                        .align(Alignment.TopCenter)
                        .padding(top = 10.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    if (holdingOriginal) {
                        Surface(
                            shape = RoundedCornerShape(999.dp),
                            color = Color.Black.copy(alpha = 0.72f)
                        ) {
                            Text(
                                text = "正在对比未增强原图（松手恢复）",
                                color = Color.White,
                                style = MaterialTheme.typography.labelMedium,
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 5.dp)
                            )
                        }
                    } else {
                        if (currentPage.options.dewarp) {
                            Surface(
                                shape = RoundedCornerShape(999.dp),
                                color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.92f)
                            ) {
                                val badgeText = when (currentPage.dewarpEngine) {
                                    "uvdoc+textline" -> "AI 曲面 + 行基线精展平"
                                    "textline_2d" -> "已自动拉平弯曲文字行"
                                    "uvdoc_onnx" -> "已开启 AI 曲面展平"
                                    "flat_auto" -> "已自动纠偏 · 工整成品"
                                    else -> "已开启智能展平"
                                }
                                Text(
                                    text = badgeText,
                                    color = MaterialTheme.colorScheme.onPrimaryContainer,
                                    style = MaterialTheme.typography.labelSmall,
                                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                                )
                            }
                        }
                        if (textSrReady && currentPage.options.mode != ScanFilterMode.ORIGINAL) {
                            val srOn = currentPage.options.isAiSuperResEnabled
                            Surface(
                                shape = RoundedCornerShape(999.dp),
                                color = if (srOn) EmeraldPrimary.copy(alpha = 0.92f)
                                else MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.92f),
                                modifier = Modifier
                                    .clip(RoundedCornerShape(999.dp))
                                    .clickable {
                                        val nextSr = !srOn
                                        onUpdateOptions(
                                            currentPage.id,
                                            currentPage.options.copy(aiSuperRes = nextSr),
                                            if (nextSr) "AI 零色块保真复原中…" else "切换至经典光学增强…"
                                        )
                                    }
                            ) {
                                Row(
                                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(3.dp)
                                ) {
                                    Icon(
                                        Icons.Rounded.AutoAwesome,
                                        contentDescription = null,
                                        modifier = Modifier.size(13.dp),
                                        tint = if (srOn) Color.White else MaterialTheme.colorScheme.onSurfaceVariant
                                    )
                                    Text(
                                        text = if (srOn) "AI 超清 · 开" else "AI 超清 · 关",
                                        color = if (srOn) Color.White else MaterialTheme.colorScheme.onSurfaceVariant,
                                        style = MaterialTheme.typography.labelSmall,
                                        fontWeight = FontWeight.SemiBold
                                    )
                                }
                            }
                        }
                    }
                }

                // 底部提示 + 多页排序快捷箭头
                Row(
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .fillMaxWidth()
                        .padding(horizontal = 14.dp, vertical = 8.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Surface(
                        shape = RoundedCornerShape(999.dp),
                        color = MaterialTheme.colorScheme.surface.copy(alpha = 0.85f)
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(4.dp)
                        ) {
                            Icon(
                                Icons.Rounded.Fullscreen,
                                contentDescription = null,
                                modifier = Modifier.size(15.dp),
                                tint = MaterialTheme.colorScheme.primary
                            )
                            Text(
                                text = "轻点全屏缩放 · 长按对比原图",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                    }

                    if (pages.size > 1) {
                        Surface(
                            shape = RoundedCornerShape(999.dp),
                            color = MaterialTheme.colorScheme.surface.copy(alpha = 0.9f)
                        ) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                IconButton(
                                    onClick = {
                                        val cur = pagerState.currentPage
                                        if (cur > 0) {
                                            onMovePage(cur, cur - 1)
                                            scope.launch { pagerState.scrollToPage(cur - 1) }
                                        }
                                    },
                                    enabled = pagerState.currentPage > 0,
                                    modifier = Modifier.size(32.dp)
                                ) {
                                    Icon(Icons.Rounded.ChevronLeft, contentDescription = "前移一页", modifier = Modifier.size(18.dp))
                                }
                                Text(
                                    text = "调序",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                                IconButton(
                                    onClick = {
                                        val cur = pagerState.currentPage
                                        if (cur < pages.lastIndex) {
                                            onMovePage(cur, cur + 1)
                                            scope.launch { pagerState.scrollToPage(cur + 1) }
                                        }
                                    },
                                    enabled = pagerState.currentPage < pages.lastIndex,
                                    modifier = Modifier.size(32.dp)
                                ) {
                                    Icon(Icons.Rounded.ChevronRight, contentDescription = "后移一页", modifier = Modifier.size(18.dp))
                                }
                            }
                        }
                    }
                }
            }

            // 底部一体化控制面板：6 大扫描滤镜条 + 常用操作栏
            Surface(
                color = MaterialTheme.colorScheme.surface,
                tonalElevation = 4.dp,
                shape = RoundedCornerShape(topStart = 22.dp, topEnd = 22.dp)
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .navigationBarsPadding()
                        .padding(top = 12.dp, bottom = 10.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    // 6 大滤镜横向丝滑选择条
                    LazyRow(
                        contentPadding = PaddingValues(horizontal = 14.dp),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        items(ScanFilterMode.entries) { mode ->
                            val selected = currentPage.options.mode == mode
                            FilterModeChip(
                                mode = mode,
                                selected = selected,
                                onClick = {
                                    if (!selected) {
                                        onUpdateOptions(
                                            currentPage.id,
                                            currentPage.options.copy(modeId = mode.id),
                                            "正在应用「${mode.label}」…"
                                        )
                                    }
                                }
                            )
                        }
                    }

                    // 单手高频操作图标条
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 6.dp),
                        horizontalArrangement = Arrangement.SpaceEvenly
                    ) {
                        ToolActionItem(Icons.Rounded.Crop, "切边") {
                            onOpenCrop(currentPage.id)
                        }
                        ToolActionItem(
                            icon = Icons.Rounded.AutoFixHigh,
                            label = if (currentPage.options.dewarp) "已展平" else "展平",
                            highlighted = currentPage.options.dewarp
                        ) {
                            val nextDewarp = !currentPage.options.dewarp
                            onUpdateOptions(
                                currentPage.id,
                                currentPage.options.copy(dewarp = nextDewarp),
                                if (nextDewarp) {
                                    if (uvDocReady) "AI 曲面展平书页中…" else "几何曲面展平中…"
                                } else "恢复平面透视…"
                            )
                        }
                        ToolActionItem(Icons.Rounded.RotateRight, "旋转") {
                            val nextRot = (currentPage.options.rotation + 90) % 360
                            onUpdateOptions(
                                currentPage.id,
                                currentPage.options.copy(rotation = nextRot),
                                "正在旋转页面…"
                            )
                        }
                        ToolActionItem(Icons.Rounded.Tune, "调校") {
                            showTuneSheet = true
                        }
                        if (pages.size > 1) {
                            ToolActionItem(Icons.Rounded.DoneAll, "同步全组") {
                                onApplyToAll(currentPage.options)
                            }
                        }
                        ToolActionItem(Icons.Rounded.AddAPhoto, "续拍") {
                            onAddPageCamera()
                        }
                        ToolActionItem(Icons.Rounded.PhotoLibrary, "加图") {
                            onAddPageGallery()
                        }
                        ToolActionItem(
                            icon = Icons.Rounded.DeleteOutline,
                            label = "删除",
                            tint = MaterialTheme.colorScheme.error
                        ) {
                            showDeleteConfirm = true
                        }
                    }
                }
            }
        }
    }

    if (showTuneSheet) {
        FineTuneSheet(
            initial = currentPage.options,
            onDismiss = { showTuneSheet = false },
            onApply = { updated ->
                showTuneSheet = false
                onUpdateOptions(currentPage.id, updated, "正在应用精细画质调校…")
            }
        )
    }

    if (showShareSheet) {
        PdfShareSheet(
            document = document,
            currentPageIndex = pagerState.currentPage,
            onDismiss = { showShareSheet = false },
            onExport = onExportPdf,
            onExportPng = { action -> onExportPng(pagerState.currentPage, action) }
        )
    }

    if (showRenameDialog) {
        var draft by remember(document.title) { mutableStateOf(document.title) }
        AlertDialog(
            onDismissRequest = { showRenameDialog = false },
            title = { Text("修改文档名称") },
            text = {
                OutlinedTextField(
                    value = draft,
                    onValueChange = { draft = it },
                    singleLine = true,
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier.fillMaxWidth()
                )
            },
            confirmButton = {
                TextButton(onClick = {
                    onRename(draft)
                    showRenameDialog = false
                }) { Text("保存") }
            },
            dismissButton = {
                TextButton(onClick = { showRenameDialog = false }) { Text("取消") }
            }
        )
    }

    if (showFullscreen) {
        FullscreenDocumentDialog(
            pages = pages,
            initialPage = pagerState.currentPage,
            repository = repository,
            onPageChanged = { newIdx ->
                scope.launch { pagerState.scrollToPage(newIdx) }
            },
            onExportPng = { pageIdx, action -> onExportPng(pageIdx, action) },
            onDismiss = { showFullscreen = false }
        )
    }

    if (showDeleteConfirm) {
        AlertDialog(
            onDismissRequest = { showDeleteConfirm = false },
            title = { Text("删除当前页？") },
            text = {
                Text(if (pages.size == 1) "这是文档的最后一页，删除后将同时移除该文档。" else "确定要删除第 ${pagerState.currentPage + 1} 页吗？")
            },
            confirmButton = {
                TextButton(onClick = {
                    showDeleteConfirm = false
                    onDeletePage(currentPage.id)
                }) { Text("删除", color = MaterialTheme.colorScheme.error) }
            },
            dismissButton = {
                TextButton(onClick = { showDeleteConfirm = false }) { Text("取消") }
            }
        )
    }
}

@Composable
private fun ZoomableComparePageView(
    warpedFile: java.io.File,
    processedFile: java.io.File,
    cacheKey: Long,
    showOriginal: Boolean,
    onHoldOriginalChange: (Boolean) -> Unit,
    onZoomStateChange: (Boolean) -> Unit = {},
    onSingleTap: () -> Unit = {}
) {
    var scale by remember(processedFile.absolutePath, cacheKey) { mutableFloatStateOf(1f) }
    var offset by remember(processedFile.absolutePath, cacheKey) { mutableStateOf(Offset.Zero) }
    var boxSize by remember { mutableStateOf(IntSize.Zero) }

    LaunchedEffect(scale) {
        onZoomStateChange(scale > 1.02f)
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .onSizeChanged { boxSize = it }
            .padding(horizontal = 14.dp, vertical = 12.dp)
            .pointerInput(processedFile.absolutePath, cacheKey) {
                awaitEachGesture {
                    val down = awaitFirstDown(requireUnconsumed = false)
                    val downPos = down.position
                    var maxMove = 0f
                    var zoomed = false
                    var holdTriggered = false
                    val downTime = System.currentTimeMillis()
                    while (true) {
                        val event = awaitPointerEvent()
                        val pressedCount = event.changes.count { it.pressed }
                        if (pressedCount == 0) {
                            if (holdTriggered) {
                                onHoldOriginalChange(false)
                            } else if (!zoomed && maxMove < 18f && System.currentTimeMillis() - downTime < 250L) {
                                if (scale > 1.02f) {
                                    scale = 1f
                                    offset = Offset.Zero
                                } else {
                                    onSingleTap()
                                }
                            }
                            break
                        }
                        if (pressedCount >= 2) {
                            zoomed = true
                            if (holdTriggered) {
                                holdTriggered = false
                                onHoldOriginalChange(false)
                            }
                            val zoomChange = event.calculateZoom()
                            val panChange = event.calculatePan()
                            val nextScale = (scale * zoomChange).coerceIn(1f, 5f)
                            scale = nextScale
                            offset = clampPanOffset(offset + panChange, nextScale, boxSize)
                            event.changes.forEach { it.consume() }
                        } else {
                            val pos = event.changes.first().position
                            maxMove = kotlin.math.max(maxMove, (pos - downPos).getDistance())
                            if (!zoomed && scale > 1.02f) {
                                val pan = event.calculatePan()
                                if (pan.getDistance() > 2f) {
                                    offset = clampPanOffset(offset + pan, scale, boxSize)
                                    event.changes.forEach { it.consume() }
                                }
                            } else if (!zoomed && !holdTriggered && maxMove < 16f && System.currentTimeMillis() - downTime > 280L) {
                                holdTriggered = true
                                onHoldOriginalChange(true)
                            }
                        }
                    }
                }
            },
        contentAlignment = Alignment.Center
    ) {
        Surface(
            shape = RoundedCornerShape(10.dp),
            shadowElevation = 6.dp,
            color = Color.White,
            modifier = Modifier.graphicsLayer {
                scaleX = scale
                scaleY = scale
                translationX = offset.x
                translationY = offset.y
            }
        ) {
            FileBitmapImage(
                file = if (showOriginal) warpedFile else processedFile,
                cacheKey = cacheKey,
                contentDescription = if (showOriginal) "扫描前原图" else "超清扫描成片",
                contentScale = ContentScale.Fit,
                maxDim = 2200
            )
        }
    }
}

private fun clampPanOffset(raw: Offset, scale: Float, container: IntSize): Offset {
    if (scale <= 1.02f || container.width == 0 || container.height == 0) return Offset.Zero
    val maxX = container.width * (scale - 1f) * 0.55f
    val maxY = container.height * (scale - 1f) * 0.55f
    return Offset(
        x = raw.x.coerceIn(-maxX, maxX),
        y = raw.y.coerceIn(-maxY, maxY)
    )
}

/**
 * 沉浸式全屏看图器：
 * - 纯黑背景全屏展示，2800px 超清解码
 * - 丝滑 1x ~ 5x 双指捏合缩放 + 单指拖拽平移 + 双击 2.5x 放大/复位
 * - 未放大时支持多页左右滑切；长按或点击右上角胶囊可对比未增强原图
 */
@Composable
private fun FullscreenDocumentDialog(
    pages: List<ScanPage>,
    initialPage: Int,
    repository: DocumentRepository,
    onPageChanged: (Int) -> Unit,
    onExportPng: (Int, PngAction) -> Unit,
    onDismiss: () -> Unit
) {
    val fsPagerState = rememberPagerState(
        initialPage = initialPage.coerceIn(0, pages.lastIndex),
        pageCount = { pages.size }
    )
    var showChrome by remember { mutableStateOf(true) }
    var showOriginal by remember { mutableStateOf(false) }
    var currentScale by remember { mutableFloatStateOf(1f) }
    var resetSignal by remember { mutableStateOf(0) }
    val haptic = LocalHapticFeedback.current

    LaunchedEffect(fsPagerState.currentPage) {
        currentScale = 1f
        showOriginal = false
        onPageChanged(fsPagerState.currentPage)
    }

    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(
            usePlatformDefaultWidth = false,
            decorFitsSystemWindows = false
        )
    ) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(Color.Black)
        ) {
            HorizontalPager(
                state = fsPagerState,
                userScrollEnabled = currentScale <= 1.02f,
                modifier = Modifier.fillMaxSize()
            ) { idx ->
                val page = pages[idx]
                FullscreenZoomablePage(
                    warpedFile = repository.warpedFile(page.id),
                    processedFile = repository.processedFile(page.id),
                    cacheKey = page.updatedAt,
                    showOriginal = showOriginal && idx == fsPagerState.currentPage,
                    resetSignal = if (idx == fsPagerState.currentPage) resetSignal else 0,
                    onScaleChange = { s ->
                        if (idx == fsPagerState.currentPage) currentScale = s
                    },
                    onHoldOriginalChange = { holding ->
                        if (holding && !showOriginal) {
                            haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                        }
                        showOriginal = holding
                    },
                    onSingleTap = { showChrome = !showChrome }
                )
            }

            // 顶部极简沉浸栏（轻点画面可自由隐藏/显示）
            AnimatedVisibility(
                visible = showChrome,
                enter = fadeIn(),
                exit = fadeOut(),
                modifier = Modifier.align(Alignment.TopCenter)
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(Color.Black.copy(alpha = 0.56f))
                        .statusBarsPadding()
                        .padding(horizontal = 12.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    IconButton(
                        onClick = onDismiss,
                        modifier = Modifier
                            .clip(CircleShape)
                            .background(Color.White.copy(alpha = 0.14f))
                    ) {
                        Icon(Icons.Rounded.Close, contentDescription = "退出全屏", tint = Color.White)
                    }

                    Text(
                        text = "${fsPagerState.currentPage + 1} / ${pages.size}",
                        color = Color.White,
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold
                    )

                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                        if (currentScale > 1.05f) {
                            Surface(
                                shape = RoundedCornerShape(999.dp),
                                color = EmeraldPrimary,
                                modifier = Modifier.clickable { resetSignal++ }
                            ) {
                                Text(
                                    text = "${String.format("%.1f", currentScale)}× 复位",
                                    color = Color.White,
                                    style = MaterialTheme.typography.labelMedium,
                                    fontWeight = FontWeight.SemiBold,
                                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp)
                                )
                            }
                        }
                        Surface(
                            shape = RoundedCornerShape(999.dp),
                            color = if (showOriginal) EmeraldPrimary else Color.White.copy(alpha = 0.16f),
                            modifier = Modifier.clickable { showOriginal = !showOriginal }
                        ) {
                            Text(
                                text = if (showOriginal) "看成片" else "对比原图",
                                color = Color.White,
                                style = MaterialTheme.typography.labelMedium,
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp)
                            )
                        }
                    }
                }
            }

            // 底部快捷 PNG 导出/复制栏 + 手势提示
            AnimatedVisibility(
                visible = showChrome,
                enter = fadeIn(),
                exit = fadeOut(),
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .navigationBarsPadding()
                    .padding(bottom = 16.dp)
            ) {
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        Surface(
                            shape = RoundedCornerShape(999.dp),
                            color = Color.White.copy(alpha = 0.16f),
                            modifier = Modifier.clickable {
                                onExportPng(fsPagerState.currentPage, PngAction.SAVE_CURRENT)
                            }
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(5.dp)
                            ) {
                                Icon(Icons.Rounded.Download, contentDescription = null, tint = Color.White, modifier = Modifier.size(16.dp))
                                Text("存高清 PNG", color = Color.White, style = MaterialTheme.typography.labelMedium)
                            }
                        }

                        Surface(
                            shape = RoundedCornerShape(999.dp),
                            color = Color.White.copy(alpha = 0.16f),
                            modifier = Modifier.clickable {
                                onExportPng(fsPagerState.currentPage, PngAction.COPY_CURRENT)
                            }
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(5.dp)
                            ) {
                                Icon(Icons.Rounded.ContentCopy, contentDescription = null, tint = Color.White, modifier = Modifier.size(16.dp))
                                Text("复制 PNG", color = Color.White, style = MaterialTheme.typography.labelMedium)
                            }
                        }

                        Surface(
                            shape = RoundedCornerShape(999.dp),
                            color = EmeraldPrimary,
                            modifier = Modifier.clickable {
                                onExportPng(fsPagerState.currentPage, PngAction.SHARE_CURRENT)
                            }
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(5.dp)
                            ) {
                                Icon(Icons.Rounded.Share, contentDescription = null, tint = Color.White, modifier = Modifier.size(16.dp))
                                Text("分享图", color = Color.White, style = MaterialTheme.typography.labelMedium, fontWeight = FontWeight.SemiBold)
                            }
                        }
                    }

                    Surface(
                        shape = RoundedCornerShape(999.dp),
                        color = Color.Black.copy(alpha = 0.56f)
                    ) {
                        Text(
                            text = if (showOriginal) "当前为未增强原图" else "双指自由缩放 · 双击放大/复位 · 长按对比原图",
                            color = Color.White.copy(alpha = 0.85f),
                            style = MaterialTheme.typography.labelSmall,
                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 4.dp)
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun FullscreenZoomablePage(
    warpedFile: java.io.File,
    processedFile: java.io.File,
    cacheKey: Long,
    showOriginal: Boolean,
    resetSignal: Int,
    onScaleChange: (Float) -> Unit,
    onHoldOriginalChange: (Boolean) -> Unit,
    onSingleTap: () -> Unit
) {
    var scale by remember(processedFile.absolutePath, cacheKey) { mutableFloatStateOf(1f) }
    var offset by remember(processedFile.absolutePath, cacheKey) { mutableStateOf(Offset.Zero) }
    var boxSize by remember { mutableStateOf(IntSize.Zero) }
    var lastTapTime by remember { mutableStateOf(0L) }

    LaunchedEffect(resetSignal) {
        if (resetSignal > 0) {
            scale = 1f
            offset = Offset.Zero
            onScaleChange(1f)
        }
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .onSizeChanged { boxSize = it }
            .pointerInput(processedFile.absolutePath, cacheKey) {
                awaitEachGesture {
                    val down = awaitFirstDown(requireUnconsumed = false)
                    val downPos = down.position
                    var maxMove = 0f
                    var multiTouch = false
                    var holdTriggered = false
                    val downTime = System.currentTimeMillis()
                    while (true) {
                        val event = awaitPointerEvent()
                        val pressedCount = event.changes.count { it.pressed }
                        if (pressedCount == 0) {
                            if (holdTriggered) {
                                onHoldOriginalChange(false)
                            } else if (!multiTouch && maxMove < 18f && System.currentTimeMillis() - downTime < 240L) {
                                val now = System.currentTimeMillis()
                                if (now - lastTapTime < 280L) {
                                    // 双击快速在 1x 与 2.5x 间丝滑切换
                                    lastTapTime = 0L
                                    if (scale > 1.25f) {
                                        scale = 1f
                                        offset = Offset.Zero
                                    } else {
                                        scale = 2.5f
                                        val cx = boxSize.width / 2f
                                        val cy = boxSize.height / 2f
                                        offset = clampPanOffset(
                                            Offset((cx - downPos.x) * 1.5f, (cy - downPos.y) * 1.5f),
                                            scale,
                                            boxSize
                                        )
                                    }
                                    onScaleChange(scale)
                                } else {
                                    lastTapTime = now
                                    onSingleTap()
                                }
                            }
                            break
                        }
                        if (pressedCount >= 2) {
                            multiTouch = true
                            if (holdTriggered) {
                                holdTriggered = false
                                onHoldOriginalChange(false)
                            }
                            val zoomChange = event.calculateZoom()
                            val panChange = event.calculatePan()
                            val nextScale = (scale * zoomChange).coerceIn(1f, 5f)
                            scale = nextScale
                            offset = clampPanOffset(offset + panChange, nextScale, boxSize)
                            onScaleChange(nextScale)
                            event.changes.forEach { it.consume() }
                        } else {
                            val pos = event.changes.first().position
                            maxMove = kotlin.math.max(maxMove, (pos - downPos).getDistance())
                            if (!multiTouch && scale > 1.02f) {
                                val pan = event.calculatePan()
                                if (pan.getDistance() > 2f) {
                                    offset = clampPanOffset(offset + pan, scale, boxSize)
                                    event.changes.forEach { it.consume() }
                                }
                            } else if (!multiTouch && !holdTriggered && maxMove < 16f && System.currentTimeMillis() - downTime > 320L) {
                                holdTriggered = true
                                onHoldOriginalChange(true)
                            }
                        }
                    }
                }
            },
        contentAlignment = Alignment.Center
    ) {
        FileBitmapImage(
            file = if (showOriginal) warpedFile else processedFile,
            cacheKey = cacheKey,
            contentDescription = if (showOriginal) "未增强原图全屏预览" else "超清扫描成片全屏预览",
            contentScale = ContentScale.Fit,
            maxDim = 2800,
            modifier = Modifier
                .fillMaxSize()
                .graphicsLayer {
                    scaleX = scale
                    scaleY = scale
                    translationX = offset.x
                    translationY = offset.y
                }
        )
    }
}

@Composable
private fun FilterModeChip(
    mode: ScanFilterMode,
    selected: Boolean,
    onClick: () -> Unit
) {
    val swatchColors = when (mode) {
        ScanFilterMode.SUPER_HD -> listOf(Color(0xFF0F172A), Color.White, Color(0xFFEF4444))
        ScanFilterMode.OCR_VECTOR -> listOf(Color(0xFF059669), Color.White, Color(0xFF0F172A))
        ScanFilterMode.BW_STAMP -> listOf(Color.Black, Color(0xFFF8FAFC), Color(0xFFDC2626))
        ScanFilterMode.MAGIC_COLOR -> listOf(Color(0xFF0284C7), Color(0xFF10B981), Color(0xFFF59E0B))
        ScanFilterMode.BW_CRISP -> listOf(Color.Black, Color.White)
        ScanFilterMode.INK_SAVE -> listOf(Color(0xFF475569), Color(0xFFE2E8F0))
        ScanFilterMode.ORIGINAL -> listOf(Color(0xFFD6CFC2), Color(0xFFF5F0E6))
    }

    Column(
        modifier = Modifier
            .width(96.dp)
            .clip(RoundedCornerShape(14.dp))
            .background(
                if (selected) MaterialTheme.colorScheme.primaryContainer
                else MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.6f)
            )
            .border(
                width = if (selected) 2.dp else 1.dp,
                color = if (selected) MaterialTheme.colorScheme.primary else Color.Transparent,
                shape = RoundedCornerShape(14.dp)
            )
            .clickable(onClick = onClick)
            .padding(horizontal = 9.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(6.dp)
                .clip(RoundedCornerShape(999.dp))
                .background(Brush.horizontalGradient(swatchColors))
        )
        Text(
            text = mode.label,
            style = MaterialTheme.typography.labelMedium,
            fontWeight = FontWeight.Bold,
            color = if (selected) MaterialTheme.colorScheme.onPrimaryContainer else MaterialTheme.colorScheme.onSurface,
            maxLines = 1
        )
        Text(
            text = mode.subtitle,
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
    }
}

@Composable
private fun ToolActionItem(
    icon: ImageVector,
    label: String,
    highlighted: Boolean = false,
    tint: Color? = null,
    onClick: () -> Unit
) {
    val activeColor = tint
        ?: if (highlighted) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface
    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        modifier = Modifier
            .clip(RoundedCornerShape(10.dp))
            .clickable(onClick = onClick)
            .padding(horizontal = 6.dp, vertical = 4.dp)
    ) {
        Icon(icon, contentDescription = label, tint = activeColor, modifier = Modifier.size(22.dp))
        Spacer(Modifier.height(2.dp))
        Text(
            text = label,
            style = MaterialTheme.typography.labelSmall,
            color = activeColor,
            fontWeight = if (highlighted) FontWeight.Bold else FontWeight.Normal
        )
    }
}

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
private fun FineTuneSheet(
    initial: EnhanceOptions,
    onDismiss: () -> Unit,
    onApply: (EnhanceOptions) -> Unit
) {
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    var shadow by remember { mutableFloatStateOf(initial.shadowRemoval) }
    var sharpness by remember { mutableFloatStateOf(initial.sharpness) }
    var stampBoost by remember { mutableFloatStateOf(initial.stampBoost) }
    var contrast by remember { mutableFloatStateOf(initial.contrast) }
    var brightness by remember { mutableFloatStateOf(initial.brightness.toFloat()) }
    var dewarp by remember { mutableStateOf(initial.dewarp) }
    var aiSuperRes by remember { mutableStateOf(initial.isAiSuperResEnabled) }
    var aspect by remember { mutableStateOf(initial.aspectMode) }

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
        shape = RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 20.dp)
                .navigationBarsPadding()
                .padding(bottom = 18.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text("精细画质调校", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                TextButton(onClick = {
                    shadow = 0.96f
                    sharpness = 1.0f
                    stampBoost = 1.0f
                    contrast = 1.0f
                    brightness = 0f
                    dewarp = true
                    aiSuperRes = true
                    aspect = AspectMode.A4_AUTO
                }) { Text("恢复全自动") }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column {
                    Text("书页曲面展平 (AI Dewarp)", fontWeight = FontWeight.SemiBold)
                    Text("自动拉平厚书装订弯折与褶皱纸张", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
                Switch(checked = dewarp, onCheckedChange = { dewarp = it })
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column {
                    Text("AI 零变形文档复原 (GC-Net + ResUNet)", fontWeight = FontWeight.SemiBold)
                    Text("离线神经光照去影 + 非 GAN 文档去模糊，纯黑白零色块保真", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
                Switch(checked = aiSuperRes, onCheckedChange = { aiSuperRes = it })
            }

            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                AspectMode.entries.forEach { a ->
                    FilterChip(
                        selected = aspect == a,
                        onClick = { aspect = a },
                        label = { Text(a.label) }
                    )
                }
            }

            TuneSliderRow("去阴影 / 纸底漂白", "${(shadow * 100).roundToInt()}%", shadow, 0f..1f) { shadow = it }
            TuneSliderRow("文字锐化清晰度", String.format("%.2f", sharpness), sharpness, 0f..2f) { sharpness = it }
            TuneSliderRow("红章 / 批注保色", String.format("%.2f", stampBoost), stampBoost, 0f..1.5f) { stampBoost = it }
            TuneSliderRow("对比度", String.format("%.2f", contrast), contrast, 0.5f..2.0f) { contrast = it }
            TuneSliderRow("亮度微调", "${brightness.roundToInt()}", brightness, -40f..40f) { brightness = it }

            Button(
                onClick = {
                    onApply(
                        initial.copy(
                            shadowRemoval = shadow,
                            sharpness = sharpness,
                            stampBoost = stampBoost,
                            contrast = contrast,
                            brightness = brightness.roundToInt(),
                            dewarp = dewarp,
                            aiSuperRes = aiSuperRes,
                            aspectModeId = aspect.id
                        )
                    )
                },
                modifier = Modifier
                    .fillMaxWidth()
                    .height(48.dp),
                shape = RoundedCornerShape(14.dp)
            ) {
                Text("应用画质调校", fontWeight = FontWeight.Bold)
            }
        }
    }
}

@Composable
private fun TuneSliderRow(
    label: String,
    valueText: String,
    value: Float,
    range: ClosedFloatingPointRange<Float>,
    onChange: (Float) -> Unit
) {
    Column {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Text(label, style = MaterialTheme.typography.bodySmall)
            Text(valueText, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.primary, fontWeight = FontWeight.SemiBold)
        }
        Slider(value = value, onValueChange = onChange, valueRange = range)
    }
}
