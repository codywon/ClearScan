package com.codywon.clearscan.ui.screens

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.CameraAlt
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.Checklist
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.DocumentScanner
import androidx.compose.material.icons.rounded.Edit
import androidx.compose.material.icons.rounded.MoreVert
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExtendedFloatingActionButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SmallFloatingActionButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.codywon.clearscan.data.DocumentGroup
import com.codywon.clearscan.data.DocumentRepository
import com.codywon.clearscan.data.PdfLayout
import com.codywon.clearscan.data.PdfQuality
import com.codywon.clearscan.ui.MainUiState
import com.codywon.clearscan.ui.PdfAction
import com.codywon.clearscan.ui.PngAction
import com.codywon.clearscan.ui.components.FileBitmapImage
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@OptIn(ExperimentalMaterial3Api::class, ExperimentalFoundationApi::class)
@Composable
fun LibraryScreen(
    state: MainUiState,
    repository: DocumentRepository,
    onSearchChange: (String) -> Unit,
    onOpenDocument: (String) -> Unit,
    onStartCamera: () -> Unit,
    onPickGallery: () -> Unit,
    onRenameDocument: (String, String) -> Unit,
    onDeleteDocument: (String) -> Unit,
    onDeleteDocuments: (Set<String>) -> Unit = { ids -> ids.forEach(onDeleteDocument) },
    onExportPdf: (DocumentGroup, String, PdfLayout, PdfQuality, PdfAction) -> Unit,
    onExportPng: (DocumentGroup, PngAction) -> Unit = { _, _ -> }
) {
    val scrollBehavior = TopAppBarDefaults.pinnedScrollBehavior()
    val haptic = LocalHapticFeedback.current
    var searchExpanded by remember { mutableStateOf(false) }
    var selectionMode by remember { mutableStateOf(false) }
    var selectedDocIds by remember { mutableStateOf<Set<String>>(emptySet()) }
    var showBatchDeleteDialog by remember { mutableStateOf(false) }
    var renamingDoc by remember { mutableStateOf<DocumentGroup?>(null) }
    var deletingDoc by remember { mutableStateOf<DocumentGroup?>(null) }
    var sharingDoc by remember { mutableStateOf<DocumentGroup?>(null) }

    val filteredDocs = remember(state.documents, state.searchQuery) {
        val q = state.searchQuery.trim()
        if (q.isEmpty()) state.documents
        else state.documents.filter { it.title.contains(q, ignoreCase = true) }
    }

    LaunchedEffect(state.documents) {
        val validIds = state.documents.mapTo(HashSet()) { it.id }
        if (selectedDocIds.any { it !in validIds }) {
            selectedDocIds = selectedDocIds.filterTo(HashSet()) { it in validIds }
        }
        if (state.documents.isEmpty() && selectionMode) {
            selectionMode = false
            selectedDocIds = emptySet()
        }
    }

    BackHandler(enabled = selectionMode) {
        selectionMode = false
        selectedDocIds = emptySet()
    }

    val allVisibleSelected = filteredDocs.isNotEmpty() && filteredDocs.all { it.id in selectedDocIds }

    Scaffold(
        modifier = Modifier.nestedScroll(scrollBehavior.nestedScrollConnection),
        topBar = {
            if (selectionMode) {
                TopAppBar(
                    navigationIcon = {
                        IconButton(onClick = {
                            selectionMode = false
                            selectedDocIds = emptySet()
                        }) {
                            Icon(Icons.Rounded.Close, contentDescription = "退出多选")
                        }
                    },
                    title = {
                        Text(
                            text = "已选 ${selectedDocIds.size} 项",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold
                        )
                    },
                    actions = {
                        TextButton(
                            onClick = {
                                selectedDocIds = if (allVisibleSelected) {
                                    emptySet()
                                } else {
                                    filteredDocs.mapTo(HashSet()) { it.id }
                                }
                            },
                            enabled = filteredDocs.isNotEmpty()
                        ) {
                            Text(
                                text = if (allVisibleSelected) "取消全选" else "全选",
                                fontWeight = FontWeight.SemiBold
                            )
                        }
                    },
                    colors = TopAppBarDefaults.topAppBarColors(
                        containerColor = MaterialTheme.colorScheme.surface,
                        scrolledContainerColor = MaterialTheme.colorScheme.surface
                    ),
                    scrollBehavior = scrollBehavior
                )
            } else {
                TopAppBar(
                    title = {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            Text(
                                text = "极清扫描",
                                style = MaterialTheme.typography.titleLarge,
                                fontWeight = FontWeight.Bold
                            )
                            if (state.docAlignerReady || state.uvDocReady) {
                                Surface(
                                    shape = RoundedCornerShape(999.dp),
                                    color = MaterialTheme.colorScheme.primaryContainer
                                ) {
                                    Row(
                                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.spacedBy(3.dp)
                                    ) {
                                        Icon(
                                            Icons.Rounded.AutoAwesome,
                                            contentDescription = null,
                                            modifier = Modifier.size(12.dp),
                                            tint = MaterialTheme.colorScheme.onPrimaryContainer
                                        )
                                        Text(
                                            text = "离线 AI",
                                            style = MaterialTheme.typography.labelSmall,
                                            color = MaterialTheme.colorScheme.onPrimaryContainer,
                                            fontWeight = FontWeight.SemiBold
                                        )
                                    }
                                }
                            }
                        }
                    },
                    actions = {
                        if (state.documents.isNotEmpty()) {
                            IconButton(onClick = {
                                selectionMode = true
                                selectedDocIds = emptySet()
                            }) {
                                Icon(
                                    Icons.Rounded.Checklist,
                                    contentDescription = "批量管理"
                                )
                            }
                        }
                        IconButton(onClick = {
                            searchExpanded = !searchExpanded
                            if (!searchExpanded) onSearchChange("")
                        }) {
                            Icon(
                                if (searchExpanded) Icons.Rounded.Close else Icons.Rounded.Search,
                                contentDescription = "搜索文档"
                            )
                        }
                    },
                    colors = TopAppBarDefaults.topAppBarColors(
                        containerColor = MaterialTheme.colorScheme.background,
                        scrolledContainerColor = MaterialTheme.colorScheme.surface
                    ),
                    scrollBehavior = scrollBehavior
                )
            }
        },
        bottomBar = {
            if (selectionMode) {
                Surface(
                    color = MaterialTheme.colorScheme.surface,
                    tonalElevation = 6.dp,
                    shadowElevation = 10.dp
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .navigationBarsPadding()
                            .padding(horizontal = 16.dp, vertical = 12.dp),
                        horizontalArrangement = Arrangement.spacedBy(12.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        OutlinedButton(
                            onClick = {
                                selectionMode = false
                                selectedDocIds = emptySet()
                            },
                            shape = RoundedCornerShape(14.dp),
                            modifier = Modifier
                                .weight(1f)
                                .height(46.dp)
                        ) {
                            Text("取消", fontWeight = FontWeight.SemiBold)
                        }
                        Button(
                            onClick = { showBatchDeleteDialog = true },
                            enabled = selectedDocIds.isNotEmpty(),
                            shape = RoundedCornerShape(14.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = MaterialTheme.colorScheme.error,
                                contentColor = MaterialTheme.colorScheme.onError
                            ),
                            modifier = Modifier
                                .weight(1.4f)
                                .height(46.dp)
                        ) {
                            Icon(
                                Icons.Rounded.DeleteOutline,
                                contentDescription = null,
                                modifier = Modifier.size(18.dp)
                            )
                            Spacer(Modifier.width(6.dp))
                            Text(
                                text = if (selectedDocIds.isEmpty()) "删除所选" else "删除所选 (${selectedDocIds.size})",
                                fontWeight = FontWeight.Bold
                            )
                        }
                    }
                }
            }
        },
        floatingActionButton = {
            if (!selectionMode) {
                Column(
                    horizontalAlignment = Alignment.End,
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    SmallFloatingActionButton(
                        onClick = onPickGallery,
                        containerColor = MaterialTheme.colorScheme.surface,
                        contentColor = MaterialTheme.colorScheme.primary,
                        shape = CircleShape
                    ) {
                        Icon(Icons.Rounded.PhotoLibrary, contentDescription = "从相册导入")
                    }

                    ExtendedFloatingActionButton(
                        onClick = onStartCamera,
                        icon = { Icon(Icons.Rounded.CameraAlt, contentDescription = null) },
                        text = { Text("拍照扫描", fontWeight = FontWeight.SemiBold) },
                        containerColor = MaterialTheme.colorScheme.primary,
                        contentColor = MaterialTheme.colorScheme.onPrimary,
                        shape = RoundedCornerShape(18.dp)
                    )
                }
            }
        }
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
        ) {
            if (searchExpanded && !selectionMode) {
                OutlinedTextField(
                    value = state.searchQuery,
                    onValueChange = onSearchChange,
                    placeholder = { Text("搜索扫描文档名称…") },
                    singleLine = true,
                    leadingIcon = { Icon(Icons.Rounded.Search, contentDescription = null) },
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp, vertical = 6.dp),
                    shape = RoundedCornerShape(14.dp)
                )
            }

            if (filteredDocs.isEmpty()) {
                EmptyLibraryGuide(
                    isSearching = state.searchQuery.isNotBlank(),
                    onStartCamera = onStartCamera,
                    onPickGallery = onPickGallery
                )
            } else {
                LazyVerticalGrid(
                    columns = GridCells.Fixed(2),
                    contentPadding = PaddingValues(
                        start = 16.dp,
                        end = 16.dp,
                        top = 8.dp,
                        bottom = if (selectionMode) 24.dp else 128.dp
                    ),
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                    modifier = Modifier.fillMaxSize()
                ) {
                    items(filteredDocs, key = { it.id }) { doc ->
                        val isSelected = doc.id in selectedDocIds
                        DocumentCard(
                            doc = doc,
                            repository = repository,
                            selectionMode = selectionMode,
                            selected = isSelected,
                            onClick = {
                                if (selectionMode) {
                                    selectedDocIds = if (isSelected) {
                                        selectedDocIds - doc.id
                                    } else {
                                        selectedDocIds + doc.id
                                    }
                                } else {
                                    onOpenDocument(doc.id)
                                }
                            },
                            onLongClick = {
                                haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                if (!selectionMode) {
                                    selectionMode = true
                                    selectedDocIds = setOf(doc.id)
                                } else {
                                    selectedDocIds = if (isSelected) {
                                        selectedDocIds - doc.id
                                    } else {
                                        selectedDocIds + doc.id
                                    }
                                }
                            },
                            onShare = { sharingDoc = doc },
                            onRename = { renamingDoc = doc },
                            onDelete = { deletingDoc = doc }
                        )
                    }
                }
            }
        }
    }

    if (showBatchDeleteDialog && selectedDocIds.isNotEmpty()) {
        val selectedDocs = state.documents.filter { it.id in selectedDocIds }
        val totalPages = selectedDocs.sumOf { it.pages.size }
        AlertDialog(
            onDismissRequest = { showBatchDeleteDialog = false },
            title = { Text("批量删除 ${selectedDocs.size} 份文档？") },
            text = { Text("所选 ${selectedDocs.size} 份文档（共 $totalPages 页）将被永久移除，无法恢复。") },
            confirmButton = {
                TextButton(onClick = {
                    val ids = selectedDocIds
                    showBatchDeleteDialog = false
                    selectionMode = false
                    selectedDocIds = emptySet()
                    onDeleteDocuments(ids)
                }) { Text("确认删除", color = MaterialTheme.colorScheme.error, fontWeight = FontWeight.Bold) }
            },
            dismissButton = {
                TextButton(onClick = { showBatchDeleteDialog = false }) { Text("取消") }
            }
        )
    }

    renamingDoc?.let { doc ->
        var draft by remember(doc.id) { mutableStateOf(doc.title) }
        AlertDialog(
            onDismissRequest = { renamingDoc = null },
            title = { Text("重命名文档") },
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
                    onRenameDocument(doc.id, draft)
                    renamingDoc = null
                }) { Text("保存") }
            },
            dismissButton = {
                TextButton(onClick = { renamingDoc = null }) { Text("取消") }
            }
        )
    }

    deletingDoc?.let { doc ->
        AlertDialog(
            onDismissRequest = { deletingDoc = null },
            title = { Text("删除文档？") },
            text = { Text("「${doc.title}」（共 ${doc.pages.size} 页）将被永久移除，无法恢复。") },
            confirmButton = {
                TextButton(onClick = {
                    onDeleteDocument(doc.id)
                    deletingDoc = null
                }) { Text("删除", color = MaterialTheme.colorScheme.error) }
            },
            dismissButton = {
                TextButton(onClick = { deletingDoc = null }) { Text("取消") }
            }
        )
    }

    sharingDoc?.let { doc ->
        PdfShareSheet(
            document = doc,
            currentPageIndex = 0,
            onDismiss = { sharingDoc = null },
            onExport = { title, layout, quality, action ->
                onExportPdf(doc, title, layout, quality, action)
            },
            onExportPng = { action ->
                onExportPng(doc, action)
            }
        )
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun DocumentCard(
    doc: DocumentGroup,
    repository: DocumentRepository,
    selectionMode: Boolean,
    selected: Boolean,
    onClick: () -> Unit,
    onLongClick: () -> Unit,
    onShare: () -> Unit,
    onRename: () -> Unit,
    onDelete: () -> Unit
) {
    var menuExpanded by remember { mutableStateOf(false) }
    val coverPage = doc.pages.firstOrNull()
    val dateLabel = remember(doc.updatedAt) {
        SimpleDateFormat("MM/dd HH:mm", Locale.CHINA).format(Date(doc.updatedAt))
    }

    Card(
        shape = RoundedCornerShape(18.dp),
        colors = CardDefaults.cardColors(
            containerColor = if (selected) {
                MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.35f)
            } else {
                MaterialTheme.colorScheme.surface
            }
        ),
        border = if (selected) BorderStroke(2.dp, MaterialTheme.colorScheme.primary) else null,
        elevation = CardDefaults.cardElevation(defaultElevation = if (selected) 3.dp else 1.dp),
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(18.dp))
            .combinedClickable(
                onClick = onClick,
                onLongClick = onLongClick
            )
    ) {
        Column {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .aspectRatio(0.78f)
                    .padding(8.dp)
                    .clip(RoundedCornerShape(12.dp))
                    .background(MaterialTheme.colorScheme.surfaceVariant)
            ) {
                if (coverPage != null) {
                    FileBitmapImage(
                        file = repository.thumbFile(coverPage.id),
                        cacheKey = coverPage.updatedAt,
                        contentDescription = doc.title,
                        contentScale = ContentScale.Crop,
                        maxDim = 600,
                        modifier = Modifier.fillMaxSize()
                    )
                }

                if (selectionMode) {
                    Box(
                        modifier = Modifier
                            .align(Alignment.TopStart)
                            .padding(8.dp)
                            .size(26.dp)
                            .clip(CircleShape)
                            .background(
                                if (selected) MaterialTheme.colorScheme.primary
                                else Color.Black.copy(alpha = 0.36f)
                            )
                            .border(
                                width = 2.dp,
                                color = if (selected) MaterialTheme.colorScheme.primary else Color.White,
                                shape = CircleShape
                            ),
                        contentAlignment = Alignment.Center
                    ) {
                        if (selected) {
                            Icon(
                                Icons.Rounded.Check,
                                contentDescription = "已选中",
                                tint = MaterialTheme.colorScheme.onPrimary,
                                modifier = Modifier.size(16.dp)
                            )
                        }
                    }
                }

                // 页数徽标
                Surface(
                    shape = RoundedCornerShape(999.dp),
                    color = Color.Black.copy(alpha = 0.62f),
                    modifier = Modifier
                        .align(Alignment.BottomEnd)
                        .padding(8.dp)
                ) {
                    Text(
                        text = "${doc.pages.size} 页",
                        color = Color.White,
                        style = MaterialTheme.typography.labelSmall,
                        fontWeight = FontWeight.SemiBold,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                    )
                }
            }

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(start = 12.dp, end = if (selectionMode) 12.dp else 4.dp, bottom = 10.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = doc.title,
                        style = MaterialTheme.typography.bodyMedium,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                    Text(
                        text = dateLabel,
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
                if (!selectionMode) {
                    Box {
                        IconButton(onClick = { menuExpanded = true }, modifier = Modifier.size(34.dp)) {
                            Icon(
                                Icons.Rounded.MoreVert,
                                contentDescription = "更多操作",
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.size(18.dp)
                            )
                        }
                        DropdownMenu(expanded = menuExpanded, onDismissRequest = { menuExpanded = false }) {
                            DropdownMenuItem(
                                text = { Text("分享 PDF") },
                                leadingIcon = { Icon(Icons.Rounded.Share, contentDescription = null) },
                                onClick = { menuExpanded = false; onShare() }
                            )
                            DropdownMenuItem(
                                text = { Text("重命名") },
                                leadingIcon = { Icon(Icons.Rounded.Edit, contentDescription = null) },
                                onClick = { menuExpanded = false; onRename() }
                            )
                            DropdownMenuItem(
                                text = { Text("删除", color = MaterialTheme.colorScheme.error) },
                                leadingIcon = {
                                    Icon(
                                        Icons.Rounded.DeleteOutline,
                                        contentDescription = null,
                                        tint = MaterialTheme.colorScheme.error
                                    )
                                },
                                onClick = { menuExpanded = false; onDelete() }
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun EmptyLibraryGuide(
    isSearching: Boolean,
    onStartCamera: () -> Unit,
    onPickGallery: () -> Unit
) {
    Box(
        modifier = Modifier
            .fillMaxSize()
            .padding(32.dp),
        contentAlignment = Alignment.Center
    ) {
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Surface(
                shape = RoundedCornerShape(24.dp),
                color = MaterialTheme.colorScheme.primaryContainer,
                modifier = Modifier.size(76.dp)
            ) {
                Box(contentAlignment = Alignment.Center) {
                    Icon(
                        Icons.Rounded.DocumentScanner,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.size(38.dp)
                    )
                }
            }
            Text(
                text = if (isSearching) "没有匹配的文档" else "比扫描仪更清透的随身扫描",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold
            )
            Text(
                text = if (isSearching) "试试更换搜索关键词" else "全离线 AI 自动切边 · 去阴影纯白漂白 · 合同红章保色 · 书页曲面展平 · 一键分享高清 PDF",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.padding(horizontal = 12.dp)
            )
            if (!isSearching) {
                Spacer(Modifier.height(6.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    OutlinedButton(onClick = onPickGallery, shape = RoundedCornerShape(14.dp)) {
                        Icon(Icons.Rounded.PhotoLibrary, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("相册选图")
                    }
                }
            }
        }
    }
}
