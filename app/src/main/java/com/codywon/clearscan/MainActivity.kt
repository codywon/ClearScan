package com.codywon.clearscan

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.viewmodel.compose.viewModel
import com.codywon.clearscan.ui.AppRoute
import com.codywon.clearscan.ui.MainViewModel
import com.codywon.clearscan.ui.screens.CameraScreen
import com.codywon.clearscan.ui.screens.CropScreen
import com.codywon.clearscan.ui.screens.DocumentDetailScreen
import com.codywon.clearscan.ui.screens.LibraryScreen
import com.codywon.clearscan.ui.theme.ClearScanTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            ClearScanTheme {
                ClearScanRoot()
            }
        }
    }
}

@Composable
private fun ClearScanRoot(vm: MainViewModel = viewModel()) {
    val state by vm.uiState.collectAsState()
    val context = LocalContext.current
    val snackbarHostState = remember { SnackbarHostState() }

    var pendingCameraAppendDocId by remember { mutableStateOf<String?>(null) }
    var pendingGalleryAppendDocId by remember { mutableStateOf<String?>(null) }

    val cameraPermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            vm.openCamera(pendingCameraAppendDocId)
        } else {
            vm.showToast("需要相机权限才能直接拍摄扫描文档，也可以从相册导入")
        }
    }

    val galleryLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickMultipleVisualMedia(maxItems = 30)
    ) { uris ->
        if (uris.isNotEmpty()) {
            vm.importGalleryUris(uris, pendingGalleryAppendDocId)
        }
    }

    fun launchCamera(appendToDocId: String? = null) {
        pendingCameraAppendDocId = appendToDocId
        val granted = ContextCompat.checkSelfPermission(
            context,
            Manifest.permission.CAMERA
        ) == PackageManager.PERMISSION_GRANTED
        if (granted) {
            vm.openCamera(appendToDocId)
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    fun launchGallery(appendToDocId: String? = null) {
        pendingGalleryAppendDocId = appendToDocId
        galleryLauncher.launch(
            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
        )
    }

    LaunchedEffect(state.toastMessage) {
        val msg = state.toastMessage ?: return@LaunchedEffect
        snackbarHostState.showSnackbar(msg)
        vm.clearToast()
    }

    BackHandler(enabled = state.route !is AppRoute.Library && state.busyMessage == null) {
        vm.navigateBack()
    }

    Box(modifier = Modifier.fillMaxSize()) {
        AnimatedContent(
            targetState = state.route,
            transitionSpec = { fadeIn() togetherWith fadeOut() },
            label = "RouteTransition"
        ) { route ->
            when (route) {
                is AppRoute.Library -> LibraryScreen(
                    state = state,
                    repository = vm.repository,
                    onSearchChange = vm::setSearchQuery,
                    onOpenDocument = { docId -> vm.openDocument(docId) },
                    onStartCamera = { launchCamera(null) },
                    onPickGallery = { launchGallery(null) },
                    onRenameDocument = vm::renameDocument,
                    onDeleteDocument = vm::deleteDocument,
                    onDeleteDocuments = vm::deleteDocuments,
                    onExportPdf = { doc, title, layout, quality, action ->
                        vm.exportAndActionPdf(context, doc, title, layout, quality, action)
                    },
                    onExportPng = { doc, action ->
                        vm.exportAndActionPng(context, doc, 0, action)
                    }
                )

                is AppRoute.Camera -> CameraScreen(
                    aiModels = vm.aiModels,
                    onClose = { vm.navigateBack() },
                    onPickGallery = { launchGallery(route.appendToDocId) },
                    onCompleteCaptures = { files ->
                        vm.importCapturedFiles(files, route.appendToDocId)
                    }
                )

                is AppRoute.DocumentDetail -> {
                    val doc = state.documents.firstOrNull { it.id == route.docId }
                    if (doc != null) {
                        DocumentDetailScreen(
                            document = doc,
                            initialPageIndex = route.initialPageIndex,
                            repository = vm.repository,
                            uvDocReady = state.uvDocReady,
                            textSrReady = state.textSrReady,
                            onBack = { vm.openLibrary() },
                            onRename = { newTitle -> vm.renameDocument(doc.id, newTitle) },
                            onOpenCrop = { pageId -> vm.openCrop(doc.id, pageId) },
                            onUpdateOptions = { pageId, opts, hint ->
                                vm.updatePageOptions(doc.id, pageId, opts, hint)
                            },
                            onApplyToAll = { opts -> vm.applyOptionsToAllPages(doc.id, opts) },
                            onAddPageCamera = { launchCamera(doc.id) },
                            onAddPageGallery = { launchGallery(doc.id) },
                            onMovePage = { from, to -> vm.movePage(doc.id, from, to) },
                            onDeletePage = { pageId -> vm.deletePage(doc.id, pageId) },
                            onExportPdf = { title, layout, quality, action ->
                                vm.exportAndActionPdf(context, doc, title, layout, quality, action)
                            },
                            onExportPng = { pageIdx, action ->
                                vm.exportAndActionPng(context, doc, pageIdx, action)
                            }
                        )
                    } else {
                        LaunchedEffect(Unit) { vm.openLibrary() }
                    }
                }

                is AppRoute.Crop -> {
                    val doc = state.documents.firstOrNull { it.id == route.docId }
                    val page = doc?.pages?.firstOrNull { it.id == route.pageId }
                    if (doc != null && page != null) {
                        CropScreen(
                            originalFile = vm.repository.originalFile(page.id),
                            initialQuad = page.quad,
                            docAlignerReady = state.docAlignerReady,
                            onBack = { vm.navigateBack() },
                            onRedetect = { useAi, cb -> vm.redetectQuad(doc.id, page.id, useAi, cb) },
                            onApplyCrop = { quad, rotDelta ->
                                vm.applyCropAndReturn(doc.id, page.id, quad, rotDelta)
                            }
                        )
                    } else {
                        LaunchedEffect(Unit) { vm.openLibrary() }
                    }
                }
            }
        }

        // 全局柔和加载浮层
        state.busyMessage?.let { msg ->
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color.Black.copy(alpha = 0.48f)),
                contentAlignment = Alignment.Center
            ) {
                Surface(
                    shape = RoundedCornerShape(20.dp),
                    color = MaterialTheme.colorScheme.surface,
                    tonalElevation = 8.dp
                ) {
                    Column(
                        modifier = Modifier.padding(horizontal = 28.dp, vertical = 22.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.Center
                    ) {
                        CircularProgressIndicator(color = MaterialTheme.colorScheme.primary)
                        Spacer(Modifier.height(14.dp))
                        Text(
                            text = msg,
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurface
                        )
                    }
                }
            }
        }

        SnackbarHost(
            hostState = snackbarHostState,
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .padding(bottom = 24.dp)
        )
    }
}
