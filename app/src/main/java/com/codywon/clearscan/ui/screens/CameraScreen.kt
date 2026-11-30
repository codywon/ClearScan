package com.codywon.clearscan.ui.screens

import android.os.SystemClock
import android.view.ViewGroup
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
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
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.FlashAuto
import androidx.compose.material.icons.rounded.FlashOff
import androidx.compose.material.icons.rounded.FlashOn
import androidx.compose.material.icons.rounded.GridOff
import androidx.compose.material.icons.rounded.GridOn
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material3.Icon
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import com.codywon.clearscan.data.QuadPoint
import com.codywon.clearscan.engine.LiveQuadState
import com.codywon.clearscan.engine.OnnxAiModels
import com.codywon.clearscan.engine.RealtimeQuadAnalyzer
import com.codywon.clearscan.ui.components.FileBitmapImage
import com.codywon.clearscan.ui.theme.EmeraldBright
import com.codywon.clearscan.ui.theme.EmeraldPrimary
import kotlinx.coroutines.delay
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.max

/**
 * 全能扫描王级丝滑扫描相机：
 * - DocAligner ONNX 实时 AI 自动锁边浮窗（精确 Center-Crop 坐标映射，全面屏 100% 紧贴纸边）
 * - 自动稳定拍摄开关（稳住纸张 ~0.8s 自动震动快门，支持 2s 防连拍冷却）
 * - 点击任意位置精准对焦 + 对焦圆环动效
 * - 单页 / 连续多页速拍 + 闪光灯 + 网格线 + 相册直导
 */
@Composable
fun CameraScreen(
    aiModels: OnnxAiModels,
    onClose: () -> Unit,
    onPickGallery: () -> Unit,
    onCompleteCaptures: (List<File>) -> Unit
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val haptic = LocalHapticFeedback.current

    var flashMode by remember { mutableIntStateOf(ImageCapture.FLASH_MODE_AUTO) }
    var showGrid by remember { mutableStateOf(false) }
    var batchMode by remember { mutableStateOf(true) }
    var autoCapture by remember { mutableStateOf(true) }
    var shutterFlash by remember { mutableStateOf(false) }
    var isCapturing by remember { mutableStateOf(false) }
    var lastAutoShotMs by remember { mutableLongStateOf(0L) }
    var lastAutoFocusMs by remember { mutableLongStateOf(0L) }
    var focusTapOffset by remember { mutableStateOf<Offset?>(null) }

    var liveState by remember {
        mutableStateOf(LiveQuadState(null, 0, 0, 0f, false))
    }

    val capturedFiles = remember { mutableStateListOf<File>() }
    val analysisExecutor = remember { Executors.newSingleThreadExecutor() }

    var cameraRef by remember { mutableStateOf<Camera?>(null) }
    var previewViewRef by remember { mutableStateOf<PreviewView?>(null) }
    val imageCapture = remember {
        ImageCapture.Builder()
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY)
            .build()
    }

    LaunchedEffect(flashMode) {
        imageCapture.flashMode = flashMode
    }

    LaunchedEffect(shutterFlash) {
        if (shutterFlash) {
            delay(130)
            shutterFlash = false
        }
    }

    LaunchedEffect(focusTapOffset) {
        if (focusTapOffset != null) {
            delay(850)
            focusTapOffset = null
        }
    }

    DisposableEffect(Unit) {
        onDispose {
            analysisExecutor.shutdown()
        }
    }

    fun takePhoto() {
        if (isCapturing) return
        isCapturing = true
        shutterFlash = true
        lastAutoShotMs = SystemClock.elapsedRealtime()
        haptic.performHapticFeedback(HapticFeedbackType.LongPress)

        val dir = File(context.cacheDir, "cam_captures").apply { mkdirs() }
        val outFile = File(dir, "cap_${System.currentTimeMillis()}.jpg")
        val outputOpts = ImageCapture.OutputFileOptions.Builder(outFile).build()
        imageCapture.takePicture(
            outputOpts,
            ContextCompat.getMainExecutor(context),
            object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(outputFileResults: ImageCapture.OutputFileResults) {
                    isCapturing = false
                    if (batchMode) {
                        capturedFiles.add(outFile)
                    } else {
                        val all = capturedFiles.toList() + outFile
                        capturedFiles.clear()
                        onCompleteCaptures(all)
                    }
                }

                override fun onError(exception: ImageCaptureException) {
                    isCapturing = false
                    outFile.delete()
                }
            }
        )
    }

    // 锁边初步稳定或检测到画面偏虚时自动对文档中心触发精准对焦（提前锁定整页中心景深，避免上半页失焦发虚！）
    LaunchedEffect(liveState.stabilityProgress >= 0.18f, liveState.isSharp, isCapturing) {
        val q = liveState.quad
        val needAf = !liveState.isSharp || liveState.stabilityProgress >= 0.18f
        if (q != null && q.size == 4 && needAf && !isCapturing &&
            liveState.frameWidth > 0 && liveState.frameHeight > 0
        ) {
            val now = SystemClock.elapsedRealtime()
            val cooldown = if (!liveState.isSharp) 1200L else 1800L
            if (now - lastAutoFocusMs > cooldown) {
                val pv = previewViewRef
                val cam = cameraRef
                if (pv != null && cam != null && pv.width > 0 && pv.height > 0) {
                    lastAutoFocusMs = now
                    val mapped = mapQuadFillCenter(
                        quad = q,
                        srcW = liveState.frameWidth.toFloat(),
                        srcH = liveState.frameHeight.toFloat(),
                        viewW = pv.width.toFloat(),
                        viewH = pv.height.toFloat()
                    )
                    val byY = mapped.sortedBy { it.y }
                    val topX = (byY[0].x + byY[1].x) * 0.5f
                    val topY = (byY[0].y + byY[1].y) * 0.5f
                    val botX = (byY[2].x + byY[3].x) * 0.5f
                    val botY = (byY[2].y + byY[3].y) * 0.5f
                    // 偏上 35% 主对焦点（锁死顶部 6pt 小字表头景深）+ 52% 中心辅对焦点（兼顾三折页全局）
                    val upperX = (topX * 0.65f + botX * 0.35f).coerceIn(0f, pv.width.toFloat())
                    val upperY = (topY * 0.65f + botY * 0.35f).coerceIn(0f, pv.height.toFloat())
                    val midX = (topX * 0.48f + botX * 0.52f).coerceIn(0f, pv.width.toFloat())
                    val midY = (topY * 0.48f + botY * 0.52f).coerceIn(0f, pv.height.toFloat())
                    val ptUpper = pv.meteringPointFactory.createPoint(upperX, upperY)
                    val ptMid = pv.meteringPointFactory.createPoint(midX, midY)
                    val action = FocusMeteringAction.Builder(ptUpper, FocusMeteringAction.FLAG_AF or FocusMeteringAction.FLAG_AE)
                        .addPoint(ptMid, FocusMeteringAction.FLAG_AF)
                        .setAutoCancelDuration(3, TimeUnit.SECONDS)
                        .build()
                    cam.cameraControl.startFocusAndMetering(action)
                }
            }
        }
    }

    // 开启「自动拍」时：文档稳定锁边满进度后自动触发拍摄（内置 2.4s 冷却，给用户翻页时间）
    LaunchedEffect(liveState.isLocked, autoCapture, isCapturing) {
        if (autoCapture && liveState.isLocked && !isCapturing) {
            val now = SystemClock.elapsedRealtime()
            if (now - lastAutoShotMs > 2400L) {
                takePhoto()
            }
        }
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color.Black)
    ) {
        // 全屏 CameraX 预览 + 点击对焦
        AndroidView(
            modifier = Modifier
                .fillMaxSize()
                .pointerInput(Unit) {
                    detectTapGestures { offset ->
                        focusTapOffset = offset
                        val pv = previewViewRef ?: return@detectTapGestures
                        val cam = cameraRef ?: return@detectTapGestures
                        val factory = pv.meteringPointFactory
                        val pt = factory.createPoint(offset.x, offset.y)
                        val action = FocusMeteringAction.Builder(pt)
                            .setAutoCancelDuration(3, TimeUnit.SECONDS)
                            .build()
                        cam.cameraControl.startFocusAndMetering(action)
                    }
                },
            factory = { ctx ->
                val previewView = PreviewView(ctx).apply {
                    layoutParams = ViewGroup.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.MATCH_PARENT
                    )
                    scaleType = PreviewView.ScaleType.FILL_CENTER
                }
                previewViewRef = previewView
                val cameraProviderFuture = ProcessCameraProvider.getInstance(ctx)
                cameraProviderFuture.addListener({
                    val provider = cameraProviderFuture.get()
                    val preview = Preview.Builder().build().also {
                        it.surfaceProvider = previewView.surfaceProvider
                    }
                    val analysis = ImageAnalysis.Builder()
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build().also { ia ->
                            ia.setAnalyzer(
                                analysisExecutor,
                                RealtimeQuadAnalyzer(aiModels) { st ->
                                    liveState = st
                                }
                            )
                        }
                    try {
                        provider.unbindAll()
                        cameraRef = provider.bindToLifecycle(
                            lifecycleOwner,
                            CameraSelector.DEFAULT_BACK_CAMERA,
                            preview,
                            imageCapture,
                            analysis
                        )
                    } catch (_: Exception) {
                        try {
                            cameraRef = provider.bindToLifecycle(
                                lifecycleOwner,
                                CameraSelector.DEFAULT_FRONT_CAMERA,
                                preview,
                                imageCapture
                            )
                        } catch (_: Exception) {
                        }
                    }
                }, ContextCompat.getMainExecutor(ctx))
                previewView
            }
        )

        // 实时精准映射 AI 锁边浮窗 + 稳定锁定圆环 + 点击对焦框
        Canvas(modifier = Modifier.fillMaxSize()) {
            if (showGrid) {
                val gridColor = Color.White.copy(alpha = 0.22f)
                drawLine(gridColor, Offset(size.width / 3f, 0f), Offset(size.width / 3f, size.height), 1.5f)
                drawLine(gridColor, Offset(size.width * 2f / 3f, 0f), Offset(size.width * 2f / 3f, size.height), 1.5f)
                drawLine(gridColor, Offset(0f, size.height / 3f), Offset(size.width, size.height / 3f), 1.5f)
                drawLine(gridColor, Offset(0f, size.height * 2f / 3f), Offset(size.width, size.height * 2f / 3f), 1.5f)
            }

            val q = liveState.quad
            if (q != null && q.size == 4 && liveState.frameWidth > 0 && liveState.frameHeight > 0) {
                val pts = mapQuadFillCenter(
                    quad = q,
                    srcW = liveState.frameWidth.toFloat(),
                    srcH = liveState.frameHeight.toFloat(),
                    viewW = size.width,
                    viewH = size.height
                )

                val lockedColor = if (liveState.isLocked) Color(0xFF34D399) else EmeraldBright
                val path = Path().apply {
                    moveTo(pts[0].x, pts[0].y)
                    lineTo(pts[1].x, pts[1].y)
                    lineTo(pts[2].x, pts[2].y)
                    lineTo(pts[3].x, pts[3].y)
                    close()
                }
                // 半透明扫描浮窗填充 + 锐利锁边
                drawPath(path, color = lockedColor.copy(alpha = if (liveState.isLocked) 0.24f else 0.14f))
                drawPath(path, color = lockedColor, style = Stroke(width = if (liveState.isLocked) 7.5f else 5.5f))

                // 四个发光圆点角标
                pts.forEach { p ->
                    drawCircle(color = lockedColor, radius = 13f, center = p)
                    drawCircle(color = Color.White, radius = 6.5f, center = p)
                }

                // 当开启自动拍且正在稳住锁边时，在文档中心绘制丝滑锁定进度环
                if (autoCapture && liveState.stabilityProgress > 0.08f) {
                    val cx = pts.map { it.x }.average().toFloat()
                    val cy = pts.map { it.y }.average().toFloat()
                    val r = 46f
                    drawCircle(
                        color = Color.Black.copy(alpha = 0.35f),
                        radius = r,
                        center = Offset(cx, cy)
                    )
                    drawArc(
                        color = lockedColor,
                        startAngle = -90f,
                        sweepAngle = 360f * liveState.stabilityProgress,
                        useCenter = false,
                        topLeft = Offset(cx - r, cy - r),
                        size = Size(r * 2f, r * 2f),
                        style = Stroke(width = 7f, cap = StrokeCap.Round)
                    )
                }
            }

            // 点击对焦圆框
            focusTapOffset?.let { tap ->
                drawCircle(
                    color = EmeraldBright,
                    radius = 44f,
                    center = tap,
                    style = Stroke(width = 3.5f)
                )
            }
        }

        // 拍照瞬闪反馈
        AnimatedVisibility(visible = shutterFlash, enter = fadeIn(), exit = fadeOut()) {
            Box(modifier = Modifier.fillMaxSize().background(Color.White.copy(alpha = 0.45f)))
        }

        // 顶部等高极简工具条（全控件统一 40.dp 高度，留白充裕，任意窄屏零拥挤零重叠）
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .statusBarsPadding()
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Box(
                modifier = Modifier
                    .size(40.dp)
                    .clip(CircleShape)
                    .background(Color.Black.copy(alpha = 0.50f))
                    .clickable {
                        capturedFiles.forEach { it.delete() }
                        capturedFiles.clear()
                        onClose()
                    },
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    Icons.Rounded.Close,
                    contentDescription = "关闭相机",
                    tint = Color.White,
                    modifier = Modifier.size(20.dp)
                )
            }

            Row(
                horizontalArrangement = Arrangement.spacedBy(10.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                // 自动稳拍开关（等高 40.dp 胶囊）
                Surface(
                    shape = RoundedCornerShape(999.dp),
                    color = if (autoCapture) EmeraldPrimary else Color.Black.copy(alpha = 0.50f),
                    modifier = Modifier
                        .height(40.dp)
                        .clip(RoundedCornerShape(999.dp))
                        .clickable { autoCapture = !autoCapture }
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(4.dp)
                    ) {
                        Icon(
                            Icons.Rounded.AutoAwesome,
                            contentDescription = "自动锁边拍摄",
                            tint = Color.White,
                            modifier = Modifier.size(16.dp)
                        )
                        Text(
                            text = if (autoCapture) "自动拍" else "手动拍",
                            color = Color.White,
                            fontSize = 13.sp,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1,
                            softWrap = false
                        )
                    }
                }

                Box(
                    modifier = Modifier
                        .size(40.dp)
                        .clip(CircleShape)
                        .background(if (showGrid) EmeraldPrimary else Color.Black.copy(alpha = 0.50f))
                        .clickable { showGrid = !showGrid },
                    contentAlignment = Alignment.Center
                ) {
                    Icon(
                        if (showGrid) Icons.Rounded.GridOn else Icons.Rounded.GridOff,
                        contentDescription = "网格参考线",
                        tint = Color.White,
                        modifier = Modifier.size(20.dp)
                    )
                }

                Box(
                    modifier = Modifier
                        .size(40.dp)
                        .clip(CircleShape)
                        .background(
                            if (flashMode == ImageCapture.FLASH_MODE_ON) EmeraldPrimary
                            else Color.Black.copy(alpha = 0.50f)
                        )
                        .clickable {
                            flashMode = when (flashMode) {
                                ImageCapture.FLASH_MODE_AUTO -> ImageCapture.FLASH_MODE_ON
                                ImageCapture.FLASH_MODE_ON -> ImageCapture.FLASH_MODE_OFF
                                else -> ImageCapture.FLASH_MODE_AUTO
                            }
                        },
                    contentAlignment = Alignment.Center
                ) {
                    val icon = when (flashMode) {
                        ImageCapture.FLASH_MODE_ON -> Icons.Rounded.FlashOn
                        ImageCapture.FLASH_MODE_OFF -> Icons.Rounded.FlashOff
                        else -> Icons.Rounded.FlashAuto
                    }
                    Icon(
                        icon,
                        contentDescription = "闪光灯模式",
                        tint = Color.White,
                        modifier = Modifier.size(20.dp)
                    )
                }
            }
        }

        // 底部一体化区域：智能状态胶囊 + 单页/多页模式栏 + 严格居中三列快门栏（杜绝硬编码高度遮挡）
        val statusTip = when {
            liveState.quad != null && !liveState.isSharp -> "画面偏虚，正在自动对焦请稳住手机…"
            liveState.isLocked && autoCapture -> "已自动锁边，正在清晰拍摄…"
            liveState.quad != null && autoCapture -> "已锁定文档边缘，请稳住手机自动拍"
            liveState.quad != null -> "已锁定文档边缘，点击快门拍摄"
            else -> "对准文档，AI 自动识别边缘（含骑缝章保护）"
        }
        Column(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth(),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Surface(
                shape = RoundedCornerShape(999.dp),
                color = if (liveState.quad != null) EmeraldPrimary.copy(alpha = 0.90f) else Color.Black.copy(alpha = 0.58f),
                modifier = Modifier.padding(horizontal = 20.dp)
            ) {
                Text(
                    text = statusTip,
                    color = Color.White,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 6.dp)
                )
            }

            Spacer(Modifier.height(12.dp))

            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(Color.Black.copy(alpha = 0.72f))
                    .navigationBarsPadding()
                    .padding(horizontal = 20.dp, vertical = 14.dp),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                // 居中模式切换胶囊（单页 / 连续多页）
                Surface(
                    shape = RoundedCornerShape(999.dp),
                    color = Color.White.copy(alpha = 0.14f)
                ) {
                    Row(modifier = Modifier.padding(3.dp)) {
                        ModePill("单页", selected = !batchMode) { batchMode = false }
                        ModePill("连续多页", selected = batchMode) { batchMode = true }
                    }
                }

                Spacer(Modifier.height(16.dp))

                // 严格对称三列快门区：左右 weight(1f) 保证快门始终绝对居中
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Box(
                        modifier = Modifier.weight(1f),
                        contentAlignment = Alignment.CenterStart
                    ) {
                        Column(
                            horizontalAlignment = Alignment.CenterHorizontally,
                            modifier = Modifier
                                .clip(RoundedCornerShape(12.dp))
                                .clickable(onClick = onPickGallery)
                                .padding(horizontal = 6.dp, vertical = 2.dp)
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(44.dp)
                                    .clip(RoundedCornerShape(12.dp))
                                    .background(Color.White.copy(alpha = 0.16f)),
                                contentAlignment = Alignment.Center
                            ) {
                                Icon(
                                    Icons.Rounded.PhotoLibrary,
                                    contentDescription = "相册导入",
                                    tint = Color.White,
                                    modifier = Modifier.size(22.dp)
                                )
                            }
                            Spacer(Modifier.height(4.dp))
                            Text(
                                text = "相册",
                                color = Color.White.copy(alpha = 0.90f),
                                fontSize = 11.sp,
                                maxLines = 1,
                                softWrap = false
                            )
                        }
                    }

                    Box(
                        modifier = Modifier
                            .size(74.dp)
                            .clip(CircleShape)
                            .border(3.5.dp, if (liveState.quad != null) EmeraldBright else Color.White, CircleShape)
                            .padding(5.5.dp)
                            .clip(CircleShape)
                            .background(if (isCapturing) EmeraldBright else Color.White)
                            .clickable(enabled = !isCapturing, onClick = ::takePhoto)
                    )

                    Box(
                        modifier = Modifier.weight(1f),
                        contentAlignment = Alignment.CenterEnd
                    ) {
                        if (capturedFiles.isNotEmpty()) {
                            Surface(
                                shape = RoundedCornerShape(12.dp),
                                color = EmeraldPrimary,
                                modifier = Modifier
                                    .height(44.dp)
                                    .clip(RoundedCornerShape(12.dp))
                                    .clickable {
                                        val list = capturedFiles.toList()
                                        capturedFiles.clear()
                                        onCompleteCaptures(list)
                                    }
                            ) {
                                Row(
                                    modifier = Modifier.padding(horizontal = 10.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                                ) {
                                    Box(
                                        modifier = Modifier
                                            .size(28.dp)
                                            .clip(RoundedCornerShape(6.dp))
                                            .border(1.dp, Color.White.copy(alpha = 0.85f), RoundedCornerShape(6.dp))
                                    ) {
                                        FileBitmapImage(
                                            file = capturedFiles.last(),
                                            cacheKey = capturedFiles.size.toLong(),
                                            contentDescription = null,
                                            contentScale = ContentScale.Crop,
                                            maxDim = 160,
                                            modifier = Modifier.fillMaxSize()
                                        )
                                    }
                                    Text(
                                        text = "完成(${capturedFiles.size})",
                                        color = Color.White,
                                        fontSize = 13.sp,
                                        fontWeight = FontWeight.Bold,
                                        maxLines = 1,
                                        softWrap = false
                                    )
                                    Icon(
                                        Icons.Rounded.Check,
                                        contentDescription = null,
                                        tint = Color.White,
                                        modifier = Modifier.size(16.dp)
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/**
 * 将分析帧归一化四角精确映射到 PreviewView(FILL_CENTER) 的全屏坐标系，彻底消除全面屏比例偏移。
 */
private fun mapQuadFillCenter(
    quad: List<QuadPoint>,
    srcW: Float,
    srcH: Float,
    viewW: Float,
    viewH: Float
): List<Offset> {
    val scale = max(viewW / srcW, viewH / srcH)
    val drawnW = srcW * scale
    val drawnH = srcH * scale
    val offsetX = (viewW - drawnW) / 2f
    val offsetY = (viewH - drawnH) / 2f
    return quad.map { p ->
        Offset(
            x = offsetX + p.x * drawnW,
            y = offsetY + p.y * drawnH
        )
    }
}

@Composable
private fun ModePill(label: String, selected: Boolean, onClick: () -> Unit) {
    Box(
        modifier = Modifier
            .height(30.dp)
            .clip(RoundedCornerShape(999.dp))
            .background(if (selected) EmeraldPrimary else Color.Transparent)
            .clickable(onClick = onClick)
            .padding(horizontal = 16.dp),
        contentAlignment = Alignment.Center
    ) {
        Text(
            text = label,
            color = if (selected) Color.White else Color.White.copy(alpha = 0.78f),
            fontSize = 13.sp,
            fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium,
            maxLines = 1,
            softWrap = false
        )
    }
}
