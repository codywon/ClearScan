package com.codywon.clearscan.ui.screens

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.detectDragGestures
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
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.CropFree
import androidx.compose.material.icons.rounded.RotateRight
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathFillType
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import com.codywon.clearscan.data.QuadPoint
import com.codywon.clearscan.ui.theme.EmeraldBright
import com.codywon.clearscan.ui.theme.EmeraldPrimary
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * 精准四角切边页：
 * - 拖拽任意角点时顶部自动浮现 2.6× 高清圆形放大镜与十字准星，手指绝不遮挡纸角
 */
@Composable
fun CropScreen(
    originalFile: File,
    initialQuad: List<QuadPoint>,
    docAlignerReady: Boolean,
    onBack: () -> Unit,
    onRedetect: (useAi: Boolean, onResult: (List<QuadPoint>) -> Unit) -> Unit,
    onApplyCrop: (quad: List<QuadPoint>, rotationDelta: Int) -> Unit
) {
    var previewBmp by remember(originalFile.absolutePath) { mutableStateOf<Bitmap?>(null) }
    var quad by remember(initialQuad) { mutableStateOf(initialQuad) }
    var activeCorner by remember { mutableIntStateOf(-1) }
    var rotationDelta by remember { mutableIntStateOf(0) }
    var boxSize by remember { mutableStateOf(IntSize.Zero) }

    LaunchedEffect(originalFile.absolutePath) {
        previewBmp = withContext(Dispatchers.IO) {
            decodePreviewBitmap(originalFile, 1600)
        }
    }

    val bmp = previewBmp
    // 计算图片在容器内的等比居中显示区域
    val imageRect = remember(bmp, boxSize) {
        if (bmp == null || boxSize.width == 0 || boxSize.height == 0) {
            Rect.Zero
        } else {
            val pad = 28f
            val availW = max(1f, boxSize.width - pad * 2)
            val availH = max(1f, boxSize.height - pad * 2)
            val scale = min(availW / bmp.width.toFloat(), availH / bmp.height.toFloat())
            val drawW = bmp.width * scale
            val drawH = bmp.height * scale
            val left = (boxSize.width - drawW) / 2f
            val top = (boxSize.height - drawH) / 2f
            Rect(left, top, left + drawW, top + drawH)
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(Color(0xFF0A0F1A))
    ) {
        // 顶部标题栏
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .statusBarsPadding()
                .padding(horizontal = 8.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            IconButton(onClick = onBack) {
                Icon(Icons.AutoMirrored.Rounded.ArrowBack, contentDescription = "返回", tint = Color.White)
            }
            Text("微调文档四角", color = Color.White, fontWeight = FontWeight.SemiBold)
            Spacer(Modifier.width(48.dp))
        }

        // 主交互画布区
        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .onSizeChanged { boxSize = it }
                .pointerInput(imageRect) {
                    detectDragGestures(
                        onDragStart = { down ->
                            if (imageRect == Rect.Zero) return@detectDragGestures
                            var best = -1
                            var bestDist = 110f
                            quad.forEachIndexed { idx, p ->
                                val px = imageRect.left + p.x * imageRect.width
                                val py = imageRect.top + p.y * imageRect.height
                                val d = hypot(down.x - px, down.y - py)
                                if (d < bestDist) {
                                    bestDist = d
                                    best = idx
                                }
                            }
                            activeCorner = best
                        },
                        onDrag = { change, _ ->
                            val idx = activeCorner
                            if (idx !in 0..3 || imageRect == Rect.Zero) return@detectDragGestures
                            change.consume()
                            val nx = ((change.position.x - imageRect.left) / imageRect.width).coerceIn(0f, 1f)
                            val ny = ((change.position.y - imageRect.top) / imageRect.height).coerceIn(0f, 1f)
                            quad = quad.mapIndexed { i, old -> if (i == idx) QuadPoint(nx, ny) else old }
                        },
                        onDragEnd = { activeCorner = -1 },
                        onDragCancel = { activeCorner = -1 }
                    )
                }
        ) {
            if (bmp != null && !bmp.isRecycled && imageRect != Rect.Zero) {
                val imgBmp = remember(bmp) { bmp.asImageBitmap() }
                Canvas(modifier = Modifier.fillMaxSize()) {
                    drawImage(
                        image = imgBmp,
                        dstOffset = IntOffset(imageRect.left.roundToInt(), imageRect.top.roundToInt()),
                        dstSize = IntSize(imageRect.width.roundToInt(), imageRect.height.roundToInt())
                    )

                    val pts = quad.map {
                        Offset(imageRect.left + it.x * imageRect.width, imageRect.top + it.y * imageRect.height)
                    }

                    // 外部半透明遮罩
                    val maskPath = Path().apply {
                        fillType = PathFillType.EvenOdd
                        addRect(imageRect)
                        moveTo(pts[0].x, pts[0].y)
                        lineTo(pts[1].x, pts[1].y)
                        lineTo(pts[2].x, pts[2].y)
                        lineTo(pts[3].x, pts[3].y)
                        close()
                    }
                    drawPath(maskPath, Color.Black.copy(alpha = 0.54f))

                    // 青绿选区边界
                    val borderPath = Path().apply {
                        moveTo(pts[0].x, pts[0].y)
                        lineTo(pts[1].x, pts[1].y)
                        lineTo(pts[2].x, pts[2].y)
                        lineTo(pts[3].x, pts[3].y)
                        close()
                    }
                    drawPath(borderPath, EmeraldBright, style = Stroke(width = 6f))

                    // 4 个大触控圆点
                    pts.forEachIndexed { idx, pt ->
                        val active = idx == activeCorner
                        drawCircle(
                            color = if (active) EmeraldBright else Color.White,
                            radius = if (active) 30f else 22f,
                            center = pt
                        )
                        drawCircle(
                            color = EmeraldPrimary,
                            radius = if (active) 30f else 22f,
                            center = pt,
                            style = Stroke(width = 6f)
                        )
                    }
                }

                // 拖拽角点时自动弹出 2.6× 高清圆形放大镜
                if (activeCorner in 0..3) {
                    val corner = quad[activeCorner]
                    val align = if (corner.x < 0.5f) Alignment.TopEnd else Alignment.TopStart
                    Box(
                        modifier = Modifier
                            .align(align)
                            .padding(16.dp)
                            .size(124.dp)
                            .clip(CircleShape)
                            .border(3.dp, EmeraldBright, CircleShape)
                            .background(Color.Black)
                    ) {
                        Canvas(modifier = Modifier.fillMaxSize()) {
                            val zoom = 2.6f
                            val srcSize = (min(bmp.width, bmp.height) / (zoom * 3.0f)).roundToInt().coerceAtLeast(60)
                            val cx = (corner.x * bmp.width).roundToInt()
                            val cy = (corner.y * bmp.height).roundToInt()
                            val sx = (cx - srcSize / 2).coerceIn(0, max(0, bmp.width - srcSize))
                            val sy = (cy - srcSize / 2).coerceIn(0, max(0, bmp.height - srcSize))
                            val sw = min(srcSize, bmp.width - sx)
                            val sh = min(srcSize, bmp.height - sy)
                            drawImage(
                                image = imgBmp,
                                srcOffset = IntOffset(sx, sy),
                                srcSize = IntSize(sw, sh),
                                dstSize = IntSize(size.width.roundToInt(), size.height.roundToInt())
                            )
                            val midX = size.width / 2f
                            val midY = size.height / 2f
                            drawLine(EmeraldBright, Offset(midX, 0f), Offset(midX, size.height), 2.5f)
                            drawLine(EmeraldBright, Offset(0f, midY), Offset(size.width, midY), 2.5f)
                        }
                    }
                }
            }
        }

        // 底部工具条
        Surface(color = Color(0xFF111827)) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .navigationBarsPadding()
                    .padding(horizontal = 16.dp, vertical = 12.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceEvenly
                ) {
                    TextButton(onClick = { onRedetect(docAlignerReady) { quad = it } }) {
                        Icon(Icons.Rounded.AutoAwesome, contentDescription = null, tint = EmeraldBright, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(4.dp))
                        Text(if (docAlignerReady) "AI 自动识别" else "自动识别", color = Color.White)
                    }
                    TextButton(onClick = {
                        quad = listOf(
                            QuadPoint(0.01f, 0.01f),
                            QuadPoint(0.99f, 0.01f),
                            QuadPoint(0.99f, 0.99f),
                            QuadPoint(0.01f, 0.99f)
                        )
                    }) {
                        Icon(Icons.Rounded.CropFree, contentDescription = null, tint = Color.White, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(4.dp))
                        Text("全图", color = Color.White)
                    }
                    TextButton(onClick = { rotationDelta = (rotationDelta + 90) % 360 }) {
                        Icon(Icons.Rounded.RotateRight, contentDescription = null, tint = Color.White, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(4.dp))
                        Text(if (rotationDelta == 0) "旋转90°" else "已旋${rotationDelta}°", color = Color.White)
                    }
                }

                Button(
                    onClick = { onApplyCrop(quad, rotationDelta) },
                    colors = ButtonDefaults.buttonColors(containerColor = EmeraldPrimary),
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(50.dp)
                ) {
                    Icon(Icons.Rounded.Check, contentDescription = null)
                    Spacer(Modifier.width(8.dp))
                    Text("确认切边并超清扫描", fontWeight = FontWeight.Bold)
                }
            }
        }
    }
}

private fun decodePreviewBitmap(file: File, maxDim: Int): Bitmap? {
    if (!file.exists()) return null
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeFile(file.absolutePath, bounds)
    if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null
    var sample = 1
    var longest = max(bounds.outWidth, bounds.outHeight)
    while (longest / 2 >= maxDim) {
        sample *= 2
        longest /= 2
    }
    return BitmapFactory.decodeFile(
        file.absolutePath,
        BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
    )
}
