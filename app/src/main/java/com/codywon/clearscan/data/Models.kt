package com.codywon.clearscan.data

import androidx.compose.runtime.Immutable

enum class ScanFilterMode(
    val id: String,
    val label: String,
    val subtitle: String
) {
    SUPER_HD("super_hd", "超清扫描", "白底锐字·零色块保真"),
    OCR_VECTOR("ocr_vector", "电子重绘", "离线OCR·矢量级锐字"),
    BW_STAMP("bw_stamp", "合同红章", "极致黑白·鲜红公章"),
    MAGIC_COLOR("magic_color", "魔法色彩", "增亮去黄·全彩保真"),
    BW_CRISP("bw_crisp", "极致黑白", "印刷级无锯齿"),
    INK_SAVE("ink_save", "省墨灰度", "白底柔和灰阶"),
    ORIGINAL("original", "原图拉直", "保留纸张原貌");

    companion object {
        fun fromId(id: String?): ScanFilterMode =
            entries.firstOrNull { it.id == id } ?: SUPER_HD
    }
}

enum class AspectMode(val id: String, val label: String) {
    A4_AUTO("a4_auto", "智能 A4 成品"),
    AUTO("auto", "原比例透视"),
    A4_PORTRAIT("a4_portrait", "A4 竖版"),
    A4_LANDSCAPE("a4_landscape", "A4 横版"),
    FREE("free", "自由切边");

    companion object {
        fun fromId(id: String?): AspectMode =
            entries.firstOrNull { it.id == id } ?: A4_AUTO
    }
}

enum class PdfLayout(val id: String, val label: String) {
    A4_FIT("a4_fit", "A4 居中留白（推荐）"),
    A4_FULL("a4_full", "A4 满幅无边距"),
    ORIGINAL("original", "按扫描原比例")
}

enum class PdfQuality(val id: String, val label: String, val maxSide: Int, val jpegQuality: Int) {
    HIGH("high", "高清打印级 (300DPI)", 2480, 92),
    STANDARD("standard", "轻量分享级 (小体积)", 1680, 82),
    LOSSLESS("lossless", "极清无损级", 3000, 97)
}

@Immutable
data class QuadPoint(
    val x: Float,
    val y: Float
)

@Immutable
data class EnhanceOptions(
    val modeId: String = ScanFilterMode.SUPER_HD.id,
    val dewarp: Boolean = true,
    val aiSuperRes: Boolean? = true,  // nullable 兼容旧版 Gson 数据（缺省视为 true）
    val rotation: Int = 0,
    val brightness: Int = 0,          // -40..40
    val contrast: Float = 1.0f,       // 0.5..2.0
    val sharpness: Float = 1.0f,      // 0.0..2.0
    val shadowRemoval: Float = 0.96f, // 0.0..1.0
    val stampBoost: Float = 1.0f,     // 0.0..1.5
    val aspectModeId: String = AspectMode.A4_AUTO.id
) {
    val mode: ScanFilterMode get() = ScanFilterMode.fromId(modeId)
    val aspectMode: AspectMode get() = AspectMode.fromId(aspectModeId)
    val isAiSuperResEnabled: Boolean get() = aiSuperRes ?: true
}

@Immutable
data class ScanPage(
    val id: String,
    val createdAt: Long,
    val updatedAt: Long,
    val quad: List<QuadPoint>,
    val detectSource: String = "opencv",
    val options: EnhanceOptions = EnhanceOptions(),
    val width: Int = 0,
    val height: Int = 0,
    val processMs: Int = 0,
    val dewarpEngine: String = "none"
)

@Immutable
data class DocumentGroup(
    val id: String,
    val title: String,
    val createdAt: Long,
    val updatedAt: Long,
    val pages: List<ScanPage> = emptyList()
)

data class WorkspaceMeta(
    val documents: List<DocumentGroup> = emptyList()
)
