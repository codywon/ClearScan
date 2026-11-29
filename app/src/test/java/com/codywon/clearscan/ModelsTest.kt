package com.codywon.clearscan

import com.codywon.clearscan.data.AspectMode
import com.codywon.clearscan.data.EnhanceOptions
import com.codywon.clearscan.data.ScanFilterMode
import org.junit.Assert.assertEquals
import org.junit.Test

class ModelsTest {

    @Test
    fun filterModeLookup_defaultsToSuperHd() {
        assertEquals(ScanFilterMode.SUPER_HD, ScanFilterMode.fromId("unknown"))
        assertEquals(ScanFilterMode.BW_STAMP, ScanFilterMode.fromId("bw_stamp"))
        assertEquals(ScanFilterMode.MAGIC_COLOR, ScanFilterMode.fromId("magic_color"))
    }

    @Test
    fun enhanceOptions_defaultValuesAreOptimal() {
        val opts = EnhanceOptions()
        assertEquals(ScanFilterMode.SUPER_HD, opts.mode)
        assertEquals(AspectMode.A4_AUTO, opts.aspectMode)
        assertEquals(true, opts.dewarp)
        assertEquals(0.96f, opts.shadowRemoval, 0.001f)
        assertEquals(1.0f, opts.sharpness, 0.001f)
    }
}
