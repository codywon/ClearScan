package com.codywon.clearscan

import android.app.Application
import android.util.Log
import com.codywon.clearscan.data.DocumentRepository
import com.codywon.clearscan.engine.OcrVectorRefiner
import com.codywon.clearscan.engine.OnnxAiModels
import com.codywon.clearscan.engine.ScannerEngine
import org.opencv.android.OpenCVLoader

class ClearScanApp : Application() {

    lateinit var repository: DocumentRepository
        private set

    lateinit var aiModels: OnnxAiModels
        private set

    lateinit var scannerEngine: ScannerEngine
        private set

    override fun onCreate() {
        super.onCreate()
        val ok = OpenCVLoader.initLocal()
        Log.i("ClearScanApp", "OpenCVLoader.initLocal() = $ok")

        aiModels = OnnxAiModels(this)
        scannerEngine = ScannerEngine(aiModels, OcrVectorRefiner())
        repository = DocumentRepository(this, scannerEngine)
    }
}
