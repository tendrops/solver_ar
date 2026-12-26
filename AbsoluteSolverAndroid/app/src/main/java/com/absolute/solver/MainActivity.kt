package com.absolute.solver

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.*
import android.os.Bundle
import android.view.View
import android.widget.FrameLayout
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File
import java.util.concurrent.Executors
import kotlin.math.*

class MainActivity : AppCompatActivity() {
    private lateinit var preview: PreviewView
    private lateinit var overlay: SolverOverlay
    private val executor = Executors.newSingleThreadExecutor()
    private var landmarker: HandLandmarker? = null
    private var cameraProvider: ProcessCameraProvider? = null

    private val permission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted -> if (granted) startCamera() else finish() }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.decorView.systemUiVisibility =
            (View.SYSTEM_UI_FLAG_FULLSCREEN
                    or View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
                    or View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
                    or View.SYSTEM_UI_FLAG_LAYOUT_STABLE
                    or View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN
                    or View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION)

        val root = FrameLayout(this)
        preview = PreviewView(this).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
        overlay = SolverOverlay(this)
        root.addView(preview, FrameLayout.LayoutParams(-1, -1))
        root.addView(overlay, FrameLayout.LayoutParams(-1, -1))
        setContentView(root)

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED) startCamera()
        else permission.launch(Manifest.permission.CAMERA)
    }

    private fun startCamera() {
        executor.execute {
            try {
                val model = File(filesDir, "hand_landmarker.task")
                if (!model.exists()) {
                    val request = Request.Builder()
                        .url("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
                        .build()
                    OkHttpClient().newCall(request).execute().use { response ->
                        if (!response.isSuccessful) error("Model download failed: ${response.code}")
                        model.writeBytes(response.body!!.bytes())
                    }
                }
                val options = HandLandmarker.HandLandmarkerOptions.builder()
                    .setBaseOptions(BaseOptions.builder().setModelAssetPath(model.absolutePath).build())
                    .setRunningMode(RunningMode.IMAGE)
                    .setNumHands(1)
                    .setMinHandDetectionConfidence(0.7f)
                    .setMinHandPresenceConfidence(0.7f)
                    .setMinTrackingConfidence(0.7f)
                    .build()
                landmarker = HandLandmarker.createFromOptions(this, options)
                runOnUiThread { bindCamera() }
            } catch (e: Exception) {
                runOnUiThread { overlay.setStatus("Не удалось загрузить модель: ${e.message}") }
            }
        }
    }

    private fun bindCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            cameraProvider = provider
            val previewUseCase = Preview.Builder().build().also {
                it.setSurfaceProvider(preview.surfaceProvider)
            }
            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setTargetResolution(android.util.Size(640, 480))
                .build()
            analysis.setAnalyzer(executor) { image ->
                try {
                    analyzeFrame(image)
                } catch (_: Exception) {
                    overlay.post { overlay.setStatus("Ошибка обработки кадра") }
                } finally {
                    image.close()
                }
            }
            try {
                provider.unbindAll()
                provider.bindToLifecycle(
                    this, CameraSelector.DEFAULT_FRONT_CAMERA,
                    previewUseCase, analysis
                )
                overlay.setStatus("")
            } catch (e: Exception) {
                overlay.setStatus("Камера недоступна: ${e.message}")
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analyzeFrame(proxy: ImageProxy) {
        val bitmap = proxyToBitmap(proxy) ?: return
        val rotated = rotateBitmap(bitmap, proxy.imageInfo.rotationDegrees)
        val mirrored = Bitmap.createBitmap(
            rotated, 0, 0, rotated.width, rotated.height,
            Matrix().apply { preScale(-1f, 1f) }, true
        )
        val result = landmarker?.detect(BitmapImageBuilder(mirrored).build())
        val landmarks = result?.landmarks()?.firstOrNull()
        if (landmarks == null) {
            overlay.post { overlay.update(null, mirrored.width, mirrored.height) }
            return
        }
        val points = landmarks.map { PointF(it.x(), it.y()) }
        val mode = detectMode(landmarks)
        val wrist = landmarks[0]
        val index = landmarks[5]
        val pinky = landmarks[17]
        val cx = (wrist.x() + index.x() + pinky.x()) / 3f
        val cy = (wrist.y() + index.y() + pinky.y()) / 3f
        val palmWidth = hypot(index.x() - pinky.x(), index.y() - pinky.y())
        val size = palmWidth * mirrored.width * 2.5f
        val angle = Math.toDegrees(atan2(
            (index.y() - pinky.y()).toDouble(),
            (index.x() - pinky.x()).toDouble()
        )).toFloat()
        overlay.post {
            overlay.update(HandState(mode, cx, cy, size, angle), mirrored.width, mirrored.height)
        }
    }

    private fun proxyToBitmap(proxy: ImageProxy): Bitmap? {
        val y = proxy.planes[0].buffer
        val u = proxy.planes[1].buffer
        val v = proxy.planes[2].buffer
        val ySize = y.remaining()
        val uSize = u.remaining()
        val vSize = v.remaining()
        val nv21 = ByteArray(ySize + uSize + vSize)
        y.get(nv21, 0, ySize)
        val chromaRowStride = proxy.planes[1].rowStride
        val chromaPixelStride = proxy.planes[1].pixelStride
        var offset = ySize
        val width = proxy.width
        val height = proxy.height
        val uBytes = ByteArray(uSize); val vBytes = ByteArray(vSize)
        u.rewind(); v.rewind(); u.get(uBytes); v.get(vBytes)
        for (row in 0 until height / 2) {
            for (col in 0 until width / 2) {
                val index = row * chromaRowStride + col * chromaPixelStride
                if (index < vBytes.size && index < uBytes.size) {
                    nv21[offset++] = vBytes[index]
                    nv21[offset++] = uBytes[index]
                }
            }
        }
        val yuv = android.graphics.YuvImage(nv21, ImageFormat.NV21, width, height, null)
        val out = java.io.ByteArrayOutputStream()
        yuv.compressToJpeg(Rect(0, 0, width, height), 85, out)
        return BitmapFactory.decodeByteArray(out.toByteArray(), 0, out.size())
    }

    private fun rotateBitmap(src: Bitmap, degrees: Int): Bitmap {
        if (degrees == 0) return src
        val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
        return Bitmap.createBitmap(src, 0, 0, src.width, src.height, matrix, true)
    }

    private fun detectMode(lm: List<com.google.mediapipe.tasks.components.containers.NormalizedLandmark>): String? {
        fun angle(a: Int, b: Int, c: Int): Double {
            val p = lm[a]; val q = lm[b]; val r = lm[c]
            val ax = p.x() - q.x(); val ay = p.y() - q.y()
            val bx = r.x() - q.x(); val by = r.y() - q.y()
            val den = hypot(ax, ay) * hypot(bx, by)
            if (den < 1e-6) return 0.0
            return Math.toDegrees(acos(((ax * bx + ay * by) / den).coerceIn(-1f, 1f).toDouble()))
        }
        val up = booleanArrayOf(
            angle(5, 6, 8) > 145,
            angle(9, 10, 12) > 145,
            angle(13, 14, 16) > 145,
            angle(17, 18, 20) > 145,
            angle(2, 3, 4) > 135
        )
        val count = up.count { it }
        val tipsY = (lm[8].y() + lm[12].y() + lm[16].y() + lm[20].y()) / 4f
        val basesY = (lm[5].y() + lm[9].y() + lm[13].y() + lm[17].y()) / 4f
        if (count == 5 && tipsY > basesY + 0.12f) return "null"
        if (count == 5) return "rotate"
        if (up[0] && up[1] && up[2] && up[3] && !up[4]) return "scale"
        if (up[4] && up[0] && up[1] && !up[2] && !up[3]) return "translate"
        return null
    }

    override fun onDestroy() {
        cameraProvider?.unbindAll()
        landmarker?.close()
        executor.shutdown()
        super.onDestroy()
    }
}

data class HandState(
    val mode: String?,
    val x: Float,
    val y: Float,
    val size: Float,
    val angle: Float
)

class SolverOverlay(context: android.content.Context) : View(context) {
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    private val sprites = mutableMapOf<String, Bitmap>()
    private var state: HandState? = null
    private var sourceW = 640
    private var sourceH = 480
    private var status = "Загрузка модели..."
    private var modeStarted = 0L
    private var activeMode: String? = null
    private var smoothX = Float.NaN
    private var smoothY = Float.NaN
    private var smoothSize = Float.NaN
    private var smoothAngle = 0f
    private val urls = mapOf(
        "translate" to "https://static.wikia.nocookie.net/murder-drones/images/3/30/AbsoluteSolverIcon.png/revision/latest?cb=20230901234250",
        "scale" to "https://static.wikia.nocookie.net/murder-drones/images/3/3b/AbsoluteSolverIconAlt.png/revision/latest?cb=20230901234219",
        "rotate" to "https://static.wikia.nocookie.net/murder-drones/images/c/ce/AbsoluteSolverIconRotate.png/revision/latest?cb=20230904102355"
    )

    init {
        setLayerType(View.LAYER_TYPE_SOFTWARE, null)
        Thread {
            urls.forEach { (name, url) ->
                try {
                    val req = Request.Builder().url(url).header("User-Agent", "Mozilla/5.0").build()
                    OkHttpClient().newCall(req).execute().use { response ->
                        if (response.isSuccessful) {
                            val bmp = BitmapFactory.decodeStream(response.body!!.byteStream())
                            if (bmp != null) synchronized(sprites) { sprites[name] = recolor(bmp) }
                        }
                    }
                } catch (_: Exception) {}
            }
            postInvalidate()
        }.start()
    }

    fun setStatus(value: String) { status = value; invalidate() }

    fun update(newState: HandState?, w: Int, h: Int) {
        sourceW = w; sourceH = h
        if (newState == null || newState.mode == null) {
            state = null
            activeMode = null
            smoothX = Float.NaN
            smoothY = Float.NaN
            smoothSize = Float.NaN
            invalidate()
            return
        }
        if (activeMode != newState.mode) {
            activeMode = newState.mode
            modeStarted = System.currentTimeMillis()
        }
        val targetX = newState.x * w
        val targetY = newState.y * h
        if (smoothX.isNaN()) {
            smoothX = targetX; smoothY = targetY
            smoothSize = newState.size; smoothAngle = newState.angle
        } else {
            smoothX += (targetX - smoothX) * 0.30f
            smoothY += (targetY - smoothY) * 0.30f
            smoothSize += (newState.size - smoothSize) * 0.30f
            var delta = (newState.angle - smoothAngle + 540f) % 360f - 180f
            smoothAngle += delta * 0.30f
        }
        state = newState.copy(x = smoothX / w, y = smoothY / h, size = smoothSize, angle = smoothAngle)
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val s = state
        if (s == null) {
            if (status.isNotEmpty()) {
                paint.color = Color.WHITE
                paint.textSize = 34f
                canvas.drawText(status, 32f, height - 48f, paint)
            }
            return
        }
        val scale = max(width.toFloat() / sourceW, height.toFloat() / sourceH)
        val offsetX = (width - sourceW * scale) / 2f
        val offsetY = (height - sourceH * scale) / 2f
        val cx = offsetX + s.x * sourceW * scale
        val cy = offsetY + s.y * sourceH * scale
        val size = s.size * scale
        val mode = s.mode ?: return
        if (mode == "null") {
            val radius = size * 0.39f
            paint.color = Color.BLACK
            paint.style = Paint.Style.FILL
            canvas.drawCircle(cx, cy, radius, paint)
            paint.color = Color.argb(110, 0, 150, 180)
            paint.style = Paint.Style.STROKE
            paint.strokeWidth = 2f
            canvas.drawCircle(cx, cy, radius, paint)
            paint.style = Paint.Style.FILL
            paint.color = Color.argb(150, 0, 150, 180)
            paint.textAlign = Paint.Align.CENTER
            paint.textSize = size * 0.14f
            canvas.drawText("NULL", cx, cy + size * 0.045f, paint)
            return
        }
        val bitmap = synchronized(sprites) { sprites[mode] } ?: return
        val elapsed = (System.currentTimeMillis() - modeStarted) / 1000f
        val spin = if (elapsed <= 2f) 360f * elapsed else {
            val p = ((elapsed - 2f) / 0.8f).coerceIn(0f, 1f)
            720f + 360f * 0.8f * (p - 0.5f * p * p)
        }
        val rotation = s.angle + spin
        val destSize = size
        val offset = if (mode == "translate" || mode == "scale") 0.08f else 0f
        canvas.save()
        canvas.translate(cx, cy)
        canvas.rotate(rotation)
        canvas.translate(0f, -destSize * offset)
        val rect = RectF(-destSize / 2f, -destSize / 2f, destSize / 2f, destSize / 2f)
        paint.color = Color.WHITE
        paint.alpha = 255
        paint.style = Paint.Style.FILL
        paint.setShadowLayer(9f, 0f, 0f, Color.argb(70, 0, 255, 255))
        canvas.drawBitmap(bitmap, null, rect, paint)
        paint.clearShadowLayer()
        canvas.restore()
    }

    private fun recolor(src: Bitmap): Bitmap {
        val bmp = src.copy(Bitmap.Config.ARGB_8888, true)
        val pixels = IntArray(bmp.width * bmp.height)
        bmp.getPixels(pixels, 0, bmp.width, 0, 0, bmp.width, bmp.height)
        for (i in pixels.indices) {
            val c = pixels[i]
            val a = Color.alpha(c)
            val gray = (Color.red(c) * 0.299 + Color.green(c) * 0.587 + Color.blue(c) * 0.114).toInt()
            pixels[i] = if (a < 24 || gray < 35) Color.TRANSPARENT
            else Color.argb(a, 0, 255, 255)
        }
        bmp.setPixels(pixels, 0, bmp.width, 0, 0, bmp.width, bmp.height)
        return bmp
    }
}
