package com.otosaku.conformerexample

import android.Manifest
import android.annotation.SuppressLint
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Bundle
import android.util.Log
import android.view.MotionEvent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.otosaku.conformerexample.databinding.ActivityMainBinding
import com.otosaku.nemoconformerasr.NeMoConformerASR
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.sqrt

private const val TAG = "ConformerExample"

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private var asr: NeMoConformerASR? = null
    private var audioRecord: AudioRecord? = null
    private var isRecording = false
    private val recordedSamples = mutableListOf<Float>()

    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { isGranted ->
        if (isGranted) {
            initializeASR()
        } else {
            binding.statusText.text = "Microphone permission denied"
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        setupRecordButton()
        checkPermissionAndInit()
    }

    private fun checkPermissionAndInit() {
        when {
            ContextCompat.checkSelfPermission(
                this, Manifest.permission.RECORD_AUDIO
            ) == PackageManager.PERMISSION_GRANTED -> {
                initializeASR()
            }
            else -> {
                requestPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
            }
        }
    }

    private fun initializeASR() {
        lifecycleScope.launch {
            binding.statusText.text = getString(R.string.status_loading)

            try {
                // Copy models from assets to files dir
                val encoderPath = copyAssetToFiles("conformer_encoder.onnx")
                val decoderPath = copyAssetToFiles("conformer_decoder.onnx")
                val vocabPath = copyAssetToFiles("vocabulary.json")

                if (encoderPath == null || decoderPath == null || vocabPath == null) {
                    binding.statusText.text = getString(R.string.models_missing)
                    return@launch
                }

                asr = withContext(Dispatchers.IO) {
                    NeMoConformerASR(
                        context = this@MainActivity,
                        encoderPath = encoderPath,
                        decoderPath = decoderPath,
                        vocabularyPath = vocabPath
                    )
                }

                binding.statusText.text = getString(R.string.status_ready)
                binding.recordButton.isEnabled = true
                binding.testFileButton.isEnabled = true

            } catch (e: Exception) {
                binding.statusText.text = getString(R.string.status_error, e.message)
            }
        }
    }

    private suspend fun copyAssetToFiles(assetName: String): String? = withContext(Dispatchers.IO) {
        val outFile = File(filesDir, assetName)
        if (outFile.exists()) {
            return@withContext outFile.absolutePath
        }

        try {
            assets.open(assetName).use { input ->
                FileOutputStream(outFile).use { output ->
                    input.copyTo(output)
                }
            }
            outFile.absolutePath
        } catch (e: Exception) {
            null
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun setupRecordButton() {
        binding.recordButton.setOnTouchListener { _, event ->
            when (event.action) {
                MotionEvent.ACTION_DOWN -> {
                    startRecording()
                    true
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    stopRecordingAndRecognize()
                    true
                }
                else -> false
            }
        }

        binding.testFileButton.setOnClickListener {
            testWithAudioFile()
        }
    }

    private fun testWithAudioFile() {
        binding.statusText.text = getString(R.string.status_loading_file)
        binding.resultText.text = ""
        binding.testFileButton.isEnabled = false

        lifecycleScope.launch {
            try {
                val samples = withContext(Dispatchers.IO) {
                    loadWavFromAssets("sample_audio.wav")
                }

                if (samples == null || samples.isEmpty()) {
                    binding.statusText.text = "Failed to load audio file"
                    binding.testFileButton.isEnabled = true
                    return@launch
                }

                Log.d(TAG, "Loaded ${samples.size} samples from WAV file")
                logSignalStats(samples)

                binding.statusText.text = getString(R.string.status_recognizing)

                val result = withContext(Dispatchers.Default) {
                    asr?.recognize(samples)
                }

                if (result != null) {
                    binding.resultText.text = result.text
                    binding.infoText.text = "Duration: %.2f sec, Segments: %d".format(
                        result.audioDuration,
                        result.segments.size
                    )
                }

                binding.statusText.text = getString(R.string.status_ready)

            } catch (e: Exception) {
                Log.e(TAG, "Error testing with file", e)
                binding.statusText.text = getString(R.string.status_error, e.message)
            } finally {
                binding.testFileButton.isEnabled = true
            }
        }
    }

    /**
     * Load WAV file from assets and convert to FloatArray samples
     * Assumes 16-bit PCM, mono, 16kHz
     */
    private fun loadWavFromAssets(fileName: String): FloatArray? {
        return try {
            assets.open(fileName).use { input ->
                val bytes = input.readBytes()

                // Skip WAV header (44 bytes for standard PCM WAV)
                val headerSize = 44
                if (bytes.size <= headerSize) {
                    Log.e(TAG, "WAV file too small")
                    return null
                }

                // Read 16-bit samples
                val dataSize = bytes.size - headerSize
                val numSamples = dataSize / 2  // 2 bytes per sample (16-bit)

                val samples = FloatArray(numSamples)
                val buffer = ByteBuffer.wrap(bytes, headerSize, dataSize)
                    .order(ByteOrder.LITTLE_ENDIAN)

                for (i in 0 until numSamples) {
                    val sample = buffer.short
                    samples[i] = sample / 32768f
                }

                Log.d(TAG, "Loaded WAV: $numSamples samples, ${numSamples / 16000.0} seconds")
                samples
            }
        } catch (e: Exception) {
            Log.e(TAG, "Failed to load WAV file", e)
            null
        }
    }

    @SuppressLint("MissingPermission")
    private fun startRecording() {
        if (isRecording) return

        recordedSamples.clear()
        binding.statusText.text = getString(R.string.status_recording)
        binding.resultText.text = ""

        val sampleRate = NeMoConformerASR.SAMPLE_RATE
        val bufferSize = AudioRecord.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )

        audioRecord = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            bufferSize
        )

        audioRecord?.startRecording()
        isRecording = true

        lifecycleScope.launch(Dispatchers.IO) {
            val buffer = ShortArray(bufferSize / 2)

            while (isRecording) {
                val read = audioRecord?.read(buffer, 0, buffer.size) ?: 0
                if (read > 0) {
                    synchronized(recordedSamples) {
                        for (i in 0 until read) {
                            recordedSamples.add(buffer[i] / 32768f)
                        }
                    }
                }
            }
        }
    }

    private fun stopRecordingAndRecognize() {
        if (!isRecording) return

        isRecording = false
        audioRecord?.stop()
        audioRecord?.release()
        audioRecord = null

        val samples: FloatArray
        synchronized(recordedSamples) {
            samples = recordedSamples.toFloatArray()
        }

        if (samples.isEmpty()) {
            binding.statusText.text = getString(R.string.status_ready)
            return
        }

        // Log raw signal stats
        logSignalStats(samples)

        binding.statusText.text = getString(R.string.status_recognizing)

        lifecycleScope.launch {
            try {
                val result = withContext(Dispatchers.Default) {
                    asr?.recognize(samples)
                }

                if (result != null) {
                    binding.resultText.text = result.text
                    binding.infoText.text = "Duration: %.2f sec, Segments: %d".format(
                        result.audioDuration,
                        result.segments.size
                    )
                }

                binding.statusText.text = getString(R.string.status_ready)

            } catch (e: Exception) {
                binding.statusText.text = getString(R.string.status_error, e.message)
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        isRecording = false
        audioRecord?.release()
    }

    private fun logSignalStats(samples: FloatArray) {
        if (samples.isEmpty()) {
            Log.w(TAG, "Raw signal: EMPTY")
            return
        }

        var min = Float.MAX_VALUE
        var max = Float.MIN_VALUE
        var sum = 0.0
        var sumSq = 0.0
        var absSum = 0.0
        var zeroCount = 0

        for (sample in samples) {
            if (sample < min) min = sample
            if (sample > max) max = sample
            sum += sample
            sumSq += sample * sample
            absSum += abs(sample)
            if (sample == 0f) zeroCount++
        }

        val mean = sum / samples.size
        val variance = (sumSq / samples.size) - (mean * mean)
        val stdDev = sqrt(variance)
        val absMean = absSum / samples.size
        val rms = sqrt(sumSq / samples.size)
        val duration = samples.size.toDouble() / NeMoConformerASR.SAMPLE_RATE

        Log.d(TAG, "=" .repeat(50))
        Log.d(TAG, "RAW AUDIO SIGNAL STATS")
        Log.d(TAG, "=" .repeat(50))
        Log.d(TAG, "  Samples: ${samples.size}")
        Log.d(TAG, "  Duration: %.2f sec".format(duration))
        Log.d(TAG, "  Min: $min")
        Log.d(TAG, "  Max: $max")
        Log.d(TAG, "  Mean: $mean")
        Log.d(TAG, "  StdDev: $stdDev")
        Log.d(TAG, "  AbsMean: $absMean")
        Log.d(TAG, "  RMS: $rms")
        Log.d(TAG, "  Zeros: $zeroCount (${100.0 * zeroCount / samples.size}%)")

        // Check if signal is likely silence
        if (rms < 0.001) {
            Log.w(TAG, "  ⚠️ WARNING: Signal appears to be SILENCE (RMS < 0.001)")
        } else if (rms < 0.01) {
            Log.w(TAG, "  ⚠️ WARNING: Signal is very quiet (RMS < 0.01)")
        } else {
            Log.d(TAG, "  ✓ Signal level looks OK")
        }

        // Log first few samples
        val firstSamples = samples.take(20).joinToString(", ") { "%.4f".format(it) }
        Log.d(TAG, "  First 20 samples: [$firstSamples]")

        // Log samples around 1 second (if exists)
        if (samples.size > 16000) {
            val midSamples = samples.slice(16000 until minOf(16020, samples.size))
                .joinToString(", ") { "%.4f".format(it) }
            Log.d(TAG, "  Samples @1sec: [$midSamples]")
        }

        Log.d(TAG, "=" .repeat(50))
    }
}
