package com.otosaku.nemoconformerasr

import android.content.Context
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.OrtSession.SessionOptions
import com.google.gson.Gson
import com.google.gson.reflect.TypeToken
import com.otosaku.nemofeatureextractor.MelSpectrogramConfig
import com.otosaku.nemofeatureextractor.NeMoFeatureExtractor
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.abs
import kotlin.math.sqrt

private const val TAG = "NeMoConformerASR"

/**
 * NeMo Conformer CTC ASR for Android using ONNX Runtime
 *
 * Supports audio up to 20 seconds (for longer audio, use segmentation).
 *
 * Example usage:
 * ```kotlin
 * // Load models from external paths (e.g., downloaded after app launch)
 * val asr = NeMoConformerASR(
 *     context = context,
 *     encoderPath = "/path/to/conformer_encoder.onnx",
 *     decoderPath = "/path/to/conformer_decoder.onnx",
 *     vocabularyPath = "/path/to/vocabulary.json"
 * )
 * val result = asr.recognize(audioSamples)
 * println(result.text)
 * ```
 */
class NeMoConformerASR(
    context: Context,
    encoderPath: String,
    decoderPath: String,
    vocabularyPath: String
) {
    companion object {
        /** Sample rate expected by the model */
        const val SAMPLE_RATE: Int = 16000

        /** Maximum duration for single inference (seconds) - model exported with 20 sec */
        const val MAX_SEGMENT_DURATION: Double = 20.0

        /** Blank token ID for CTC decoding */
        private const val BLANK_ID: Int = 1024

        /** Fixed input samples for 20 seconds */
        private const val FIXED_SAMPLES: Int = 320_000  // 20 sec * 16000

        /** Fixed mel frames for 20 seconds */
        private const val FIXED_MEL_FRAMES: Int = 2001
    }

    private val featureExtractor: NeMoFeatureExtractor
    private val ortEnvironment: OrtEnvironment
    private val encoderSession: OrtSession
    private val decoderSession: OrtSession
    private val vocabulary: List<String>

    init {
        // Initialize feature extractor
        featureExtractor = NeMoFeatureExtractor(context, MelSpectrogramConfig.nemoASR)

        // Initialize ONNX Runtime
        ortEnvironment = OrtEnvironment.getEnvironment()

        // Session options optimized for CPU inference
        val sessionOptions = SessionOptions().apply {
            // Enable all graph optimizations
            setOptimizationLevel(SessionOptions.OptLevel.ALL_OPT)

            // Use multiple threads for parallel operations
            setIntraOpNumThreads(4)
        }
        Log.d(TAG, "Using optimized CPU execution")

        // Load encoder model
        encoderSession = try {
            ortEnvironment.createSession(encoderPath, sessionOptions)
        } catch (e: Exception) {
            throw NeMoConformerASRException.ModelLoadFailed("Encoder: ${e.message}")
        }

        // Load decoder model
        decoderSession = try {
            ortEnvironment.createSession(decoderPath, sessionOptions)
        } catch (e: Exception) {
            throw NeMoConformerASRException.ModelLoadFailed("Decoder: ${e.message}")
        }

        // Load vocabulary
        vocabulary = try {
            val vocabJson = File(vocabularyPath).readText()
            val type = object : TypeToken<List<String>>() {}.type
            Gson().fromJson(vocabJson, type)
        } catch (e: Exception) {
            throw NeMoConformerASRException.VocabularyLoadFailed(e.message ?: "Unknown error")
        }

        Log.d(TAG, "NeMoConformerASR initialized with ONNX Runtime")
    }

    // MARK: - Public API

    /**
     * Recognize speech from audio samples
     *
     * @param samples Audio samples (Float32, mono, 16kHz)
     * @return ASRResult with text and segments
     * @throws NeMoConformerASRException if recognition fails
     */
    fun recognize(samples: FloatArray): ASRResult {
        if (samples.isEmpty()) {
            throw NeMoConformerASRException.InvalidInput("Empty audio samples")
        }

        val audioDuration = samples.size.toDouble() / SAMPLE_RATE

        // For short audio, process directly
        if (audioDuration <= MAX_SEGMENT_DURATION) {
            val text = recognizeSegment(samples)
            val segment = ASRSegment(start = 0.0, end = audioDuration, text = text)
            return ASRResult(
                text = text,
                segments = if (text.isEmpty()) emptyList() else listOf(segment),
                audioDuration = audioDuration
            )
        }

        // For long audio, split into chunks
        return recognizeLongAudio(samples, audioDuration)
    }

    /**
     * Recognize with Double array input
     */
    fun recognize(samples: DoubleArray): ASRResult {
        return recognize(FloatArray(samples.size) { samples[it].toFloat() })
    }

    /**
     * Close ONNX Runtime sessions and release resources
     */
    fun close() {
        encoderSession.close()
        decoderSession.close()
        ortEnvironment.close()
    }

    // MARK: - Private Methods

    /**
     * Recognize long audio by splitting into chunks
     */
    private fun recognizeLongAudio(samples: FloatArray, audioDuration: Double): ASRResult {
        val chunkSamples = (MAX_SEGMENT_DURATION * SAMPLE_RATE).toInt()
        val segments = mutableListOf<ASRSegment>()

        var offset = 0
        while (offset < samples.size) {
            val chunkEnd = minOf(offset + chunkSamples, samples.size)
            val chunk = samples.copyOfRange(offset, chunkEnd)

            val startTime = offset.toDouble() / SAMPLE_RATE
            val endTime = chunkEnd.toDouble() / SAMPLE_RATE

            val text = recognizeSegment(chunk)
            if (text.isNotEmpty()) {
                segments.add(ASRSegment(start = startTime, end = endTime, text = text))
            }

            offset = chunkEnd
        }

        val fullText = segments.joinToString(" ") { it.text }
        return ASRResult(
            text = fullText,
            segments = segments,
            audioDuration = audioDuration
        )
    }

    /**
     * Recognize a single segment (must be <= 20 seconds, model fixed input)
     */
    private fun recognizeSegment(samples: FloatArray): String {
        // Log raw input signal stats
        logSignalStats("Input (pre-pad)", samples)

        val paddedSamples = padToFixedDuration(samples)

        Log.d(TAG, "Input samples: ${samples.size}, padded to: ${paddedSamples.size}")

        // Extract mel features [80, melFrames]
        val mel = featureExtractor.process(paddedSamples)

        // Convert to [1, 80, melFrames] tensor
        val melFrames = mel[0].size
        Log.d(TAG, "Mel shape: [80, $melFrames]")

        if (melFrames != FIXED_MEL_FRAMES) {
            throw NeMoConformerASRException.InvalidInput(
                "Unexpected mel frames: $melFrames, expected $FIXED_MEL_FRAMES"
            )
        }

        // Calculate mel stats
        var melMin = Float.MAX_VALUE
        var melMax = Float.MIN_VALUE
        var melSum = 0.0
        for (bin in 0 until 80) {
            for (frame in 0 until melFrames) {
                val v = mel[bin][frame]
                if (v < melMin) melMin = v
                if (v > melMax) melMax = v
                melSum += v
            }
        }
        Log.d(TAG, "Mel stats: min=$melMin, max=$melMax, mean=${melSum / (80 * melFrames)}")

        // Create mel tensor [1, 80, melFrames]
        val melData = FloatArray(80 * melFrames)
        for (bin in 0 until 80) {
            for (frame in 0 until melFrames) {
                melData[bin * melFrames + frame] = mel[bin][frame]
            }
        }

        Log.d(TAG, "Running encoder...")

        // Run encoder
        val encoderOutput = try {
            val melTensor = OnnxTensor.createTensor(
                ortEnvironment,
                FloatBuffer.wrap(melData),
                longArrayOf(1, 80, melFrames.toLong())
            )
            val lengthTensor = OnnxTensor.createTensor(
                ortEnvironment,
                LongBuffer.wrap(longArrayOf(melFrames.toLong())),
                longArrayOf(1)
            )

            val inputs = mapOf(
                "mel_spectrogram" to melTensor,
                "length" to lengthTensor
            )

            encoderSession.run(inputs).use { results ->
                val output = results[0].value as Array<Array<FloatArray>>
                // Copy the data since we're closing the result
                output[0].map { it.clone() }.toTypedArray()
            }
        } catch (e: Exception) {
            throw NeMoConformerASRException.InferenceFailed("Encoder: ${e.message}")
        }

        val encodedFrames = encoderOutput[0].size
        Log.d(TAG, "Encoder output shape: [1, 176, $encodedFrames]")

        // Encoder output stats
        var encMin = Float.POSITIVE_INFINITY
        var encMax = Float.NEGATIVE_INFINITY
        var encSum = 0.0
        for (hidden in encoderOutput) {
            for (v in hidden) {
                if (v < encMin) encMin = v
                if (v > encMax) encMax = v
                encSum += v
            }
        }
        Log.d(TAG, "Encoder output stats: min=$encMin, max=$encMax, mean=${encSum / (176 * encodedFrames)}")

        Log.d(TAG, "Running decoder...")

        // Run decoder
        val logits = try {
            // Flatten encoder output to [1, 176, encodedFrames]
            val encoderData = FloatArray(176 * encodedFrames)
            for (h in 0 until 176) {
                for (t in 0 until encodedFrames) {
                    encoderData[h * encodedFrames + t] = encoderOutput[h][t]
                }
            }

            val encoderTensor = OnnxTensor.createTensor(
                ortEnvironment,
                FloatBuffer.wrap(encoderData),
                longArrayOf(1, 176, encodedFrames.toLong())
            )

            val inputs = mapOf("encoder_output" to encoderTensor)

            decoderSession.run(inputs).use { results ->
                val output = results[0].value as Array<Array<FloatArray>>
                // Flatten to 1D array [timeSteps * vocabSize]
                val timeSteps = output[0].size
                val vocabSize = output[0][0].size
                val flat = FloatArray(timeSteps * vocabSize)
                for (t in 0 until timeSteps) {
                    for (v in 0 until vocabSize) {
                        flat[t * vocabSize + v] = output[0][t][v]
                    }
                }
                Triple(flat, timeSteps, vocabSize)
            }
        } catch (e: Exception) {
            throw NeMoConformerASRException.InferenceFailed("Decoder: ${e.message}")
        }

        val (logitsData, timeSteps, vocabSize) = logits
        Log.d(TAG, "Decoder output shape: [1, $timeSteps, $vocabSize]")

        // Logits stats
        var logMin = Float.POSITIVE_INFINITY
        var logMax = Float.NEGATIVE_INFINITY
        for (v in logitsData) {
            if (v < logMin) logMin = v
            if (v > logMax) logMax = v
        }
        Log.d(TAG, "Logits stats: min=$logMin, max=$logMax")

        // Show first frame top-5 tokens with actual logit values
        val firstFrame = logitsData.slice(0 until vocabSize)
        val topIndices = firstFrame.indices.sortedByDescending { firstFrame[it] }.take(5)
        Log.d(TAG, "First frame top-5: ${topIndices.map { idx -> "[$idx]=${vocabulary.getOrNull(idx) ?: "?"}=${firstFrame[idx]}" }}")

        return ctcGreedyDecode(logitsData, timeSteps, vocabSize)
    }

    /**
     * Pad samples to 20 seconds (model exported with fixed 20 sec input)
     */
    private fun padToFixedDuration(samples: FloatArray): FloatArray {
        if (samples.size == FIXED_SAMPLES) {
            return samples
        }

        val padded = FloatArray(FIXED_SAMPLES)
        val copySize = minOf(samples.size, FIXED_SAMPLES)
        samples.copyInto(padded, 0, 0, copySize)
        return padded
    }

    /**
     * CTC greedy decode
     */
    private fun ctcGreedyDecode(logits: FloatArray, timeSteps: Int, vocabSize: Int): String {
        val decodedIds = mutableListOf<Int>()
        var prevId: Int? = null

        for (t in 0 until timeSteps) {
            var maxIdx = 0
            var maxVal = logits[t * vocabSize]

            for (v in 1 until vocabSize) {
                val value = logits[t * vocabSize + v]
                if (value > maxVal) {
                    maxVal = value
                    maxIdx = v
                }
            }

            if (maxIdx != BLANK_ID && maxIdx != prevId) {
                decodedIds.add(maxIdx)
            }
            prevId = maxIdx
        }

        val tokens = decodedIds.mapNotNull { id ->
            if (id < vocabulary.size) vocabulary[id] else null
        }

        return tokens.joinToString("")
            .replace("▁", " ")
            .trim()
    }

    /**
     * Log signal statistics for debugging
     */
    private fun logSignalStats(label: String, samples: FloatArray) {
        if (samples.isEmpty()) {
            Log.w(TAG, "$label: EMPTY")
            return
        }

        var min = Float.MAX_VALUE
        var max = Float.MIN_VALUE
        var sum = 0.0
        var sumSq = 0.0
        var zeroCount = 0

        for (sample in samples) {
            if (sample < min) min = sample
            if (sample > max) max = sample
            sum += sample
            sumSq += sample * sample
            if (sample == 0f) zeroCount++
        }

        val mean = sum / samples.size
        val variance = (sumSq / samples.size) - (mean * mean)
        val stdDev = sqrt(variance)
        val rms = sqrt(sumSq / samples.size)

        Log.d(TAG, "$label: samples=${samples.size}, min=$min, max=$max, mean=$mean, stdDev=$stdDev, rms=$rms, zeros=$zeroCount")

        if (rms < 0.001) {
            Log.w(TAG, "$label: ⚠️ Signal is SILENCE (RMS < 0.001)")
        } else if (rms < 0.01) {
            Log.w(TAG, "$label: ⚠️ Signal is very quiet (RMS < 0.01)")
        }
    }
}
